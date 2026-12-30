"""Unit tests for character-agnostic strictly-NoSL teacher-free multi-mode PPO."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.train_char_teacher_free_ppo import (
    compute_schedule,
    make_holdout_seeds,
    make_train_seeds,
    make_val_seeds,
    parse_act_probs,
)
from sts2_rl.char_rl import (
    BossSnapshotPool,
    CombatRewardTracker,
    EpisodeRollout,
    FrameSnapshot,
    MultiModeActorCritic,
    RewardConfig,
    RunRewardTracker,
    StepRecord,
    _credit_reward,
    build_ppo_samples,
    char_combat_request,
    char_run_request,
    concave_hp_potential,
    ppo_update_multimode,
)
from sts2_rl.entity_student import EntityStudent, PublicPosition, collate_public
from sts2_rl.local_core import assert_disjoint_seeds, load_entity_checkpoint, save_entity_checkpoint


def _fake_pos(seed: int, n_tok: int = 8, n_cand: int = 4) -> PublicPosition:
    g = torch.Generator().manual_seed(seed)
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    header[1] = 1
    header[2] = n_tok
    header[3] = n_cand
    tok_ints = torch.zeros((n_tok, 5), dtype=torch.int32)
    tok_ints[:, 0] = 4
    tok_ints[:, 1] = torch.randint(2, 200, (n_tok,), generator=g, dtype=torch.int32)
    tok_ints[:, 2] = 3
    tok_ints[:, 3] = -1
    tok_feats = torch.randn((n_tok, 30), generator=g, dtype=torch.float32) * 0.2
    cand_ints = torch.zeros((n_cand, 5), dtype=torch.int32)
    cand_ints[:, 0] = 2
    cand_ints[:, 1] = torch.arange(n_cand, dtype=torch.int32)
    cand_ints[:, 2] = -1
    cand_ints[:, 3] = torch.randint(2, 200, (n_cand,), generator=g, dtype=torch.int32)
    cand_feats = torch.randn((n_cand, 20), generator=g, dtype=torch.float32) * 0.2
    return PublicPosition(header, tok_ints, tok_feats, cand_ints, cand_feats)


class TestCharRL(unittest.TestCase):
    def test_requests_are_strictly_nosl(self) -> None:
        r_clean = char_run_request("DEFECT", 0, "DFTV00000", training_guards=False)
        self.assertEqual(r_clean["obs_format"], 28)
        self.assertEqual(r_clean["character"], "DEFECT")
        self.assertTrue(r_clean["route_summary"])
        for forbidden in ("privileged", "future_content", "oracle", "loop_cut", "stall_turns"):
            self.assertNotIn(forbidden, r_clean)

        r_train = char_run_request("SILENT", 0, "SLTT000100", training_guards=True, stall_turns=10)
        self.assertTrue(r_train["loop_cut"])
        self.assertEqual(r_train["stall_turns"], 10)
        for forbidden in ("privileged", "future_content", "oracle"):
            self.assertNotIn(forbidden, r_train)

        c_req = char_combat_request({"character": "NECROBINDER", "act": 0, "_private": 123})
        self.assertEqual(c_req["mode"], "combat")
        self.assertEqual(c_req["obs_format"], 28)
        self.assertNotIn("_private", c_req["spec"])
        for forbidden in ("privileged", "future_content", "oracle"):
            self.assertNotIn(forbidden, c_req)

    def test_concave_hp_potential_and_run_reward_conservation(self) -> None:
        cfg = RewardConfig()
        # Low-HP marginal gain > high-HP marginal gain.
        dv_low = concave_hp_potential(30, 100, 100, 0.5) - concave_hp_potential(10, 100, 100, 0.5)
        dv_high = concave_hp_potential(100, 100, 100, 0.5) - concave_hp_potential(80, 100, 100, 0.5)
        self.assertGreater(dv_low, dv_high)

        f0 = FrameSnapshot(act=0, floor=1, hp=75, max_hp=75, in_combat=False, is_boss=False, relics=1, potions=0)
        tracker = RunRewardTracker(f0, cfg, shaping_scale=1.0)
        f1 = FrameSnapshot(act=0, floor=16, hp=60, max_hp=75, in_combat=True, is_boss=True, relics=3, potions=1)
        f2 = FrameSnapshot(act=1, floor=17, hp=75, max_hp=75, in_combat=False, is_boss=False, relics=4, potions=1)
        f3 = FrameSnapshot(act=2, floor=50, hp=50, max_hp=75, in_combat=True, is_boss=True, relics=6, potions=0)

        steps: list[StepRecord] = []
        pending = 0.0
        total = 0.0

        # Reward before first multi-action step gets carried into step 0.
        r1 = tracker.step(f1)
        pending = _credit_reward(steps, pending, r1)
        total += r1

        s0 = StepRecord(_fake_pos(1), 0, -1.0, 0.0, pending, True, 0, 16)
        pending = 0.0
        steps.append(s0)

        # Single-action transition credits reward onto s0 cleanly.
        r2 = tracker.step(f2)
        pending = _credit_reward(steps, pending, r2)
        total += r2
        self.assertGreater(r2, cfg.act1_boss_reward)

        s1 = StepRecord(_fake_pos(2), 1, -1.2, 0.5, 0.0, False, 1, 17)
        steps.append(s1)

        # Terminal victory after single-action step must be fully conserved on s1.
        r3 = tracker.step(f3, terminal_outcome="won")
        pending = _credit_reward(steps, pending, r3)
        total += r3
        self.assertGreater(r3, cfg.victory_reward)
        self.assertAlmostEqual(sum(s.reward for s in steps), total, places=6)

    def test_combat_reward_tracker(self) -> None:
        cfg = RewardConfig()
        f0 = FrameSnapshot(act=0, floor=1, hp=60, max_hp=75, in_combat=True, is_boss=False, relics=1, potions=2)
        tr = CombatRewardTracker(f0, cfg)
        r_win = tr.terminal(
            FrameSnapshot(act=0, floor=1, hp=50, max_hp=75, in_combat=True, is_boss=False, relics=1, potions=1),
            "won",
        )
        r_loss = tr.terminal(
            FrameSnapshot(act=0, floor=1, hp=0, max_hp=75, in_combat=True, is_boss=False, relics=1, potions=2),
            "lost",
        )
        self.assertGreater(r_win, 0.5)
        self.assertLess(r_loss, -1.0)

    def test_detached_dual_critics_and_warmup_isolation(self) -> None:
        torch.manual_seed(7)
        policy = EntityStudent("attention", width=32, layers=2)
        init_state = copy.deepcopy(policy.state_dict())
        ac = MultiModeActorCritic(policy)

        positions = [_fake_pos(i + 10) for i in range(6)]
        batch = collate_public(positions)
        logits, v_run, v_combat = ac(*batch)
        self.assertEqual(logits.shape, (6, 4))
        self.assertEqual(v_run.shape, (6,))
        self.assertEqual(v_combat.shape, (6,))

        # Detached critic backward must produce ZERO gradients on policy trunk.
        (v_run.square().mean() + v_combat.square().mean()).backward()
        for p in ac.policy.parameters():
            self.assertIsNone(p.grad)
        self.assertTrue(any(p.grad is not None for p in ac.value_run.parameters()))
        self.assertTrue(any(p.grad is not None for p in ac.value_combat.parameters()))

        # Shared critic (detach_critic=False) MUST propagate finite gradients into policy trunk.
        ac.zero_grad(set_to_none=True)
        _l2, v_run_s, v_cmb_s = ac(*batch, detach_critic=False)
        (v_run_s.square().mean() + v_cmb_s.square().mean()).backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in ac.policy.parameters()))
        ac.zero_grad(set_to_none=True)

        # Build mixed episodes (including one truncated that must be excluded).
        eps = [
            EpisodeRollout(
                mode="run",
                character="DEFECT",
                ascension=0,
                seed="S0",
                outcome="won",
                reason="",
                act=2,
                floor=50,
                decisions=4,
                total_reward=3.0,
                combat_slot="",
                steps=[
                    StepRecord(positions[0], 0, -1.3, 0.1, 0.2, False, 0, 1),
                    StepRecord(positions[1], 1, -1.3, 0.2, 0.3, True, 0, 2),
                    StepRecord(positions[2], 2, -1.3, 0.4, 2.5, True, 2, 50),
                ],
            ),
            EpisodeRollout(
                mode="combat",
                character="DEFECT",
                ascension=0,
                seed="C0",
                outcome="lost",
                reason="",
                act=0,
                floor=1,
                decisions=2,
                total_reward=-1.4,
                combat_slot="prog",
                steps=[
                    StepRecord(positions[3], 1, -1.2, 0.0, 0.0, True, 0, 1),
                    StepRecord(positions[4], 0, -1.2, 0.0, -1.4, True, 0, 1),
                ],
            ),
            EpisodeRollout(
                mode="run",
                character="DEFECT",
                ascension=0,
                seed="S_TRUNC",
                outcome="truncated",
                reason="limit",
                act=0,
                floor=5,
                decisions=3000,
                total_reward=0.1,
                combat_slot="",
                steps=[StepRecord(positions[5], 0, -1.0, 0.0, 0.1, True, 0, 5)],
            ),
        ]
        samples, stats = build_ppo_samples(eps)
        self.assertEqual(len(samples), 5)
        self.assertEqual(stats["excluded"], {"run:truncated": 1})
        self.assertEqual(stats["bucket_counts"], {"run_combat": 2, "run_macro": 1, "curriculum_combat": 2})

        opt = torch.optim.AdamW(ac.parameters(), lr=1e-3)
        # Warmup must leave policy weights bit-exact untouched even when shared_critic=True.
        ppo_update_multimode(ac, opt, samples, device="cpu", epochs=2, minibatch=5, warmup=True, shared_critic=True)
        for k, v in ac.policy.state_dict().items():
            self.assertTrue(torch.equal(v, init_state[k]), f"Warmup mutated {k}")

        # Active PPO step with shared_critic=True updates policy cleanly with finite metrics.
        res = ppo_update_multimode(ac, opt, samples, device="cpu", epochs=2, minibatch=5, warmup=False, shared_critic=True)
        for key in ("policy_loss", "value_loss", "value_loss_run", "value_loss_combat", "approx_kl"):
            self.assertTrue(math.isfinite(res[key]), f"Non-finite {key}")
        self.assertTrue(any(not torch.equal(v, init_state[k]) for k, v in ac.policy.state_dict().items()))
        self.assertEqual(stats["prog_combat_total"], 1)
        self.assertEqual(stats["prog_combat_wins"], 0)

    def test_schedule_and_disjoint_seeds_and_checkpoint_roundtrip(self) -> None:
        sh0, cf0 = compute_schedule(25.0, init_combat_fraction=0.35, anneal_start=60.0, anneal_end=90.0, combat_decay_end=85.0)
        self.assertAlmostEqual(sh0, 1.0)
        self.assertAlmostEqual(cf0, 0.35)

        sh_mid, cf_mid = compute_schedule(75.0, init_combat_fraction=0.35, anneal_start=60.0, anneal_end=90.0, combat_decay_end=85.0)
        self.assertAlmostEqual(sh_mid, 0.5)
        self.assertAlmostEqual(cf_mid, 0.35 * (10.0 / 25.0))

        sh1, cf1 = compute_schedule(92.0, init_combat_fraction=0.35, anneal_start=60.0, anneal_end=90.0, combat_decay_end=85.0)
        self.assertAlmostEqual(sh1, 0.0)
        self.assertAlmostEqual(cf1, 0.0)

        # Stage 2 scaled shaping & Boss act probabilities & real-Boss snapshot ring pool.
        sh_s2, cf_s2 = compute_schedule(
            28.0,
            init_combat_fraction=0.30,
            anneal_start=45.0,
            anneal_end=75.0,
            combat_decay_end=85.0,
            shaping_scale_init=0.12,
        )
        self.assertAlmostEqual(sh_s2, 0.12)
        self.assertAlmostEqual(cf_s2, 0.30)
        p0, p1, p2 = parse_act_probs("0.10,0.25,0.65")
        self.assertAlmostEqual(p0 + p1 + p2, 1.0)
        self.assertAlmostEqual(p2, 0.65)

        pool = BossSnapshotPool(
            max_per_act=2,
            vocab=["PAD", "UNK", "ENCOUNTER.BOSS_A", "ENCOUNTER.BOSS_B"],
        )
        import numpy as np
        rng = np.random.default_rng(0)
        self.assertIsNone(pool.sample_spec(2, "DEFECT", 0, rng, 1))
        pool.add(2, '{"hp":60}', boss_ids=(2, 3))
        pool.add(2, '{"hp":70}', boss_ids=(2, 3))
        pool.add(2, '{"hp":80}', boss_ids=(2, 3))
        self.assertEqual(pool.sizes(), {0: 0, 1: 0, 2: 2})
        sp = pool.sample_spec(2, "DEFECT", 0, rng, 1)
        self.assertIsNotNone(sp)
        self.assertEqual(sp["act"], 2)
        self.assertEqual(sp["encounter"], "boss")
        self.assertIn(sp["player_snapshot"], ('{"hp":70}', '{"hp":80}'))
        sp_chain = pool.sample_spec(2, "IRONCLAD", 10, rng, 2, prefer_chain=True)
        self.assertEqual(sp_chain["encounter"], "BOSS_A")
        self.assertEqual(sp_chain["next_encounter"], "BOSS_B")
        self.assertEqual(sp_chain["slot"], "real_boss_chain")
        pool.add(2, '{"hp":45}', boss_ids=(2, 3), is_second_boss=True)
        sp_sec = pool.sample_spec(2, "IRONCLAD", 10, rng, 3, prefer_chain=True, second_boss_share=1.0)
        self.assertEqual(sp_sec["encounter"], "BOSS_B")
        self.assertEqual(sp_sec["prev_encounter"], "BOSS_A")
        self.assertEqual(sp_sec["slot"], "real_boss_second")

        # Verify A10 Act 3 Boss 1 milestone + chain partial reward (even if terminal frame zeroes header[24]).
        cfg_a10 = RewardConfig(victory_reward=4.0, act3_boss1_reward=1.5, hp_potential_coef=0.0, combat_chain_partial_reward=0.5)
        tr_a10 = RunRewardTracker(
            FrameSnapshot(2, 49, 70, 80, True, True, 5, 2, bosses_won_in_act=0, bosses_left_in_act=2),
            cfg_a10,
        )
        r_b1 = tr_a10.step(FrameSnapshot(2, 50, 50, 80, True, True, 5, 1, bosses_won_in_act=1, bosses_left_in_act=1))
        self.assertGreaterEqual(r_b1, 1.5)
        tr_cmb = CombatRewardTracker(
            FrameSnapshot(2, 49, 70, 80, True, True, 5, 2, bosses_won_in_act=0, bosses_left_in_act=2),
            cfg_a10,
        )
        tr_cmb.observe(FrameSnapshot(2, 50, 50, 80, True, True, 5, 1, bosses_won_in_act=1, bosses_left_in_act=1))
        r_partial = tr_cmb.terminal(
            FrameSnapshot(2, 50, 0, 80, False, False, 5, 1, bosses_won_in_act=0, bosses_left_in_act=0),
            "lost",
        )
        tr_cmb_fail1 = CombatRewardTracker(
            FrameSnapshot(2, 49, 70, 80, True, True, 5, 2, bosses_won_in_act=0, bosses_left_in_act=2),
            cfg_a10,
        )
        r_fail1 = tr_cmb_fail1.terminal(
            FrameSnapshot(2, 49, 0, 80, False, False, 5, 1, bosses_won_in_act=0, bosses_left_in_act=0),
            "lost",
        )
        self.assertGreater(r_partial, r_fail1 + 1.0)

        assert_disjoint_seeds(
            make_val_seeds("DEFECT", 0, 128),
            make_holdout_seeds("DEFECT", 0, 512),
            make_train_seeds("DEFECT", 0, 1, 48),
            make_train_seeds("DEFECT", 0, 1001, 64),
            make_val_seeds("SILENT", 0, 128),
            make_holdout_seeds("SILENT", 0, 512),
        )

        # Standard EntityStudent checkpoint compatibility + reload requires_grad_(True) regression test.
        policy = EntityStudent("attention", width=32, layers=2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Defect-A0-TF-PPO-best.pt"
            sha = save_entity_checkpoint(p, policy, dict(arm="DefectA0_TF_PPO_32x2", vocab_sha256="abc"))
            loaded, ck = load_entity_checkpoint(p, expected_sha=sha, vocab_sha="abc", expected_arm="DefectA0_TF_PPO_32x2")
            self.assertEqual(ck["arm"], "DefectA0_TF_PPO_32x2")
            self.assertFalse(any(par.requires_grad for par in loaded.parameters()))
            for k, v in policy.state_dict().items():
                self.assertTrue(torch.equal(v, loaded.state_dict()[k]))
            ac_loaded = MultiModeActorCritic(loaded)
            self.assertTrue(all(par.requires_grad for par in ac_loaded.policy.parameters()))


if __name__ == "__main__":
    unittest.main()
