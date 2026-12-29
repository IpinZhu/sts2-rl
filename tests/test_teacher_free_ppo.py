"""Unit tests for strictly teacher-free online whole-game PPO pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest

import torch

from scripts import eval_a10_teacher_free_ppo as rl_eval
from scripts import train_a10_teacher_free_ppo as rl_train
from sts2_rl.entity_student import EntityStudent, PublicPosition
from sts2_rl.local_core import assert_disjoint_seeds
from sts2_rl.teacher_free_ppo import (
    EntityActorCritic,
    EpisodeRollout,
    StepRecord,
    compute_hybrid_advantages,
    ppo_update_step,
    reverse_kl,
)


def _dummy_pos(n_tokens: int = 4, n_cands: int = 3) -> PublicPosition:
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    tok_ints = torch.zeros((n_tokens, 5), dtype=torch.int32)
    tok_ints[:, 0] = 1
    tok_feats = torch.zeros((n_tokens, 30), dtype=torch.float32)
    cand_ints = torch.zeros((n_cands, 5), dtype=torch.int32)
    cand_ints[:, 0] = torch.arange(1, n_cands + 1, dtype=torch.int32)
    cand_feats = torch.zeros((n_cands, 20), dtype=torch.float32)
    return PublicPosition(header, tok_ints, tok_feats, cand_ints, cand_feats)


class TeacherFreePPOTests(unittest.TestCase):
    def test_seed_namespaces_strictly_disjoint(self):
        assert_disjoint_seeds(
            rl_train.all_prior_seeds_before_rl(),
            rl_train.A10_TRAIN_SEEDS,
            rl_train.A0_TRAIN_SEEDS,
            rl_train.A10_VAL_SEEDS,
            rl_train.A0_VAL_SEEDS,
            rl_train.A10_EVAL_SEEDS,
            rl_train.A0_EVAL_SEEDS,
        )
        # Distinct online batches never repeat seeds.
        s0 = {s for s, _a, _r in rl_train.update_seed_specs(0, rl_train.DEFAULT_CFG)}
        s1 = {s for s, _a, _r in rl_train.update_seed_specs(1, rl_train.DEFAULT_CFG)}
        self.assertTrue(s0.isdisjoint(s1))
        self.assertEqual(len(rl_train.update_seed_specs(0, rl_train.DEFAULT_CFG)), 80)

    def test_reverse_kl_properties(self):
        logits = torch.tensor([[1.2, -0.4, 0.3, -1e9], [0.5, 0.5, -1e9, -1e9]])
        legal = torch.tensor([[True, True, True, False], [True, True, False, False]])
        self.assertTrue(torch.allclose(reverse_kl(logits, logits, legal), torch.zeros(2), atol=1e-6))
        shifted = logits + torch.tensor([[0.8, -0.5, 0.1, 99.0], [-0.4, 0.9, -99.0, 50.0]])
        kl = reverse_kl(shifted, logits, legal)
        self.assertTrue(torch.isfinite(kl).all())
        self.assertTrue((kl > 0).all())

    def test_shared_prefix_cancellation_and_non_normal_exclusion(self):
        p = _dummy_pos()
        # Same A10 seed: 1 win (longer), 1 loss (shorter), sharing identical value=0.5 prefix,
        # plus 1 truncated episode that must be excluded completely.
        ep_win = EpisodeRollout(
            seed="RLPT000000", ascension=10, rollout_idx=0, outcome="won", reason="",
            act=2, floor=50, decisions=4,
            steps=[StepRecord(p, 0, -0.7, 0.5, i > 0, 0, i + 1) for i in range(4)],
        )
        ep_loss = EpisodeRollout(
            seed="RLPT000000", ascension=10, rollout_idx=1, outcome="lost", reason="",
            act=0, floor=12, decisions=2,
            steps=[StepRecord(p, 0, -0.7, 0.5, i > 0, 0, i + 1) for i in range(2)],
        )
        ep_trunc = EpisodeRollout(
            seed="RLPT000000", ascension=10, rollout_idx=2, outcome="truncated", reason="limit",
            act=1, floor=20, decisions=6000,
            steps=[StepRecord(p, 0, -0.7, 0.5, True, 1, 20)],
        )
        # Homogeneous all-win A0 group -> zero actor advantage (pure KL anchor + critic data).
        ep_a0_0 = EpisodeRollout(
            seed="RLPA000000", ascension=0, rollout_idx=0, outcome="won", reason="",
            act=2, floor=48, decisions=2,
            steps=[StepRecord(p, 0, -0.4, 0.95, False, 0, 1), StepRecord(p, 1, -0.4, 0.95, True, 0, 2)],
        )
        ep_a0_1 = EpisodeRollout(
            seed="RLPA000000", ascension=0, rollout_idx=1, outcome="won", reason="",
            act=2, floor=48, decisions=2,
            steps=[StepRecord(p, 0, -0.4, 0.95, False, 0, 1), StepRecord(p, 1, -0.4, 0.95, True, 0, 2)],
        )

        samples, stats = compute_hybrid_advantages(
            [ep_win, ep_loss, ep_trunc, ep_a0_0, ep_a0_1],
            w_rloo_a10=1.0,
            w_gae_a10=0.0,
            w_rloo_a0=1.0,
            w_gae_a0=0.0,
        )
        self.assertEqual(stats["excluded"], {"truncated": 1})
        self.assertEqual(stats["completed_a10"], 2)
        self.assertEqual(stats["groups_a10"]["split"], 1)
        # Exact shared-prefix cancellation on step 0 (noncombat) and step 1 (combat):
        a10_win_s = [s for s in samples if s.ascension == 10 and s.target == 1.0]
        a10_loss_s = [s for s in samples if s.ascension == 10 and s.target == 0.0]
        self.assertAlmostEqual(a10_win_s[0].advantage + a10_loss_s[0].advantage, 0.0, places=6)
        self.assertAlmostEqual(a10_win_s[1].advantage + a10_loss_s[1].advantage, 0.0, places=6)
        self.assertGreater(a10_win_s[0].advantage, 0.0)
        self.assertLess(a10_loss_s[0].advantage, 0.0)
        # Homogeneous all-win A0 group has exact 0 advantage:
        a0_s = [s for s in samples if s.ascension == 0]
        self.assertTrue(all(s.advantage == 0.0 for s in a0_s))

    def test_critic_warmup_keeps_actor_bitwise_frozen_and_ppo_updates_both(self):
        torch.manual_seed(123)
        base = EntityStudent("attention", width=16, layers=1)
        ref = deepcopy(base).eval().requires_grad_(False)
        ac = EntityActorCritic(deepcopy(base).requires_grad_(True))
        opt = torch.optim.AdamW([
            dict(params=ac.policy.parameters(), lr=1e-4),
            dict(params=ac.value.parameters(), lr=1e-3),
        ])

        p1, p2 = _dummy_pos(4, 3), _dummy_pos(5, 3)
        ep_w = EpisodeRollout("RLPT000001", 10, 0, "won", "", 2, 50, 2, [
            StepRecord(p1, 0, -1.0, 0.5, False, 0, 1),
            StepRecord(p2, 1, -1.0, 0.5, True, 0, 2),
        ])
        ep_l = EpisodeRollout("RLPT000001", 10, 1, "lost", "", 0, 10, 2, [
            StepRecord(p1, 2, -1.0, 0.5, False, 0, 1),
            StepRecord(p2, 0, -1.0, 0.5, True, 0, 2),
        ])
        samples, _ = compute_hybrid_advantages([ep_w, ep_l])

        # Warmup must NOT touch actor weights, MUST update value head.
        v_before = [v.detach().clone() for v in ac.value.parameters()]
        m_warm = ppo_update_step(
            ac, ref, opt, samples, device="cpu", temperature=0.6,
            epochs=2, minibatch=4, clip=0.15, anchor_kl_weight=0.025, warmup=True,
        )
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(ac.policy.parameters(), ref.parameters(), strict=True)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(ac.value.parameters(), v_before, strict=True)))
        self.assertGreater(m_warm["value_loss"], 0.0)

        # Actor-critic PPO step must update actor weights cleanly with finite metrics.
        m_ppo = ppo_update_step(
            ac, ref, opt, samples, device="cpu", temperature=0.6,
            epochs=2, minibatch=4, clip=0.15, anchor_kl_weight=0.025, warmup=False,
        )
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(ac.policy.parameters(), ref.parameters(), strict=True)))
        self.assertGreaterEqual(m_ppo["anchor_kl"], 0.0)

    def test_eval_flatten_and_summary(self):
        def mk(seed, outcome, act, floor, room, final):
            return dict(
                run=dict(seed=seed, outcome=outcome, reason=None, act=act, floor=floor, decisions=80),
                tape=[0],
                boss_entries=[True, act >= 1, final],
                last_room=room,
            )
        seeds = ["RLPE000000", "RLPE000001"]
        batch = dict(
            R2=[mk(seeds[0], "lost", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
            RL=[mk(seeds[0], "won", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
        )
        rows = rl_eval.flatten_batch(batch, seeds)
        sm = rl_eval.summarize_rows(rows, 10)
        self.assertEqual(sm["paired"]["net"], 1)
        self.assertEqual(sm["arms"]["R2"]["deaths"]["act3_boss"], 1)

    def test_server_runner_uses_lf_line_endings(self):
        raw = Path("scripts/run_server_teacher_free_ppo.sh").read_bytes()
        self.assertNotIn(b"\r\n", raw)
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))


if __name__ == "__main__":
    unittest.main()
