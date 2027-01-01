"""Unit tests for Stage 1 Strictly-NoSL PIMC-PUCT Self-Bootstrap Flywheel."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts import collect_puct_flywheel as fcol
from sts2_rl.corpus import pack_public_samples, validate_corpus_dict
from sts2_rl.entity_student import PublicPosition
from sts2_rl.puct_flywheel import (
    MpoTargetConfig,
    build_mpo_soft_target,
    extract_counterfactual_policy_samples,
    extract_value_entries_from_trace,
    verify_flywheel_disjoint,
)
from sts2_rl.puct_search import PUCT_PRESETS
from sts2_rl.value_net import StateOnlyPosition, pack_value_shard, validate_value_shard


def _dummy_pos(n_cands: int = 4, *, act0: int = 2, in_combat: bool = True, room: int = 3) -> PublicPosition:
    hdr = torch.zeros(34, dtype=torch.int32)
    hdr[0] = 28
    hdr[2] = 3
    hdr[3] = n_cands
    hdr[6] = act0
    hdr[11] = 1 if in_combat else 0
    tok_ints = torch.tensor([[0, 0, 0, 0, 0], [1, 10, 1, 0, 0], [2, 20, 2, 0, 0]], dtype=torch.int32)
    tok_feats = torch.zeros((3, 30), dtype=torch.float32)
    if in_combat:
        tok_feats[0, 14] = float(room)
    cand_ints = torch.zeros((n_cands, 5), dtype=torch.int32)
    cand_feats = torch.zeros((n_cands, 20), dtype=torch.float32)
    return PublicPosition(hdr, tok_ints, tok_feats, cand_ints, cand_feats)


def _dummy_state(*, act0: int = 2, in_combat: bool = True) -> StateOnlyPosition:
    pos = _dummy_pos(2, act0=act0, in_combat=in_combat)
    return StateOnlyPosition(pos.header, pos.tok_ints, pos.tok_feats)


class TestPuctFlywheel(unittest.TestCase):
    def test_mpo_soft_target_clean_signal_and_symmetry(self):
        # Actions 0 & 1 are identical duplicate cards in group 0; action 2 is group 2; action 3 is tail (-1).
        probs = np.array([0.30, 0.30, 0.30, 0.10], dtype=np.float32)
        root_cands = [0, 2]
        action_groups = [0, 0, 2, -1]
        world_q = {
            0: [0.50, 0.52, 0.48, 0.50],
            2: [0.60, 0.62, 0.58, 0.60],  # Clean +0.10 gain with 0 variance across worlds!
        }
        tgt, diag = build_mpo_soft_target(
            probs, root_cands, action_groups, world_q, chosen_action=2, overridden=True, verified_flip=False
        )
        self.assertAlmostEqual(float(tgt.sum()), 1.0, places=5)
        # Tail action probability preserved exactly!
        self.assertAlmostEqual(float(tgt[3]), 0.10, places=5)
        # Identical cards 0 and 1 keep exact symmetry!
        self.assertAlmostEqual(float(tgt[0]), float(tgt[1]), places=6)
        # Action 2 flips to strict argmax smoothly (not degenerate 1-hot).
        self.assertEqual(int(np.argmax(tgt)), 2)
        self.assertTrue(diag["argmax_flipped"])
        self.assertGreater(float(tgt[0] + tgt[1]), 0.05)

    def test_mpo_soft_target_shrinks_noisy_worlds(self):
        probs = np.array([0.65, 0.25, 0.10], dtype=np.float32)
        root_cands = [0, 1]
        action_groups = [0, 1, -1]
        # Tiny mean +0.015 buried under huge +/-0.20 world variance -> James-Stein shrinks nearly to 0!
        world_q = {
            0: [0.50, 0.50, 0.50, 0.50],
            1: [0.70, 0.30, 0.72, 0.34],
        }
        tgt, diag = build_mpo_soft_target(
            probs, root_cands, action_groups, world_q, chosen_action=0, overridden=False, verified_flip=False
        )
        self.assertEqual(int(np.argmax(tgt)), 0)
        self.assertFalse(diag["argmax_flipped"])
        self.assertLess(diag["kl_to_prior"], 0.01)

    def test_mpo_verified_override_margin_stays_smooth(self):
        probs = np.array([0.78, 0.12, 0.10], dtype=np.float32)
        root_cands = [0, 1]
        action_groups = [0, 1, -1]
        world_q = {
            0: [0.50, 0.50, 0.50, 0.50],
            1: [0.54, 0.55, 0.53, 0.54],  # +0.04 gain, prior gap is wide (0.78 vs 0.12)
        }
        cfg = MpoTargetConfig()
        tgt, diag = build_mpo_soft_target(
            probs, root_cands, action_groups, world_q, chosen_action=1, overridden=True, verified_flip=True, cfg=cfg
        )
        self.assertEqual(int(np.argmax(tgt)), 1)
        self.assertTrue(diag["argmax_flipped"])
        self.assertGreaterEqual(float(tgt[1]), float(tgt[0]) + cfg.override_margin * 0.90 - 1e-4)
        self.assertLessEqual(float(tgt[1]), cfg.override_max_share * 0.90 + 1e-4)
        self.assertAlmostEqual(float(tgt[2]), 0.10, places=5)

    def test_counterfactual_filtering_rejects_regressions_and_labels_flips(self):
        boss_rec = dict(
            pos=_dummy_pos(3, act0=2, in_combat=True, room=3),
            policy_probs=np.array([0.65, 0.25, 0.10], dtype=np.float32),
            act=3,
            floor=48,
            in_combat=True,
            room=3,
            hp=50,
            max_hp=80,
            bosses_left=1,
            step_idx=100,
            greedy_action=0,
            chosen_action=1,
            searched=True,
            overridden=True,
            root_cands=[0, 1],
            action_groups=[0, 1, -1],
            world_q={0: [0.40, 0.42, 0.41, 0.41], 1: [0.55, 0.56, 0.54, 0.55]},
            world_visits={0: [8, 8, 8, 8], 1: [12, 12, 12, 12]},
            world_dead={0: [False] * 4, 1: [False] * 4},
            choice_stat=dict(overridden=True),
        )
        nonboss_rec = dict(
            pos=_dummy_pos(3, act0=1, in_combat=False, room=0),
            policy_probs=np.array([0.50, 0.30, 0.20], dtype=np.float32),
            act=2,
            floor=20,
            in_combat=False,
            room=0,
            hp=70,
            max_hp=80,
            bosses_left=1,
            step_idx=40,
            greedy_action=0,
            chosen_action=0,
            searched=False,
        )

        # Case 1: PUCT regression (Policy won, PUCT lost) -> MUST reject PUCT overrides!
        pol_win = dict(
            run=dict(seed="LP1T000000", outcome="won", act=2, floor=49),
            boss_outcomes={3: dict(entered=True, won=True, exit_hp=1.0, fights_won=2)},
            policy_trace=[nonboss_rec],
        )
        puct_loss = dict(
            run=dict(seed="LP1T000000", outcome="lost", act=2, floor=48),
            boss_outcomes={3: dict(entered=True, won=False, exit_hp=0.0, fights_won=1)},
            policy_trace=[nonboss_rec, boss_rec],
        )
        samples_reg, st_reg = extract_counterfactual_policy_samples(pol_win, puct_loss, ascension=10)
        self.assertEqual(st_reg["ep_rejected_regression"], 1)
        self.assertEqual(st_reg["stratum:a10_boss_flip"], 0)
        self.assertEqual(len(samples_reg), 1)
        self.assertEqual(samples_reg[0][0]["stratum"], "a10_nonboss_anchor")

        # Case 2: Whole-run flip (PUCT won, Policy lost) -> marks Boss flip & packs cleanly!
        pol_loss = dict(
            run=dict(seed="LP1T000001", outcome="lost", act=2, floor=48),
            boss_outcomes={3: dict(entered=True, won=False, exit_hp=0.0, fights_won=0)},
            policy_trace=[],
        )
        puct_win = dict(
            run=dict(seed="LP1T000001", outcome="won", act=2, floor=49),
            boss_outcomes={3: dict(entered=True, won=True, exit_hp=1.0, fights_won=2)},
            policy_trace=[nonboss_rec, boss_rec],
        )
        samples_flip, st_flip = extract_counterfactual_policy_samples(pol_loss, puct_win, ascension=10)
        self.assertEqual(st_flip["ep_whole_run_flip"], 1)
        self.assertEqual(st_flip["stratum:a10_boss_flip"], 1)
        self.assertEqual(st_flip["stratum:a10_nonboss_anchor"], 1)
        blob = pack_public_samples([puct_win["run"]], samples_flip)
        sh = validate_corpus_dict(blob)
        self.assertEqual(sh.n, 2)
        # Verify the boss_flip target flipped argmax to action 1!
        _, boss_tgt = sh.get(1)
        self.assertEqual(int(torch.argmax(boss_tgt)), 1)

    def test_extract_value_entries_packs_and_validates(self):
        ep = dict(
            run=dict(seed="LP1T000002", outcome="won", act=2, floor=49),
            value_trace=[
                dict(state=_dummy_state(act0=0, in_combat=False), act0=0, floor=5, in_combat=False, room=0, win_combat=None, exit_hp=None),
                dict(state=_dummy_state(act0=2, in_combat=True), act0=2, floor=48, in_combat=True, room=3, win_combat=1.0, exit_hp=0.65),
            ],
        )
        entries = extract_value_entries_from_trace(ep, ascension=10, source_code=1)
        self.assertEqual(len(entries), 2)
        blob = pack_value_shard([ep["run"]], entries)
        sh = validate_value_shard(blob)
        self.assertEqual(sh.n, 2)
        self.assertAlmostEqual(float(sh.targets[1, 0]), 1.0)
        self.assertAlmostEqual(float(sh.targets[1, 2]), 0.65, places=5)
        self.assertAlmostEqual(float(sh.masks[0, 1]), 0.0)
        self.assertAlmostEqual(float(sh.masks[1, 1]), 1.0)

    def test_flywheel_seed_namespaces_strictly_disjoint(self):
        prior = fcol.prior_seed_sets()
        ns1 = verify_flywheel_disjoint(1, prior)
        ns2 = verify_flywheel_disjoint(2, prior)
        s1 = {s for seq in ns1.values() for s in seq}
        s2 = {s for seq in ns2.values() for s in seq}
        self.assertTrue(s1.isdisjoint(s2))

    def test_boss_only_presets_present_and_valid(self):
        for name in ("all_boss_turn", "all_boss_deep"):
            self.assertIn(name, PUCT_PRESETS)
            cfg = PUCT_PRESETS[name]
            self.assertEqual(cfg.rooms, ("boss",))
            self.assertEqual(cfg.acts, (1, 2, 3))
            self.assertGreater(cfg.leaf_rollout_steps, 0)
            self.assertTrue(cfg.rollout_stop_next_turn)


if __name__ == "__main__":
    unittest.main()
