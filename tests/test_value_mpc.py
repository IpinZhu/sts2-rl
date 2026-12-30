"""Unit tests for Stage 1C strictly-NoSL Value-Guided Stochastic MPC."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from sts2_rl.value_mpc import (
    ValueMpcConfig,
    choose_from_value_rollouts,
    evaluate_value_leaf,
    is_combat_scout_risky,
    should_trigger_mpc,
)


def _fake_obs(*, in_combat: bool, kind: int, act: int = 2, floor: int = 50, hp: int = 60, room: int = 3, done: bool = False, victory: bool = False):
    header = np.zeros(34, dtype=np.int32)
    header[0] = 28
    header[1] = kind
    header[6] = act
    header[7] = floor
    header[11] = 1 if in_combat else 0
    tok_ints = np.array([[1, 10, 1, -1, 0], [1, 20, 1, -1, 0]], dtype=np.int32)
    tok_feats = np.zeros((2, 30), dtype=np.float32)
    tok_feats[0, 14] = float(room)
    cand_ints = np.array([[7, 0, -1, 10, 0], [7, 1, -1, 20, 0]], dtype=np.int32)
    cand_feats = np.zeros((2, 20), dtype=np.float32)
    return SimpleNamespace(
        header=header,
        in_combat=in_combat,
        act=act,
        floor=floor,
        hp=hp,
        max_hp=80,
        done=done,
        victory=victory,
        stuck=False,
        num_actions=2,
        tok_ints=tok_ints,
        tok_feats=tok_feats,
        cand_ints=cand_ints,
        cand_feats=cand_feats,
    )


class ValueMpcTests(unittest.TestCase):
    def test_trigger_separates_ooc_and_combat_domains(self):
        cfg = ValueMpcConfig()
        # Contested CardReward (kind=3) triggers OOC domain.
        obs_card = _fake_obs(in_combat=False, kind=3, room=0)
        dom, cands, _ = should_trigger_mpc(obs_card, np.array([0.2, 0.0]), 0, cfg)
        self.assertEqual(dom, "ooc")
        self.assertEqual(cands, [0, 1])

        # High-confidence CardReward skips OOC search.
        dom2, cands2, _ = should_trigger_mpc(obs_card, np.array([4.0, 0.0]), 0, cfg)
        self.assertIsNone(dom2)
        self.assertEqual(cands2, [0])

        # Contested Boss combat triggers combat domain; normal combat does not.
        obs_boss = _fake_obs(in_combat=True, kind=1, room=3)
        dom3, cands3, _ = should_trigger_mpc(obs_boss, np.array([0.1, 0.0]), 0, cfg)
        self.assertEqual(dom3, "combat")
        self.assertEqual(cands3, [0, 1])

        obs_norm = _fake_obs(in_combat=True, kind=1, room=1)
        dom4, _, _ = should_trigger_mpc(obs_norm, np.array([0.1, 0.0]), 0, cfg)
        self.assertIsNone(dom4)

    def test_evaluate_value_leaf_uses_calibrated_v_without_horizon_cliff(self):
        rm_final = dict(floor=50, act=2, final_boss=True, hp=60, max_hp=80, potions=1)
        rm_mid = dict(floor=17, act=0, final_boss=False, hp=60, max_hp=80, potions=1)

        # Final boss exit -> exact 1.0; death -> exact 0.0.
        obs_exit = _fake_obs(in_combat=False, kind=5, act=2, floor=50, room=0)
        self.assertEqual(evaluate_value_leaf(obs_exit, np.array([0.7, 0.9, 0.8, 0.9]), rm_final, domain="combat"), (1.0, 1))
        obs_dead = _fake_obs(in_combat=True, kind=12, done=True, victory=False)
        self.assertEqual(evaluate_value_leaf(obs_dead, None, rm_mid, domain="combat"), (0.0, 0))

        # Mid-run combat exit AND combat horizon both read calibrated V_phi[0] smoothly!
        obs_mid_exit = _fake_obs(in_combat=False, kind=5, act=0, floor=17, room=0)
        self.assertEqual(evaluate_value_leaf(obs_mid_exit, np.array([0.62, 1.0, 0.8, 0.9]), rm_mid, domain="combat"), (0.62, 1))
        obs_mid_hor = _fake_obs(in_combat=True, kind=1, act=0, floor=17, room=3)
        self.assertEqual(evaluate_value_leaf(obs_mid_hor, np.array([0.60, 0.9, 0.7, 0.8]), rm_mid, domain="combat"), (0.60, -1))

    def test_choose_from_value_rollouts_respects_death_guard_and_min_gain(self):
        cfg = ValueMpcConfig(combat_min_gain=0.025, combat_z_gate=1.25, ooc_min_gain=0.020)
        lp = {0: -0.6, 1: -0.8}

        # Clear consistent +0.06 gain across 4 CRN worlds -> overrides!
        chosen, st = choose_from_value_rollouts(
            [0, 1],
            {0: [0.50, 0.52, 0.48, 0.50], 1: [0.56, 0.58, 0.55, 0.56]},
            {0: [1, 1, 1, 1], 1: [1, 1, 1, 1]},
            lp,
            domain="combat",
            cfg=cfg,
        )
        self.assertEqual(chosen, 1)
        self.assertTrue(st["overridden"])

        # Higher mean score BUT strictly more confirmed deaths -> MUST NOT override!
        chosen2, st2 = choose_from_value_rollouts(
            [0, 1],
            {0: [0.40, 0.40, 0.40, 0.40], 1: [0.00, 0.90, 0.90, 0.90]},
            {0: [1, 1, 1, 1], 1: [0, 1, 1, 1]},
            lp,
            domain="combat",
            cfg=cfg,
        )
        self.assertEqual(chosen2, 0)
        self.assertFalse(st2["overridden"])

        # Deterministic 1-world OOC gain >= 0.020 -> overrides cleanly.
        chosen3, st3 = choose_from_value_rollouts(
            [0, 1],
            {0: [0.55], 1: [0.60]},
            {0: [1], 1: [1]},
            lp,
            domain="ooc",
            cfg=cfg,
        )
        self.assertEqual(chosen3, 1)
        self.assertTrue(st3["overridden"])

    def test_scout_risk_gate_detects_value_drop(self):
        cfg = ValueMpcConfig(combat_scout_v_drop=0.035)
        rm = dict(floor=17, act=0, final_boss=False, hp=60, max_hp=80, potions=0)
        obs_ok = _fake_obs(in_combat=False, kind=5, act=0, floor=17, hp=58, room=0)
        self.assertFalse(is_combat_scout_risky(obs_ok, 0.65, 1, 0.66, rm, cfg))
        self.assertTrue(is_combat_scout_risky(obs_ok, 0.60, 1, 0.66, rm, cfg))


if __name__ == "__main__":
    unittest.main()
