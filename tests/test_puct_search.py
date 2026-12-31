"""Unit tests for strictly-NoSL Multi-Step PIMC-PUCT search (`sts2_rl/puct_search.py`)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from sts2_rl.puct_search import (
    PuctConfig,
    WorldPuctTree,
    choose_from_puct_worlds,
    combat_leaf_value,
    needs_puct_boundary_rescore,
    shortlist_puct_actions,
    should_trigger_puct,
)


def _fake_obs(
    *,
    num_actions: int = 3,
    in_combat: bool = True,
    act: int = 2,
    room_code: float = 3.0,
    duplicate_pair: bool = False,
):
    header = np.zeros(34, dtype=np.int32)
    header[0] = 28
    header[1] = 1 if in_combat else 11
    header[3] = num_actions
    header[6] = act
    header[7] = 50
    header[8] = 60
    header[9] = 80
    header[11] = 1 if in_combat else 0
    header[25] = 1

    tok_ints = np.zeros((num_actions + 2, 5), dtype=np.int32)
    tok_feats = np.zeros((num_actions + 2, 30), dtype=np.float32)
    tok_ints[0, 0] = 1  # GLOBAL
    tok_feats[0, 14] = room_code
    for i in range(num_actions):
        tok_ints[i + 1, 0] = 4  # CARD
        tok_ints[i + 1, 1] = 200 if (duplicate_pair and i in (1, 2)) else (100 + i)
        tok_ints[i + 1, 2] = 3  # HAND

    cand_ints = np.zeros((num_actions, 5), dtype=np.int32)
    cand_feats = np.zeros((num_actions, 20), dtype=np.float32)
    for i in range(num_actions):
        cand_ints[i, 0] = 2  # PLAY_CARD
        cand_ints[i, 1] = i + 1
        cand_ints[i, 2] = num_actions + 1  # same enemy target
        cand_ints[i, 3] = 0

    return SimpleNamespace(
        header=header,
        tok_ints=tok_ints,
        tok_feats=tok_feats,
        tok_priv=np.zeros((num_actions + 2, 2), dtype=np.int32),
        cand_ints=cand_ints,
        cand_feats=cand_feats,
        num_actions=num_actions,
        in_combat=in_combat,
        act=act,
        floor=50,
        hp=60,
        max_hp=80,
        done=False,
        victory=False,
        stuck=False,
        extra=None,
    )


class PuctSearchTests(unittest.TestCase):
    def test_combat_leaf_value_continuity_and_monotonicity(self) -> None:
        # At p_cmb = 1.0 (imminent combat win), non-final leaf equals exact p_run (zero stall cliff).
        v_near_win = np.array([0.62, 1.0, 0.70, 0.80], dtype=np.float32)
        self.assertAlmostEqual(
            combat_leaf_value(v_near_win, final_boss=False, comb_blend=0.35), 0.62, places=6
        )
        # Dangerous state with low p_cmb sharply drops below safe state.
        v_danger = np.array([0.62, 0.20, 0.30, 0.50], dtype=np.float32)
        self.assertLess(
            combat_leaf_value(v_danger, final_boss=False, comb_blend=0.35),
            combat_leaf_value(v_near_win, final_boss=False, comb_blend=0.35) - 0.15,
        )
        # Final boss blends both heads cleanly inside [0, 1].
        v_fb = np.array([0.40, 0.80, 0.50, 0.40], dtype=np.float32)
        self.assertAlmostEqual(
            combat_leaf_value(v_fb, final_boss=True, comb_blend=0.35),
            0.65 * 0.40 + 0.35 * 0.80,
            places=6,
        )

    def test_multistep_combo_discovery_beats_1ply(self) -> None:
        """Depth-2 lethal combo behind lower-prior root move beats depth-1 greedy favorite."""
        cfg = PuctConfig(
            worlds=4,
            sims_per_world=14,
            max_depth=4,
            c_puct=1.30,
            fpu_reduction=0.05,
            max_blend=0.40,
            min_gain=0.04,
            z_gate=1.25,
        )

        # Synthetic deterministic world tree:
        #   root -> a0 (greedy, p=0.58): depth-1 value=0.56, children [0->0.54, 1->0.52]
        #   root -> a1 (alt,    p=0.42): depth-1 value=0.50 (worse at 1-ply!),
        #                                but child [0->0.96 terminal win, 1->0.30]
        world_q = {0: [], 1: []}
        world_n = {0: [], 1: []}
        world_d = {0: [], 1: []}

        for w in range(4):
            jitter = 0.005 * (w - 1.5)
            tree = WorldPuctTree(
                root_slot=1,
                root_actions=[0, 1],
                root_priors={0: 0.58, 1: 0.42},
                root_value=0.55,
                cfg=cfg,
            )
            while tree.sim_idx < cfg.sims_per_world:
                path, act = tree.select_expansion()
                if act is None:
                    tree.backup(path, path[-1].leaf_value)
                    continue
                depth = len(path)
                if depth == 1 and act == 0:
                    tree.attach_child(
                        path, act, slot_id=tree.next_slot,
                        actions=[0, 1], priors={0: 0.6, 1: 0.4},
                        leaf_value=0.56 + jitter, terminal=False,
                    )
                elif depth == 1 and act == 1:
                    tree.attach_child(
                        path, act, slot_id=tree.next_slot,
                        actions=[0, 1], priors={0: 0.55, 1: 0.45},
                        leaf_value=0.50 + jitter, terminal=False,
                    )
                elif depth == 2 and path[1] is tree.root.children.get(0):
                    val = (0.54 if act == 0 else 0.52) + jitter
                    tree.attach_child(
                        path, act, slot_id=tree.next_slot,
                        actions=[], priors={}, leaf_value=val, terminal=True,
                    )
                elif depth == 2 and path[1] is tree.root.children.get(1):
                    val = (0.96 if act == 0 else 0.30) + jitter
                    tree.attach_child(
                        path, act, slot_id=tree.next_slot,
                        actions=[], priors={}, leaf_value=val, terminal=True,
                    )
                tree.next_slot += 1

            q_w, n_w, d_w = tree.root_summary()
            for a in (0, 1):
                world_q[a].append(q_w[a])
                world_n[a].append(n_w[a])
                world_d[a].append(d_w[a])

        chosen, stat = choose_from_puct_worlds(
            [0, 1], world_q, world_n, world_d, {0: -0.54, 1: -0.87}, cfg
        )
        self.assertEqual(chosen, 1)
        self.assertTrue(stat["overridden"])
        self.assertGreater(stat["mean_diff"], 0.15)
        self.assertEqual(stat["world_wins"], 4)

    def test_override_gate_rejects_higher_death_or_noisy_gain(self) -> None:
        cfg = PuctConfig(worlds=4, min_gain=0.03, z_gate=1.50, strong_gain=0.09, min_world_wins_frac=0.50)
        # Candidate 1 has higher mean Q but suffers a confirmed world death -> rejected!
        chosen, stat = choose_from_puct_worlds(
            [0, 1],
            {0: [0.50, 0.50, 0.50, 0.50], 1: [0.90, 0.90, 0.90, 0.00]},
            {0: [8, 8, 8, 8], 1: [8, 8, 8, 8]},
            {0: [False, False, False, False], 1: [False, False, False, True]},
            {0: -0.5, 1: -0.9},
            cfg,
        )
        self.assertEqual(chosen, 0)
        self.assertFalse(stat["overridden"])

        # Candidate 1 beats greedy only in 1/4 worlds (lucky outlier) -> rejected by min_world_wins_frac!
        chosen2, stat2 = choose_from_puct_worlds(
            [0, 1],
            {0: [0.50, 0.50, 0.50, 0.50], 1: [0.85, 0.49, 0.49, 0.49]},
            {0: [8, 8, 8, 8], 1: [8, 8, 8, 8]},
            {0: [False, False, False, False], 1: [False, False, False, False]},
            {0: -0.5, 1: -0.9},
            cfg,
        )
        self.assertEqual(chosen2, 0)
        self.assertFalse(stat2["overridden"])

        # Candidate 1 rescues 2 confirmed deaths -> accepted!
        chosen3, stat3 = choose_from_puct_worlds(
            [0, 1],
            {0: [0.00, 0.00, 0.50, 0.50], 1: [0.60, 0.55, 0.52, 0.51]},
            {0: [8, 8, 8, 8], 1: [8, 8, 8, 8]},
            {0: [True, True, False, False], 1: [False, False, False, False]},
            {0: -0.5, 1: -0.9},
            cfg,
        )
        self.assertEqual(chosen3, 1)
        self.assertTrue(stat3["overridden"])

    def test_tactical_dedup_and_trigger(self) -> None:
        obs = _fake_obs(num_actions=3, in_combat=True, act=2, room_code=3.0, duplicate_pair=True)
        # Actions 1 and 2 are identical copies of the same card targeting the same enemy.
        logits = np.array([1.0, 0.4, 0.4], dtype=np.float32)
        cands, priors, g_prob, gap = shortlist_puct_actions(
            obs, logits, 0, top_k=4, min_prob=0.04, always_keep_second=True
        )
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0], 0)
        self.assertAlmostEqual(sum(priors.values()), 1.0, places=6)
        self.assertLess(gap, 0.15)  # Combined prob of copies 1+2 exceeds greedy 0!

        cfg = PuctConfig(acts=(3,), rooms=("boss",), max_prob_threshold=0.90, max_prob_gap=0.35)
        trig, rcands, _, _ = should_trigger_puct(obs, logits, 0, cfg)
        self.assertTrue(trig)
        self.assertEqual(rcands, cands)

        # Act 1 normal combat must NOT trigger Act 3 Boss-only config.
        obs_a1 = _fake_obs(num_actions=3, in_combat=True, act=0, room_code=1.0)
        trig_a1, _, _, _ = should_trigger_puct(obs_a1, logits, 0, cfg)
        self.assertFalse(trig_a1)
        self.assertIsInstance(needs_puct_boundary_rescore(obs, logits, 0, cfg, is_root=True), bool)


if __name__ == "__main__":
    unittest.main()
