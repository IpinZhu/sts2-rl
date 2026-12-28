"""Unit tests for RQ2 NoSL bounded online combat search logic."""

from types import SimpleNamespace
import unittest

import numpy as np

from sts2_rl.combat_search import (
    SearchConfig,
    TOKEN_CREATURE,
    TOKEN_POTION,
    ZONE_ENEMY,
    choose_from_crn_rollouts,
    derive_world_seeds,
    evaluate_rollout_leaf,
    is_final_boss_fight,
    is_scout_outcome_risky,
    shortlist_candidates,
    to_public_position,
)


def fake_obs(
    *,
    in_combat=True,
    done=False,
    victory=False,
    stuck=False,
    act=0,
    floor=16,
    hp=50,
    max_hp=80,
    room=3,
    bosses_left=1,
    enemy_hps=(40,),
    potions=2,
):
    header = np.zeros(34, dtype=np.int32)
    header[0] = 28
    header[6] = act
    header[7] = floor
    header[8] = hp
    header[9] = max_hp
    header[11] = int(in_combat)
    header[25] = bosses_left
    tok_ints = [[1, 0, 0, -1, 0]]
    gf = np.zeros(30, dtype=np.float32)
    gf[14] = float(room)
    tok_feats = [gf]
    for ehp in enemy_hps:
        tok_ints.append([TOKEN_CREATURE, 100, ZONE_ENEMY, -1, 0])
        ef = np.zeros(30, dtype=np.float32)
        ef[0] = float(ehp)
        tok_feats.append(ef)
    for _ in range(potions):
        tok_ints.append([TOKEN_POTION, 200, 0, -1, 0])
        tok_feats.append(np.zeros(30, dtype=np.float32))
    return SimpleNamespace(
        header=header,
        tok_ints=np.array(tok_ints, dtype=np.int32),
        tok_feats=np.array(tok_feats, dtype=np.float32),
        tok_priv=np.zeros((len(tok_ints), 2), dtype=np.float32),
        cand_ints=np.zeros((2, 5), dtype=np.int32),
        cand_feats=np.zeros((2, 20), dtype=np.float32),
        num_actions=2,
        extra=None,
        in_combat=in_combat,
        done=done,
        victory=victory,
        stuck=stuck,
        act=act,
        floor=floor,
        hp=hp,
        max_hp=max_hp,
    )


class CombatSearchTest(unittest.TestCase):
    def test_shortlist_skips_high_confidence_and_keeps_greedy_first(self):
        cfg = SearchConfig(max_prob_threshold=0.85, max_prob_gap=0.20, top_k=3, min_cand_prob=0.05)
        # Very confident -> no search
        cands, pmax = shortlist_candidates(np.array([10.0, 0.0, -2.0]), 0, cfg)
        self.assertEqual(cands, [0])
        self.assertGreater(pmax, 0.99)
        # Uncertain -> shortlists top_k with greedy first
        cands, pmax = shortlist_candidates(np.array([1.2, 1.0, 0.5, -5.0]), 0, cfg)
        self.assertEqual(cands, [0, 1, 2])
        self.assertLess(pmax, 0.85)

    def test_shortlist_deduplicates_identical_cards_and_keeps_distinct_targets(self):
        cfg = SearchConfig(max_prob_threshold=0.85, max_prob_gap=0.20, top_k=3, min_cand_prob=0.05)
        obs = fake_obs(enemy_hps=(40, 30))
        # Tokens: 0=GLOBAL, 1=ENEMY_A, 2=ENEMY_B, 3=STRIKE#1, 4=STRIKE#2, 5=DEFEND
        tok_ints = np.array([
            [1, 0, 0, -1, 0],
            [2, 100, 2, -1, 0],
            [2, 100, 2, -1, 0],
            [4, 501, 3, -1, 0],
            [4, 501, 3, -1, 0],
            [4, 502, 3, -1, 0],
        ], dtype=np.int32)
        tok_feats = np.zeros((6, 30), dtype=np.float32)
        tok_feats[0, 14] = 3.0
        tok_feats[1, 0] = 40.0
        tok_feats[2, 0] = 30.0
        # Actions: 0=STRIKE#1->ENEMY_A, 1=STRIKE#2->ENEMY_A (duplicate of 0!), 2=STRIKE#1->ENEMY_B, 3=DEFEND
        obs.tok_ints = tok_ints
        obs.tok_feats = tok_feats
        obs.tok_priv = np.zeros((6, 2), dtype=np.float32)
        obs.cand_ints = np.array([
            [2, 3, 1, 0, 0],
            [2, 4, 1, 0, 0],
            [2, 3, 2, 0, 0],
            [2, 5, -1, 0, 0],
        ], dtype=np.int32)
        obs.cand_feats = np.zeros((4, 20), dtype=np.float32)
        obs.num_actions = 4
        # Two Strikes on Enemy A sum to ~0.92 -> no search triggered!
        cands_hi, gprob_hi = shortlist_candidates(np.array([2.0, 2.0, -1.0, -1.0]), 0, cfg, obs=obs)
        self.assertEqual(cands_hi, [0])
        self.assertGreater(gprob_hi, 0.85)
        # Split across Strike->A (2 copies ~0.48), Strike->B (~0.27), Defend (~0.25) -> skips duplicate #1!
        cands_unc, _ = shortlist_candidates(np.array([0.0, 0.0, 0.1, 0.05]), 2, cfg, obs=obs)
        self.assertEqual(cands_unc[0], 2)
        self.assertIn(0, cands_unc)
        self.assertNotIn(1, cands_unc)
        self.assertIn(3, cands_unc)

    def test_final_boss_detection_handles_a10_double_boss(self):
        a0_final = fake_obs(act=2, room=3, bosses_left=1)
        a10_first_act3_boss = fake_obs(act=2, room=3, bosses_left=2)
        a10_second_act3_boss = fake_obs(act=2, room=3, bosses_left=1)
        act2_boss = fake_obs(act=1, room=3, bosses_left=1)
        self.assertTrue(is_final_boss_fight(a0_final))
        self.assertFalse(is_final_boss_fight(a10_first_act3_boss))
        self.assertTrue(is_final_boss_fight(a10_second_act3_boss))
        self.assertFalse(is_final_boss_fight(act2_boss))

    def test_leaf_value_ordering_win_beats_horizon_beats_loss(self):
        cfg = SearchConfig()
        root = dict(hp=60, max_hp=80, potions=2, enemy_hp=100, final_boss=False, floor=16, act=0)
        win_high, wf1 = evaluate_rollout_leaf(fake_obs(in_combat=False, hp=60, potions=2), root, cfg)
        win_pot_used, wf2 = evaluate_rollout_leaf(fake_obs(in_combat=False, hp=60, potions=1), root, cfg)
        win_low, wf3 = evaluate_rollout_leaf(fake_obs(in_combat=False, hp=5, potions=0), root, cfg)
        horizon, wf4 = evaluate_rollout_leaf(fake_obs(in_combat=True, hp=55, enemy_hps=(10,)), root, cfg)
        loss, wf5 = evaluate_rollout_leaf(fake_obs(done=True, victory=False, hp=0), root, cfg)
        self.assertEqual((wf1, wf2, wf3, wf4, wf5), (1, 1, 1, -1, 0))
        self.assertGreater(win_high, win_pot_used)
        self.assertGreater(win_pot_used, win_low)
        self.assertGreater(win_low, horizon)
        self.assertGreater(horizon, loss)

    def test_conservative_crn_override_gate(self):
        cfg = SearchConfig(worlds=4, min_gain=0.03, z_gate=0.75, strong_gain=0.25)
        # Clear consistent rescue -> overrides to candidate 1
        chosen, stat = choose_from_crn_rollouts(
            [0, 1],
            {0: [0.0, 0.0, 1.1, 0.0], 1: [1.1, 1.0, 1.1, 1.2]},
            {0: [0, 0, 1, 0], 1: [1, 1, 1, 1]},
            cfg,
        )
        self.assertEqual(chosen, 1)
        self.assertTrue(stat["overridden"])

        # Candidate 1 has slightly higher mean HP on wins but loses an extra world -> rejected!
        chosen2, stat2 = choose_from_crn_rollouts(
            [0, 1],
            {0: [1.0, 1.0, 1.0, 1.0], 1: [1.45, 1.45, 1.45, 0.0]},
            {0: [1, 1, 1, 1], 1: [1, 1, 1, 0]},
            cfg,
        )
        self.assertEqual(chosen2, 0)
        self.assertFalse(stat2["overridden"])

        # Tiny noisy gain below z_gate -> stays with greedy 0
        chosen3, stat3 = choose_from_crn_rollouts(
            [0, 1],
            {0: [1.10, 1.20, 1.00, 1.10], 1: [1.25, 1.05, 1.15, 1.10]},
            {0: [1, 1, 1, 1], 1: [1, 1, 1, 1]},
            cfg,
        )
        self.assertEqual(chosen3, 0)
        self.assertFalse(stat3["overridden"])

        # Horizon-cliff artifact (base unfinished -1 vs cand 1, zero deaths) -> rejected!
        chosen4, stat4 = choose_from_crn_rollouts(
            [0, 1],
            {0: [1.40, 1.40, 0.60, 0.60], 1: [1.42, 1.42, 1.42, 1.42]},
            {0: [1, 1, -1, -1], 1: [1, 1, 1, 1]},
            cfg,
        )
        self.assertEqual(chosen4, 0)
        self.assertFalse(stat4["overridden"])

    def test_scout_risk_detection(self):
        cfg = SearchConfig(scout_worlds=2, scout_hp_loss_frac=0.20, scout_exit_hp_frac=0.45, scout_final_low_hp=18)
        root = dict(hp=70, max_hp=80, potions=2, enemy_hp=60, final_boss=False, floor=12, act=0)
        # Clean win losing only 6 HP, keeping potions -> NOT risky
        self.assertFalse(is_scout_outcome_risky(fake_obs(in_combat=False, hp=64, max_hp=80, potions=2), root, 1, cfg))
        # Entered below 45% HP but took ZERO damage and kept potions -> NOT risky!
        low_root = dict(root, hp=30)
        self.assertFalse(is_scout_outcome_risky(fake_obs(in_combat=False, hp=30, max_hp=80, potions=2), low_root, 1, cfg))
        # Entered below 45% HP and took damage -> risky!
        self.assertTrue(is_scout_outcome_risky(fake_obs(in_combat=False, hp=26, max_hp=80, potions=2), low_root, 1, cfg))
        # Heavy HP loss (>=16 HP) -> risky
        self.assertTrue(is_scout_outcome_risky(fake_obs(in_combat=False, hp=50, max_hp=80, potions=2), root, 1, cfg))
        # Used a potion -> risky
        self.assertTrue(is_scout_outcome_risky(fake_obs(in_combat=False, hp=68, max_hp=80, potions=1), root, 1, cfg))
        # Confirmed death -> risky
        self.assertTrue(is_scout_outcome_risky(fake_obs(done=True, victory=False, hp=0, max_hp=80, potions=2), root, 0, cfg))
        # Final boss: clean 40 HP win NOT risky, razor-thin 8 HP win IS risky
        root_fb = dict(root, final_boss=True)
        self.assertFalse(is_scout_outcome_risky(fake_obs(done=True, victory=True, hp=40, max_hp=80, potions=0), root_fb, 1, cfg))
        self.assertTrue(is_scout_outcome_risky(fake_obs(done=True, victory=True, hp=8, max_hp=80, potions=2), root_fb, 1, cfg))

    def test_to_public_position_allows_only_auto_steps_and_blocks_priv(self):
        obs = fake_obs()
        obs.extra = {"auto_steps": 3}
        pos = to_public_position(obs, allow_auto_steps=True)
        self.assertEqual(tuple(pos.header.shape), (34,))
        with self.assertRaises(ValueError):
            to_public_position(obs, allow_auto_steps=False)
        obs.extra = {"auto_steps": 1, "secret": 42}
        with self.assertRaises(ValueError):
            to_public_position(obs, allow_auto_steps=True)
        obs.extra = None
        obs.tok_priv[0, 0] = 1.0
        with self.assertRaises(ValueError):
            to_public_position(obs, allow_auto_steps=True)

    def test_derive_world_seeds_deterministic_and_distinct(self):
        a = derive_world_seeds(20270301, 0, 42, 6)
        b = derive_world_seeds(20270301, 0, 42, 6)
        c = derive_world_seeds(20270301, 1, 42, 6)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 6)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
