"""Unit tests for strictly public-history combat stall guard."""

from types import SimpleNamespace
import unittest

import numpy as np

from sts2_rl.stall_guard import (
    ACTION_END_TURN,
    ACTION_PLAY_CARD,
    CombatStallGuard,
    GuardConfig,
    TOKEN_CARD,
    TOKEN_CREATURE,
    TOKEN_POWER,
    ZONE_ALLY,
    ZONE_DISCARD,
    ZONE_ENEMY,
    ZONE_EXHAUST,
    ZONE_HAND,
)


def make_obs(
    *,
    in_combat=True,
    act=0,
    floor=8,
    turn=1,
    hp=60,
    enemy_hps=(20,),
    hand_ids=(101, 102),
    exhaust_n=0,
    player_powers=(),
    enemy_powers=(),
    candidates=None,
    step=0,
):
    header = np.zeros(34, dtype=np.int32)
    header[0] = 28
    header[6] = act
    header[7] = floor
    header[8] = hp
    header[11] = int(in_combat)
    header[13] = step

    tok_ints = []
    tok_feats = []

    # Token 0: global
    tok_ints.append([1, 0, 0, -1, 0])
    gf = np.zeros(30, dtype=np.float32)
    gf[9] = float(turn)
    tok_feats.append(gf)

    # Token 1: player creature
    player_idx = len(tok_ints)
    tok_ints.append([TOKEN_CREATURE, 10, ZONE_ALLY, -1, 0])
    pf = np.zeros(30, dtype=np.float32)
    pf[0] = float(hp)
    tok_feats.append(pf)

    # Enemies
    enemy_indices = []
    for i, ehp in enumerate(enemy_hps):
        enemy_indices.append(len(tok_ints))
        tok_ints.append([TOKEN_CREATURE, 200 + i, ZONE_ENEMY, -1, 0])
        ef = np.zeros(30, dtype=np.float32)
        ef[0] = float(ehp)
        tok_feats.append(ef)

    # Hand cards
    hand_indices = []
    for cid in hand_ids:
        hand_indices.append(len(tok_ints))
        tok_ints.append([TOKEN_CARD, cid, ZONE_HAND, -1, 0])
        tok_feats.append(np.zeros(30, dtype=np.float32))

    # Exhaust cards
    for i in range(exhaust_n):
        tok_ints.append([TOKEN_CARD, 300 + i, ZONE_EXHAUST, -1, 0])
        tok_feats.append(np.zeros(30, dtype=np.float32))

    # Player powers
    for pid, amt in player_powers:
        tok_ints.append([TOKEN_POWER, pid, ZONE_ALLY, player_idx, 0])
        wf = np.zeros(30, dtype=np.float32)
        wf[0] = float(amt)
        tok_feats.append(wf)

    # Enemy powers (attached to enemy 0)
    if enemy_indices:
        for pid, amt in enemy_powers:
            tok_ints.append([TOKEN_POWER, pid, ZONE_ENEMY, enemy_indices[0], 0])
            wf = np.zeros(30, dtype=np.float32)
            wf[0] = float(amt)
            tok_feats.append(wf)

    if candidates is None:
        # Default: play each hand card + end turn
        candidates = [(ACTION_PLAY_CARD, idx, -1, 0, 0) for idx in hand_indices]
        candidates.append((ACTION_END_TURN, -1, -1, 0, 0))

    cand_ints = np.array(candidates, dtype=np.int32)
    header[2] = len(tok_ints)
    header[3] = len(cand_ints)
    return SimpleNamespace(
        header=header,
        tok_ints=np.array(tok_ints, dtype=np.int32),
        tok_feats=np.array(tok_feats, dtype=np.float32),
        cand_ints=cand_ints,
        in_combat=in_combat,
        act=act,
        floor=floor,
        hp=hp,
        num_actions=len(cand_ints),
    )


class StallGuardTest(unittest.TestCase):
    def test_same_turn_zero_progress_loop_breaks(self):
        guard = CombatStallGuard(GuardConfig(same_turn_limit=4, same_turn_force_end_limit=8))
        raw_scores = np.array([5.0, 1.0], dtype=np.float32)  # [PLAY Havoc, END_TURN]

        for step in range(4):
            obs = make_obs(turn=12, hp=29, enemy_hps=(13,), hand_ids=(500,), exhaust_n=18, step=278 + step)
            guard.observe(obs)
            adj, mode = guard.filter_scores(obs, raw_scores)
            self.assertIsNone(mode)
            chosen = int(np.argmax(adj))
            self.assertEqual(chosen, 0)
            guard.record_action(obs, chosen, raw_choice=0, trigger=mode)

        # On step 4 (same_turn_idle == 4), Havoc must be masked out -> END_TURN selected.
        obs = make_obs(turn=12, hp=29, enemy_hps=(13,), hand_ids=(500,), exhaust_n=18, step=282)
        guard.observe(obs)
        adj, mode = guard.filter_scores(obs, raw_scores)
        self.assertEqual(mode, "same_turn")
        chosen = int(np.argmax(adj))
        self.assertEqual(chosen, 1)
        guard.record_action(obs, chosen, raw_choice=0, trigger=mode)
        self.assertEqual(guard.same_turn_triggers, 1)

    def test_legitimate_damage_infinite_never_triggers(self):
        guard = CombatStallGuard(GuardConfig(same_turn_limit=4))
        raw_scores = np.array([5.0, 1.0], dtype=np.float32)
        for step in range(25):
            # Enemy loses 1 HP every step -> real progress, zero triggers.
            obs = make_obs(turn=3, hp=50, enemy_hps=(100 - step,), hand_ids=(601,), step=step)
            guard.observe(obs)
            adj, mode = guard.filter_scores(obs, raw_scores)
            self.assertIsNone(mode)
            guard.record_action(obs, 0, raw_choice=0, trigger=mode)
        self.assertEqual(guard.same_turn_triggers, 0)
        self.assertEqual(guard.cross_turn_triggers, 0)

    def test_cross_turn_stalemate_ignores_enemy_cyclic_buff_and_breaks(self):
        guard = CombatStallGuard(GuardConfig(stagnant_turn_limit=4, stagnant_repeat_min=2))
        # Hand: [DEFEND (101), TAUNT (102), BASH (103)] + END_TURN
        # Policy strongly prefers DEFEND > TAUNT > END_TURN > BASH.
        raw_scores = np.array([4.0, 3.0, 0.5, 2.0], dtype=np.float32)
        for turn in range(1, 6):
            enemy_powers = [(77, 2)] if turn % 2 == 0 else []  # cyclic enemy Thorns
            obs = make_obs(
                turn=turn,
                hp=62,
                enemy_hps=(1,),
                hand_ids=(101, 102, 103),
                enemy_powers=enemy_powers,
            )
            guard.observe(obs)
            adj, mode = guard.filter_scores(obs, raw_scores)
            if turn < 5:
                self.assertIsNone(mode)
                guard.record_action(obs, 0, raw_choice=0, trigger=None)
                guard.record_action(obs, 1, raw_choice=1, trigger=None)
                guard.record_action(obs, 3, raw_choice=3, trigger=None)
            else:
                self.assertEqual(mode, "cross_turn")
                chosen = int(np.argmax(adj))
                self.assertEqual(chosen, 2)  # Unbanned BASH selected over repeated DEFEND/TAUNT/END_TURN
                guard.record_action(obs, chosen, raw_choice=0, trigger=mode)
        self.assertEqual(guard.cross_turn_triggers, 1)

    def test_player_power_scaling_resets_cross_turn_stagnation(self):
        guard = CombatStallGuard(GuardConfig(stagnant_turn_limit=3, stagnant_repeat_min=2))
        raw_scores = np.array([4.0, 1.0], dtype=np.float32)
        for turn in range(1, 8):
            # Player Strength grows every turn (e.g. Demon Form) -> genuine scaling, no trigger.
            obs = make_obs(turn=turn, hp=60, enemy_hps=(100,), hand_ids=(101,), player_powers=[(90, turn)])
            guard.observe(obs)
            _, mode = guard.filter_scores(obs, raw_scores)
            self.assertIsNone(mode)
            guard.record_action(obs, 0, raw_choice=0, trigger=None)
            guard.record_action(obs, 1, raw_choice=1, trigger=None)
        self.assertEqual(guard.cross_turn_triggers, 0)

    def test_reset_on_leaving_combat(self):
        guard = CombatStallGuard(GuardConfig(same_turn_limit=2))
        raw_scores = np.array([5.0, 1.0], dtype=np.float32)
        for step in range(2):
            obs = make_obs(turn=1, enemy_hps=(10,), hand_ids=(500,), step=step)
            guard.observe(obs)
            guard.record_action(obs, 0, raw_choice=0, trigger=None)
        self.assertEqual(guard.same_turn_idle, 1)
        out_obs = make_obs(in_combat=False, floor=9)
        guard.observe(out_obs)
        self.assertIsNone(guard.combat_key)
        self.assertEqual(guard.same_turn_idle, 0)


if __name__ == "__main__":
    unittest.main()
