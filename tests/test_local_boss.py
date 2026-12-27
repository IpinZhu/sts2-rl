from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import analyze_local_boss as analysis
from scripts import collect_local_boss as audit
from scripts import eval_local_boss_handoff as trial
from scripts import eval_local_boss_opening as opening


class BossTests(TestCase):
    def test_offers_and_trigger_are_legal_and_scoped(self):
        o = SimpleNamespace(act=2, gold=150, decision=SimpleNamespace(name="SHOP"),
                            cand_ints=np.array([[14, 0, -1, 0, 0], [14, 1, -1, 0, 0],
                                                [11, -1, -1, 0, 0], [3, 2, -1, 0, 0]]),
                            tok_ints=np.array([[4, 1], [5, 2], [6, 3]]))
        with patch.object(trial, "vocab", return_value=["", "CARD.A", "RELIC.B", "POTION.C"]):
            self.assertEqual(trial.offers(o), [1])
            self.assertTrue(trial.trigger("shop", o, 2))
            self.assertFalse(trial.trigger("shop", o, 1))
            o.gold = 149
            self.assertFalse(trial.trigger("shop", o, 2))
            o.gold, o.act = 400, 1
            self.assertFalse(trial.trigger("shop", o, 2))

    def test_last_exit_and_opportunity_are_distinct(self):
        row = dict(shops=[], maps=[dict(options=[5, 6], picked=6, gold=300)])
        with (patch.object(analysis, "vocab", return_value=[""]*5 + ["MAPNODE:Shop"]),
              patch.object(trial, "extra_item", side_effect=lambda i: i == 2)):
            self.assertEqual(analysis.economy(row)["exit_group"], "no_visit")
            row["shops"].append(dict(floor=38, kind=11, gold=400, offers=[[2, 160]]))
            self.assertEqual(analysis.economy(row)["exit_group"], "relic_or_potion")
            row["shops"].append(dict(floor=43, kind=11, gold=80, offers=[]))
            result = analysis.economy(row)
            self.assertEqual(result["exit_group"], "below_300_at_exit")
            self.assertEqual(result["left_buyable"], 1)
            self.assertEqual(result["bypass_rich"], 1)

    def test_boss_only_uses_final_room(self):
        o = SimpleNamespace(act=2, in_combat=True, tok_feats=np.zeros((1, 22)))
        o.tok_feats[0, 14] = 3
        self.assertTrue(trial.trigger("boss", o, None))
        o.in_combat = False
        self.assertFalse(trial.trigger("boss", o, None))
        o.in_combat = True
        o.tok_feats[0, 14] = 2
        self.assertFalse(trial.trigger("boss", o, None))

    def test_sample_ignores_outcomes_and_input_order(self):
        rows = [dict(boss=i, run=dict(seed=f"S{i}{j}", outcome="lost"), actions=[{}])
                for i in range(3) for j in range(8)]
        with patch.object(trial, "PER_BOSS", 3):
            def sample():
                return {r["run"]["seed"] for r in trial.subset(rows, "boss")}
            expected = sample()
            self.assertEqual(len(expected), 9)
            rows.reverse()
            for r in rows:
                r["run"]["outcome"] = "won"
            self.assertEqual(sample(), expected)

    def test_truncation_is_not_a_loss(self):
        pairs = [dict(reference=dict(outcome=a), run=dict(outcome=b))
                 for a, b in [("won", "truncated"), ("lost", "won"), ("lost", "engine_failed")]]
        stats = trial.effect(pairs)
        self.assertEqual((stats["unknown_pairs"], stats["gained"], stats["lost"]), (2, 1, 0))

    def test_tie_aware_auc(self):
        self.assertEqual(analysis.auc(np.array([0, 1, 0]), np.array([0.2, 0.5, 0.5])), 0.75)

    def test_opening_routes_only_turn_one_and_preserves_order(self):
        observations = []
        for turn in (2, 1, 4):
            o = SimpleNamespace(tok_feats=np.zeros((1, 22)), num_actions=2)
            o.tok_feats[0, 9] = turn
            observations.append(o)
        teacher = SimpleNamespace(probabilities=lambda batch: [np.array([0.1, 0.9]) for _ in batch])
        with (patch.object(opening.arch, "public_position", return_value=None),
              patch.object(opening.stable, "greedy", return_value=[0, 0])):
            answers = opening.Opening(teacher, None).probabilities(observations)
        self.assertEqual([a.argmax() for a in answers], [0, 1, 0])

    def test_teacher_index_tape_requires_the_same_public_frame(self):
        teacher = SimpleNamespace(probabilities=lambda batch: [np.array([0.3, 0.7])])
        policy = opening.FirstTurnTape(teacher)
        obs = SimpleNamespace(tok_feats=np.ones((1, 22)), num_actions=2, key="first")
        with patch.object(trial, "digest_frame", side_effect=lambda o: o.key):
            policy.probabilities([obs])
            policy.read_only = True
            self.assertEqual(policy.probabilities([obs])[0].tolist(), [0, 1])
            obs.key = "different"
            with self.assertRaises(KeyError):
                policy.probabilities([obs])

    def test_predictors_do_not_read_outcomes_or_later_turns(self):
        row = dict(deck=dict(relics=[], cards=[[1, 1, 0, 0]]), actions=[dict(potions=[])])
        metrics = dict(hp=80, max_hp=80, gold=250, potions=0, relics=0, boss="Queen", cards=1, upgraded=1)
        with patch.object(analysis, "vocab", return_value=["", "CARD.A"]):
            before = analysis.design(row, dict(metrics, won=0))
            row["actions"].append(dict(potions=[1]))
            self.assertEqual(analysis.design(row, dict(metrics, won=1)), before)

    def test_potions_exclude_shop_stock(self):
        obs = SimpleNamespace(tok_ints=np.array([[6, 1, 1], [6, 2, 8], [4, 3, 1]]))
        self.assertEqual(audit.tokens(obs, 6, 1).tolist(), [True, False, False])
