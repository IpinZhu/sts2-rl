from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from scripts import analyze_local_early_boss as analysis
from scripts import check_local_early_boss as check
from scripts import local_early_boss as trial
from scripts import recheck_local_early_boss as recheck


def game(seed="a", last=2, won=True):
    entries = [dict(index=j+1, encounter=f"boss{j}", digest=f"frame{j}") if j <= last else None
               for j in range(3)]
    return dict(run=dict(seed=seed, act=last, outcome="won" if won else "lost", decisions=last+2,
                         reason=None, floor=last*16+17), entries=entries, matched=True,
                tape=[0]*(last+2), teacher_steps=[])


def fixture():
    batch = {k: [game()] for k in trial.ARMS}
    for k in ("Act1", "Both"):
        r = batch[k][0]
        r["tape"][1] = 1
        r["entries"][1]["digest"] = "changed"
        r["teacher_steps"].append(1)
    for k in ("Act2", "Both"):
        batch[k][0]["tape"][2] = 2
        batch[k][0]["teacher_steps"].append(2)
    return batch


class EarlyBossTests(TestCase):
    def test_duplicate_candidates_use_public_features(self):
        obs = SimpleNamespace(cand_ints=np.array([[2, 0, -1, 8, 0], [2, 1, -1, 8, 0]]),
                              tok_ints=np.array([[4, 3, 8], [4, 3, 8]]),
                              tok_feats=np.ones((2, 2)), cand_feats=np.zeros((2, 2)))
        self.assertEqual(recheck.candidate(obs, 0), recheck.candidate(obs, 1))
        obs.tok_feats[1, 0] = 3
        self.assertNotEqual(recheck.candidate(obs, 0), recheck.candidate(obs, 1))

    def test_fixed_replay_rejects_student_disagreement(self):
        a = game()
        b = deepcopy(a)
        b["tape"][1] = 1
        with self.assertRaisesRegex(ValueError, "outside teacher"):
            recheck.FixedActions(None, [a], [b], None)

    def test_split(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        trial.check_split(ck, ck)
        self.assertEqual(len(set(trial.SEEDS)), 2048)
        self.assertEqual(trial.SEEDS[-1], "LZHE0007FF")
        with self.assertRaises(ValueError):
            trial.check_split(dict(ck, train_seeds=trial.SEEDS[:1]), ck)

    def test_both_inherits_act1(self):
        batch = fixture()
        trial.validate(batch, ["a"])
        start = trial.branch_start(batch["Act1"][0], 1)
        self.assertEqual(start["tape"], [0, 1])
        self.assertEqual(start["start"]["digest"], "changed")
        self.assertNotIn("run", start)
        self.assertNotIn("teacher_steps", start)
        batch["Both"][0]["entries"][1] = batch["Base"][0]["entries"][1]
        with self.assertRaises(ValueError):
            trial.validate(batch, ["a"])

    def test_unexpected_first_difference(self):
        batch = fixture()
        batch["Act2"][0]["teacher_steps"] = [3]
        with self.assertRaisesRegex(ValueError, "outside teacher"):
            trial.validate(batch, ["a"])

    def test_changed_result_requires_different_action(self):
        batch = fixture()
        batch["Act2"][0]["tape"][2] = 0
        batch["Act2"][0]["run"]["outcome"] = "lost"
        with self.assertRaisesRegex(ValueError, "without intervention"):
            trial.validate(batch, ["a"])

    def test_shared_preboss_loss(self):
        r = game(last=0, won=False)
        r["entries"][0] = None
        engines = Mock()
        result = trial.intervene(engines, [r], None, None, None, 0)
        self.assertEqual(result, [r])
        engines.call.assert_not_called()
        batch = {k: deepcopy(result) for k in trial.ARMS}
        trial.validate(batch, ["a"])
        batch["Act1"][0]["tape"][0] = 2
        with self.assertRaisesRegex(ValueError, "before intervention"):
            trial.validate(batch, ["a"])

    def test_boss_room_only(self):
        o = SimpleNamespace(in_combat=True, tok_feats={(0, 14): 3})
        self.assertTrue(trial.is_boss(o))
        o.in_combat = False
        self.assertFalse(trial.is_boss(o))
        o.in_combat = True
        o.tok_feats[0, 14] = 2
        self.assertFalse(trial.is_boss(o))

    def test_direct_check_detects_same_outcome_shift(self):
        original = fixture()
        other = deepcopy(original)
        self.assertEqual(check.compare(original, other), [])
        other["Both"][0]["tape"][2] = 0
        change, = check.compare(original, other)
        self.assertTrue(change["teacher"])
        self.assertFalse(change["changed_outcome"])

    def test_bad_entry_prevents_teacher_call(self):
        engines, teacher = Mock(), Mock()
        obs = SimpleNamespace(act=1, in_combat=True, tok_feats={(0, 14): 3})
        engines.call.return_value = {0: (obs, None)}
        start = trial.branch_start(game(), 1)
        with (patch.object(trial.arch, "outcome", return_value=(None, None)),
              patch.object(trial.arch, "set_frame"), patch.object(trial.arch, "check_visible"),
              patch.object(trial, "entry", return_value=dict(digest="unexpected")),
              self.assertRaisesRegex(ValueError, "Boss entry mismatch")):
            trial.play(engines, [start], None, None, teacher, 1)
        teacher.probabilities.assert_not_called()

    def test_impact_and_unknowns(self):
        batch = fixture()
        for k in trial.ARMS:
            batch[k].append(game("b"))
            batch[k].append(game("c"))
        batch["Base"][0] = game(last=0, won=False)
        batch["Act1"][1]["run"]["outcome"] = "lost"
        batch["Act1"][2]["run"]["outcome"] = "truncated"
        report = analysis.summarize(analysis.flatten(batch))
        self.assertEqual(report["common"], 2)
        self.assertEqual(report["comparisons"]["Act1"]["unknown_pairs"], 1)
        self.assertEqual(report["comparisons"]["Act2"]["complete_pairs"], 3)
        self.assertEqual(report["comparisons"]["Act1"]["delta_pp"], 0)
        self.assertEqual(report["handoff"]["Act1"]["total"]["rescued_wins"], 1)
        self.assertEqual(report["handoff"]["Act1"]["total"]["both_advanced"]["lost"], 1)
        self.assertEqual(report["excluded"][0]["seed"], "c")
