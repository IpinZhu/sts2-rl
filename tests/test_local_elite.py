from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from scripts import analyze_local_elite as diagnostics
from scripts import collect_local_elite as study
from scripts import eval_local_elite as evaluation
from scripts import train_local_elite as training


def frame(act=0, room=2):
    h = np.zeros(34, dtype=np.int32)
    h[[0, 2, 3, 6, 11, 16]] = [28, 1, 2, act, 1, 1]
    feats = np.zeros((1, 30), dtype=np.float32)
    feats[0, 14] = room
    return SimpleNamespace(act=act, floor=6, hp=40, max_hp=80, num_actions=2, in_combat=True,
                           stuck=False, done=False, header=h, tok_feats=feats, tok_ints=np.zeros((1, 5)),
                           extra=None, tok_priv=np.zeros((1, 2)), cand_ints=np.zeros((2, 5)), cand_feats=np.zeros((2, 20)))


def engine(events):
    seq = iter(events)
    return SimpleNamespace(call=lambda _: {0: (next(seq), None)})


@patch.object(study.arch, "check_visible")
@patch.object(study.early, "entry", return_value=dict(index=1))
class EliteTests(TestCase):
    def test_fresh_schedule(self, *_):
        ck = dict(train_seeds=[], validation_seeds=[])
        study.check_split({"first": ck}, ck)
        with self.assertRaises(ValueError):
            study.check_split({"first": dict(ck, train_seeds=study.CONFIRM[-1:])}, ck)
        for phase, seeds in evaluation.SCHEDULE.items():
            self.assertEqual(sum(evaluation.partitions(phase).values(), []), seeds)

    def test_only_multi_action_elites(self, *_):
        for act in range(3):
            for room in (1, 2, 3):
                f = frame(act, room)
                self.assertEqual(study.eligible(f), act < 2 and room == 2)
                f.num_actions = 1
                self.assertFalse(study.eligible(f))
                f.in_combat, f.num_actions = False, 2
                self.assertFalse(study.eligible(f))

    def test_routing(self, *_):
        end = frame(2)
        end.done = end.victory = True
        frames = [frame(a, r) for a in range(3) for r in (1, 2, 3)] + [end]
        for student in (None, "elite"):
            with patch.object(study, "greedy", return_value=[0]) as greedy:
                rows, labels = study.play(engine(frames), ["s"], ["g", "a", "b", "c"], student=student)
            arm = student or "g"
            self.assertEqual([c.args[0] for c in greedy.call_args_list], ["g", arm, "a", "g", arm, "b", "g", "g", "c"])
            self.assertEqual(len(rows[0]["elite"]), 2)
            self.assertFalse(labels)

    def test_label_sources_and_off_scope(self, *_):
        frames = [frame(), frame(1), frame(2)]*2
        teacher = Mock()
        teacher.probabilities.side_effect = lambda group: [np.array([.01, .99]) for _ in group]
        with patch.object(study, "greedy", return_value=[0]):
            blob = study.collect_batch(engine(frames), ["s"], ["g"], teacher)
        study.validate(blob, ["s"])
        self.assertEqual(blob["teacher"][0]["run"]["outcome"], "advanced")
        self.assertEqual({e.source for _, e in training.unpack(blob)}, set(training.STRATA))
        blob["corpus"]["tok_feats"][0, 14] = 3
        with self.assertRaises(ValueError):
            list(training.unpack(blob))

    def test_early_divergence_and_unknowns(self, *_):
        r = dict(run=dict(seed="s", outcome="lost", reason=None, decisions=2, act=0, floor=7), tape=[0, 0],
                 elite=[dict(step=1, act=1, digest="public")], entries=[None]*3, last_room=2, fights=[])
        other = deepcopy(r)
        other["tape"][0] = 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.check_pair(r, other, "s", study.arch.NORMAL)
        other["tape"] = [0, 1]
        other["elite"][0]["digest"] = "different"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.check_pair(r, other, "s", study.arch.NORMAL)
        for status in ("engine_failed", "truncated"):
            other["run"]["outcome"] = status
            rows = evaluation.pairs(dict(Base=[r], Elite=[other]), ["s"])
            report = evaluation.summarize(rows)
            self.assertEqual(report["full"]["unknown_pairs"], 1)
            self.assertFalse(evaluation.qualifies(report["full"]))

    def test_confirmation_rule(self, *_):
        effect = dict(complete_pairs=2048, delta_pp=1.5, exact_p_two_sided=.03)
        self.assertTrue(evaluation.qualifies(effect))
        self.assertFalse(evaluation.qualifies(dict(effect, delta_pp=-1.5)))
        self.assertFalse(evaluation.qualifies(dict(effect, exact_p_two_sided=.06)))

    def test_paired_resource_deltas(self, *_):
        fight = dict(act=1, room=3, hp=70, max_hp=80, potions=1, size=16)
        a, b = dict(fights=[fight]), dict(fights=[dict(fight, hp=65, potions=2)])
        row = dict(valid=True, Base="lost", Base_room=3, Base_act=1, Elite="won", Elite_act=3)
        d = diagnostics.diagnose([(row, a, b), (dict(valid=False), a, b)])
        self.assertEqual(d["complete"], 1)
        self.assertEqual(d["common_boss"]["act1_hp"]["delta"], -5)
        self.assertEqual(d["common_boss"]["act1_potions"]["delta"], 1)
        self.assertEqual(d["stages"]["2"]["Elite"]["Elite"], 1)
