from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from scripts import collect_local_act1_boss as collect
from scripts import eval_local_act1_boss as evaluation
from scripts import train_local_act1_boss as train


BOSS = "ENCOUNTER.VANTOM_BOSS"


def frame(act=0, room=3):
    header = np.zeros(34, dtype=np.int32)
    header[[0, 2, 3, 6, 11, 16]] = [28, 1, 2, act, 1, 1]
    feats = np.zeros((1, 30), dtype=np.float32)
    feats[0, 14] = room
    return SimpleNamespace(header=header, tok_ints=np.zeros((1, 5), dtype=np.int32),
                           tok_feats=feats, tok_priv=np.zeros((1, 2)), floor=17, hp=60,
                           cand_ints=np.zeros((2, 5), dtype=np.int32), cand_feats=np.zeros((2, 20)),
                           num_actions=2, act=act, in_combat=True, done=False, stuck=False, extra=None)


@patch.object(collect.data.handoff, "vocab", return_value=["", BOSS])
class Act1BossTests(TestCase):
    def test_independent_seeds(self, _):
        ck = dict(train_seeds=[], validation_seeds=[])
        collect.check_split({"Act2Boss": ck}, ck)
        self.assertEqual(len(set(collect.TRAIN+collect.VALID+collect.TEST)), 4352)
        self.assertFalse(set(collect.TEST) & set(collect.confirmed.SEEDS))
        with self.assertRaises(ValueError):
            collect.check_split({"Act2Boss": dict(ck, train_seeds=collect.TEST[:1])}, ck)

    def test_collection_ends_at_act_two(self, _):
        seq = iter([frame(), frame(1), frame(), frame(1)])
        engines = SimpleNamespace(call=lambda commands: {0: (next(seq), None)})
        teacher = Mock()
        teacher.probabilities.return_value = [np.array([0.1, 0.9])]
        with patch.object(collect.arch, "check_visible"), patch.object(collect, "greedy", return_value=[0]):
            blob = collect.collect_batch(engines, ["s"], None, teacher)
        collect.validate(blob, ["s"])
        self.assertEqual(blob["rows"][0]["status"], "advanced")
        self.assertEqual(blob["teacher"][0]["tape"], [1])
        self.assertEqual([s.source for _, s in train.unpack(blob)], ["G2", "teacher"])
        blob["corpus"]["headers"][0, 6] = 1
        with self.assertRaises(ValueError):
            list(train.unpack(blob))

    def test_nonmatching_handoff(self, _):
        engines = SimpleNamespace(call=lambda commands: {0: (frame(), None)})
        parent = dict(entry=dict(index=1, digest="other"), tape=[0, 0])
        with patch.object(collect.arch, "check_visible"), self.assertRaisesRegex(ValueError, "handoff"):
            collect.rollout(engines, ["s"], None, Mock(), [parent])

    def test_all_three_boss_models(self, _):
        terminal = frame(2)
        terminal.done = terminal.victory = True
        seq = iter([frame(0, 2), frame(), frame(1, 1), frame(1), frame(2, 2), frame(2), terminal])
        engines = SimpleNamespace(call=lambda commands: {0: (next(seq), None)})
        with patch.object(collect.arch, "check_visible"), patch.object(evaluation, "greedy", return_value=[0]) as pick:
            result, = evaluation.play(engines, ["s"], "G2", "first", "second", "final")
        self.assertEqual([c.args[0] for c in pick.call_args_list], ["G2", "first", "G2", "second", "G2", "final"])
        self.assertEqual(result["specialist_steps"], [1])

    def test_permitted_later_entry_change(self, _):
        entry = dict(encounter=BOSS, index=1, digest="first")
        a = dict(run=dict(seed="s", outcome="lost", act=0, floor=17, reason=None, decisions=2),
                 entries=[entry, None, None], tape=[0, 0], specialist_steps=[])
        b = deepcopy(a)
        b["run"].update(outcome="won", act=2, floor=48, decisions=4)
        b["entries"][1:] = [dict(digest="next", encounter="second"), dict(digest="last", encounter="third")]
        b.update(tape=[0, 1, 0, 0], specialist_steps=[1])
        stats = evaluation.summarize([evaluation.pair(a, b)])
        for name in ("full", "act2", "act3"):
            self.assertEqual(stats[name]["gained"], 1)
        b["entries"][0]["digest"] = "changed"
        with self.assertRaisesRegex(ValueError, "Different opening"):
            evaluation.pair(a, b)
