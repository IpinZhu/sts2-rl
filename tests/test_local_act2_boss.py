from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import collect_local_act2_boss as collect
from scripts import confirm_local_act2_boss as confirm
from scripts import eval_local_act2_boss as evaluation
from scripts import train_local_act2_boss as training


BOSS = "ENCOUNTER.KAISER_CRAB_BOSS"


def frame(act=1, room=3):
    header = np.zeros(34, dtype=np.int32)
    header[[0, 2, 3, 6, 11, 16]] = [28, 1, 2, act, 1, 1]
    feats = np.zeros((1, 30), dtype=np.float32)
    feats[0, 14] = room
    return SimpleNamespace(header=header, tok_ints=np.zeros((1, 5), dtype=np.int32),
                           tok_feats=feats, tok_priv=np.zeros((1, 2)), floor=33, hp=60,
                           cand_ints=np.zeros((2, 5), dtype=np.int32), cand_feats=np.zeros((2, 20)),
                           num_actions=2, act=act, in_combat=True, done=False, stuck=False, extra=None)


def game(seed, reached=True, outcome="lost", act=1):
    e = dict(encounter=BOSS, index=1, digest="anchor")
    return dict(run=dict(seed=seed, outcome=outcome, act=act, decisions=3, reason=None, floor=33),
                entries=[e, e if reached else None, e if act == 2 else None],
                tape=[0, 0, 0], teacher_steps=[], specialist_steps=[], matched=True)


class Act2BossTests(TestCase):
    def test_confirmation_split(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        confirm.check_split({"student": ck}, ck)
        self.assertEqual(len(set(confirm.SEEDS)), 4096)
        self.assertEqual((confirm.SEEDS[0], confirm.SEEDS[-1]), ("LZBC000000", "LZBC000FFF"))
        self.assertFalse(set(confirm.SEEDS) & set(collect.TRAIN + collect.VALID + collect.TEST))
        with self.assertRaises(ValueError):
            confirm.check_split({"student": dict(ck, validation_seeds=confirm.SEEDS[:1])}, ck)

    def test_confirmation_preserves_unknowns(self):
        a = game("a", reached=False, act=0)
        b = game("b")
        c = game("c")
        saved = game("b", outcome="won", act=2)
        saved["tape"][1] = 1
        saved["specialist_steps"] = [1]
        batch = dict(control=[a, b, c], treatment=[a, saved, game("c", outcome="engine_failed")])
        result = evaluation.summarize(confirm.validate(batch, ["a", "b", "c"]))
        self.assertEqual(result["full"]["delta_pp"], 50)
        self.assertEqual(result["full"]["unknown_pairs"], 1)
        self.assertEqual(result["excluded"][0]["Act2"], "engine_failed")
        with self.assertRaises(ValueError):
            confirm.validate(batch, ["b", "a", "c"])

    def test_confirmation_rejects_new_encounter_and_teacher(self):
        a = game("a")
        batch = dict(control=[a], treatment=[deepcopy(a)])
        a["teacher_steps"] = [1]
        with self.assertRaises(ValueError):
            confirm.validate(batch, ["a"])
        a["teacher_steps"] = []
        a["entries"][1]["encounter"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "Unexpected second boss"):
            confirm.validate(dict(control=[a], treatment=[deepcopy(a)]), ["a"])

    def test_split(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        collect.check_split(ck, ck)
        self.assertEqual(len(set(collect.TRAIN+collect.VALID+collect.TEST)), 4352)
        self.assertFalse(set(collect.early.SEEDS).intersection(collect.TRAIN+collect.VALID+collect.TEST))
        with self.assertRaises(ValueError):
            collect.check_split(dict(ck, train_seeds=collect.TEST[:1]), ck)

    def test_forced_and_other_battles_not_in_scope(self):
        self.assertTrue(collect.eligible(frame()))
        forced, shop = frame(), frame()
        forced.num_actions = 1
        shop.in_combat = False
        for o in (frame(0), frame(2), frame(room=2), forced, shop):
            self.assertFalse(collect.eligible(o))

    @patch.object(collect.data.handoff, "vocab", return_value=["", BOSS])
    def test_labels_must_match_actions_source_and_scope(self, _):
        b, t = game("s"), game("s")
        t["teacher_steps"] = [1]
        t["tape"][1] = 1
        samples = [collect.sample("s", source, frame(), [0.25, 0.75]) for source in ("G2", "teacher")]
        blob = dict(rows=[b], teacher=[t], corpus=collect.arch.pack([], samples))
        collect.validate(blob, ["s"])
        self.assertEqual(len(list(training.unpack(blob))), 2)
        for key in ("corrupt", "hidden", "act", "unknown"):
            bad = deepcopy(blob)
            if key == "corrupt":
                bad["teacher"][0]["tape"][1] = 0
            elif key == "hidden":
                bad["corpus"]["tok_ints"][0, 0] = 17
            elif key == "act":
                bad["corpus"]["headers"][0, 6] = 2
            else:
                bad["teacher"][0]["run"]["outcome"] = "engine_failed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(training.unpack(bad))

    def test_no_difference_before_boss(self):
        a = game("s")
        for key in ("entry", "opening", "late", "outcome"):
            b = deepcopy(a)
            b["specialist_steps"] = [1]
            if key == "entry":
                b["entries"][1]["digest"] = "changed"
            elif key == "opening":
                b["tape"][0] = 1
            elif key == "late":
                b["tape"][2] = 1
            else:
                b["run"]["floor"] = 36
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.pair(a, b)

    def test_full_denominator_and_attrition(self):
        saved = game("a", outcome="won", act=2)
        saved["specialist_steps"] = [1]
        saved["tape"][1] = 1
        early = game("b", reached=False, act=0)
        rows = [evaluation.pair(game("a"), saved), evaluation.pair(early, early),
                evaluation.pair(game("c"), game("c", outcome="truncated"))]
        report = evaluation.summarize(rows)
        self.assertEqual(report["full"]["complete_pairs"], 2)
        self.assertEqual(report["full"]["delta_pp"], 50)
        self.assertEqual(report["act3"]["gained"], 1)
        self.assertEqual(report["handoff"]["total"]["rescued_wins"], 1)
        self.assertEqual(report["excluded"][0]["seed"], "c")

    @patch.object(collect.data.handoff, "vocab", return_value=["", BOSS])
    def test_controller_routing_and_handback(self, _):
        shop, terminal = frame(), frame(2)
        shop.in_combat = False
        terminal.done = terminal.victory = True
        sequence = iter([frame(0), frame(room=2), frame(), shop, frame(2), terminal])
        engines = SimpleNamespace(call=lambda commands: {0: (next(sequence), None)})
        models = []

        def choose(model, positions, counters):
            models.append(model)
            return [0]

        with patch.object(evaluation, "greedy", side_effect=choose), patch.object(collect.arch, "check_visible"):
            result, = evaluation.play(engines, ["s"], "g2", "second", "final")
        self.assertEqual(models, ["g2", "g2", "second", "g2", "final"])
        self.assertEqual(result["specialist_steps"], [2])
