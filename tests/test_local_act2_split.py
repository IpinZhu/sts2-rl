from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from scripts import analyze_local_act2_split as analyze
from scripts import eval_local_act2_split as split
from test_entity_ar7 import obs


def frame(act, combat=False, choices=2):
    item = obs(choices)
    item.gold = 100
    item.act, item.in_combat = act, combat
    item.header[6], item.header[11] = act, int(combat)
    item.decision = SimpleNamespace(name="CARD_SELECT")
    return item


def make_records():
    frames = [frame(0), frame(1, True), frame(1), frame(2)]
    result = {}
    for arm in split.ARMS:
        trace = split.Trace()
        for i, observation in enumerate(frames):
            trace.record(observation, i, arm, 0, int(bool(split.window(observation, arm))))
        row = dict(seed="a", act=2, outcome="won" if arm == "Combat" else "lost",
                   start_source_seed=None, decisions=4)
        record = dict(trace=trace.finish(), row=row)
        analyze.check_trace(record, arm)
        result[arm] = {"a": record}
    return result


class SplitTests(TestCase):
    def test_routing_uses_combat_flag_even_for_card_selection(self):
        for arm in split.ARMS:
            self.assertIsNone(split.window(frame(0, True), arm))
            self.assertIsNone(split.window(frame(2), arm))
            self.assertIsNone(split.window(frame(1, True, 1), arm))
            for combat, label in [(True, "Combat"), (False, "Noncombat")]:
                expected = label if arm in ("Both", label) else None
                self.assertEqual(split.window(frame(1, combat), arm), expected)
        with self.assertRaisesRegex(ValueError, "outside"):
            split.Trace().record(frame(1, False), 1, "Combat", 0, 1)

    def test_prefix_and_first_action_qualification(self):
        data = make_records()
        control = data["G2"]["a"]
        other = data["Noncombat"]["a"]
        self.assertIsNone(analyze.issue(control, other))
        self.assertEqual(other["trace"]["first"]["step"], 2)
        other["trace"]["prefix"] = "wrong"
        self.assertEqual(analyze.issue(control, other), "prefix")
        other["trace"]["entry"] = {}
        self.assertEqual(analyze.issue(control, other), "entry")
        unchanged = deepcopy(control)
        unchanged["row"]["outcome"] = "won"
        self.assertEqual(analyze.issue(control, unchanged), "terminal_without_intervention")

    def test_interaction_and_incomplete_outcomes(self):
        data = make_records()
        result = analyze.summarize(data)
        self.assertEqual(result["comparisons"]["Combat_minus_Noncombat"]["wins"]["gained"], 1)
        self.assertEqual(result["interaction"]["wins"]["delta_pp"], -100)
        self.assertEqual(result["first_change"]["Combat"]["Combat/CARD_SELECT"]["wins"]["net"], 1)
        altered = deepcopy(data)
        altered["Combat"]["a"]["trace"]["prefix"] = "not_aligned"
        checked = analyze.summarize(altered)
        self.assertEqual(checked["all_normal"]["Combat_minus_G2"]["wins"]["complete_pairs"], 1)
        self.assertEqual(checked["comparisons"]["Combat_minus_G2"]["wins"]["complete_pairs"], 0)
        self.assertEqual(checked["same_four"]["Noncombat_minus_G2"]["wins"]["complete_pairs"], 0)
        for outcome in ("engine_failed", "truncated"):
            data["Combat"]["a"]["row"]["outcome"] = outcome
            result = analyze.summarize(data)
            self.assertEqual(result["evaluation"]["Combat"]["unknown"], 1)
            self.assertIsNone(result["interaction"]["wins"]["delta_pp"])
            self.assertEqual(result["comparisons"]["Noncombat_minus_G2"]["wins"]["complete_pairs"], 1)

    def test_fresh_seeds_are_independent(self):
        self.assertEqual(len(set(split.NEW)), 1024)
        self.assertEqual(split.GROUPS["new0"] + split.GROUPS["new1"], split.NEW)
        self.assertFalse(set(split.NEW) & set(split.pilot.HOLDOUT + split.pilot.TRAIN + split.confirm.SEEDS))
