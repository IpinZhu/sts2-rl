from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import sys

import numpy as np

from scripts import analyze_local_act1_confirmation as diagnostics
from scripts import confirm_local_act1_boss as trial


def example():
    entry = dict(encounter="ENCOUNTER.VANTOM_BOSS", index=1, digest="public")
    a = dict(run=dict(seed="s", outcome="lost", decisions=2, act=0, floor=17, reason=None),
             tape=[1, 0], specialist_steps=[], entries=[entry, None, None], last_room=3,
             fights=[dict(room=3, act=1, encounter=4, hp=50, max_hp=80, exit_hp=0, size=2, prior_deck=[1, 2], potions=2)])
    b = deepcopy(a)
    b["tape"] = [1, 1, 0]
    b["specialist_steps"] = [1]
    b["run"].update(decisions=3, act=1, floor=21)
    b["fights"][0]["exit_hp"] = 4
    b["fights"].append(dict(room=2, act=2, hp=20, max_hp=80, exit_hp=0, size=2, prior_deck=[2, 1], potions=0))
    b["last_room"] = 2
    return dict(control=[a], treatment=[b])


class ConfirmationTests(TestCase):
    def test_confirmation_is_disjoint(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        trial.check_split({"first": ck}, ck)
        self.assertEqual(len(set(trial.SEEDS)), 4096)
        self.assertFalse(set(trial.SEEDS).intersection(trial.study.TEST))
        with self.assertRaises(ValueError):
            trial.check_split({"first": dict(ck, validation_seeds=trial.SEEDS[-1:])}, ck)

    def test_unpaired_or_early_change_rejected(self):
        batch = example()
        with self.assertRaisesRegex(ValueError, "baseline"):
            trial.validate(batch, ["other"])
        batch["treatment"][0]["tape"][0] = 0
        with self.assertRaisesRegex(ValueError, "outside"):
            trial.validate(batch, ["s"])

    def test_unknown_pair_is_not_a_death(self):
        for unknown in ("truncated", "engine_failed"):
            batch = example()
            batch["treatment"][0]["run"]["outcome"] = unknown
            stats = trial.pilot.summarize(trial.validate(batch, ["s"]))
            for metric in ("act2", "act3", "full"):
                self.assertEqual(stats[metric]["unknown_pairs"], 1)
                self.assertEqual(stats[metric]["complete_pairs"], 0)

    def test_read_only_observer(self):
        engine = Mock()
        obs = SimpleNamespace(stuck=False, done=False, in_combat=False, floor=16, act=0,
                              tok_ints=np.array([[4, 22, 7], [4, 13, 8]]), hp=55)
        fight = SimpleNamespace(**vars(obs))
        fight.in_combat, fight.floor, fight.max_hp = True, 17, 80
        fight.header, fight.tok_feats = np.zeros(17), np.zeros((1, 15))
        fight.tok_feats[0, 14], fight.tok_feats[0, 12] = 3, 1
        end = SimpleNamespace(stuck=False, done=True, hp=0)
        replies = [{0: (o, None)} for o in (obs, fight, fight, end)]
        engine.call.side_effect = replies
        protocol = SimpleNamespace(TokenKind=SimpleNamespace(CARD=4), Zone=SimpleNamespace(DECK=7))
        observer = trial.Observer(engine, 1)
        with patch.dict(sys.modules, {"sts2env.protocol": protocol}):
            for reply in replies:
                self.assertIs(observer.call({0: {}}), reply)
        row, = observer.attach([{}])
        f, = row["fights"]
        self.assertEqual((f["prior_deck"], f["exit_hp"], row["last_room"]), ([22], 0, 3))

    def test_fatal_room_and_incomplete_decks(self):
        batch = example()
        row, = trial.validate(batch, ["s"])
        a, b = batch["control"][0], batch["treatment"][0]
        b["fights"][-1]["prior_deck"] = []
        result = diagnostics.analyze([(row, a, b)], [1])
        self.assertEqual(result["control"]["rooms"]["1_boss"]["deaths"], 1)
        self.assertEqual(result["treatment"]["rooms"]["1_boss"]["mean_net_hp_loss"], 46)
        self.assertEqual(result["treatment"]["rooms"]["2_elite"]["died"]["complete_decks"], 0)
        b["fights"][0]["hp"] += 1
        with self.assertRaisesRegex(ValueError, "handoff"):
            diagnostics.analyze([(row, a, b)], [1])

    def test_compare_decks_as_multisets(self):
        b = example()["treatment"][0]
        a = deepcopy(b)
        a["fights"][-1]["prior_deck"].reverse()
        row = dict(Base="lost", Act1="lost")
        result = diagnostics.analyze([(row, a, b)], [1])
        self.assertEqual(result["first_act2_combat"]["same_cards"]["complete_pairs"], 1)
        a["fights"][-1]["prior_deck"] = [1, 1]
        result = diagnostics.analyze([(row, a, b)], [1])
        self.assertEqual(result["first_act2_combat"]["changed_cards"]["complete_pairs"], 1)

    def test_standardization_uses_only_shared_boss_and_hp_bands(self):
        f = example()["control"][0]["fights"][0]
        other = dict(f, prior_deck=[2, 2])
        items = [(f, True), (other, False), (dict(other, hp=40), True), (dict(other, encounter=9), True)]
        stats = diagnostics.first_boss_decks(items, [1])
        self.assertEqual(stats["overlap"], 2)
        self.assertEqual(stats["below_half"]["standardized_rate"], 0)
        self.assertEqual(stats["at_least_half"]["standardized_rate"], 1)
