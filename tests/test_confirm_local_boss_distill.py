from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import confirm_local_boss_distill as confirm


def fixture():
    g2 = dict(seed="a", outcome="lost")
    student = dict(seed="a", outcome="won")
    early = dict(seed="b", outcome="lost")
    return dict(
        references=[dict(run=g2, anchor="frame", choices=[0], boss=1),
                    dict(run=early, anchor=None, choices=[], boss=None, trajectory="same")],
        interventions=[dict(seed="a", anchor="frame", changed=True,
                            control=dict(run=g2, matched=True, choices=[0]),
                            candidate=dict(run=student, matched=True, choices=[1]))],
        direct=[dict(run=student, anchor="frame", choices=[1]),
                dict(run=early, anchor=None, choices=[], trajectory="same")])


class ConfirmationTests(TestCase):
    def test_seed_schedule(self):
        seeds = confirm.SEEDS
        self.assertEqual(len(set(seeds)), 4096)
        self.assertEqual((seeds[0], seeds[-1]), ("LZCE000000", "LZCE000FFF"))
        self.assertEqual([s for lo, hi in confirm.PARTS.values() for s in seeds[lo:hi]], seeds)
        self.assertFalse(set(seeds) & set(confirm.data.TRAIN + confirm.data.VALID + confirm.data.TEST))
        ck = dict(train_seeds=[], validation_seeds=[])
        confirm.verify_seeds(ck, ck, ck)
        with self.assertRaises(ValueError):
            confirm.verify_seeds(ck, dict(ck, train_seeds=seeds[:1]), ck)

    @patch.object(confirm.pilot.handoff, "vocab", return_value=["", "encounter"])
    def test_direct_games_are_not_extra_pairs(self, _):
        rows = confirm.validate_batch(fixture(), ["a", "b"], True)
        report = confirm.pilot.summarize(rows)
        self.assertEqual(report["full"]["complete_pairs"], 2)
        self.assertEqual(report["full"]["delta_pp"], 50)
        self.assertEqual(report["final_fights"]["complete_pairs"], 1)

    @patch.object(confirm.pilot.handoff, "vocab", return_value=["", "encounter"])
    def test_archive_mismatches(self, _):
        for change in ("order", "control", "flag", "anchor", "direct", "before"):
            batch = deepcopy(fixture())
            if change == "order":
                batch["references"].reverse()
            elif change == "control":
                batch["interventions"][0]["control"]["choices"] = [2]
            elif change == "flag":
                batch["interventions"][0]["changed"] = False
            elif change == "anchor":
                batch["direct"][0]["anchor"] = "different"
            elif change == "direct":
                batch["direct"][0]["choices"] = [2]
            else:
                batch["direct"][1]["trajectory"] = "different"
            with self.subTest(change=change), self.assertRaises(ValueError):
                confirm.validate_batch(batch, ["a", "b"], True)
