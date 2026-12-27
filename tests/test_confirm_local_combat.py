from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import confirm_local_combat as confirm


def episode(seed, outcome, variant=False, mismatch=False):
    row = dict(seed=seed, outcome=outcome, act=2, floor=48, start_source_seed=None)
    first = dict(index=0, prefix="x", proposed=0) if variant else None
    trace = dict(entry="different" if mismatch else "entry", trajectory="end",
                 first=first, combat=1, changed=int(variant), checkpoints=[] if variant else [["x", 0]])
    return row, trace


class ConfirmCombatTests(TestCase):
    def test_new_cohort_and_complete_batches(self):
        empty = dict(train_seeds=[], validation_seeds=[])
        confirm.check_seeds(empty, empty)
        self.assertEqual(len(set(confirm.SEEDS)), 4096)
        self.assertTrue(all(lo % 32 == hi % 32 == 0 for lo, hi in confirm.PARTS.values()))
        with self.assertRaises(ValueError):
            confirm.check_seeds(dict(empty, validation_seeds=[confirm.SEEDS[-1]]), empty)

    def test_unknown_and_unmatched_are_separate(self):
        seeds = ["one", "two", "three", "four", "five"]
        old = ["won", "lost", "lost", "truncated", "lost"]
        new = ["lost", "won", "won", "won", "won"]
        data = {"G2": [episode(s, o) for s, o in zip(seeds, old)],
                "Combat": [episode(s, o, True, s == "five") for s, o in zip(seeds, new)]}
        with patch.object(confirm, "SEEDS", seeds):
            result = confirm.compare(data)
        self.assertEqual(result["excluded"], {"four": "unknown", "five": "different_entry"})
        self.assertEqual(result["strict"]["wins"]["counts"], {"G2": 1, "Combat": 2})
        self.assertEqual(result["strict"]["wins"]["gained"], 2)
        self.assertEqual(result["strict"]["wins"]["lost"], 1)
        self.assertEqual(result["all_normal"]["Combat_minus_G2"]["wins"]["complete_pairs"], 4)
        self.assertEqual(result["changed_seeds"], 3)

    def test_resume_does_not_replay_saved_batches(self):
        def fake(engines, seeds, g2, specialist, capture):
            pairs = [episode(s, "won", not capture) for s in seeds]
            return dict(runs=[x[0] for x in pairs], traces=[x[1] for x in pairs]), []

        with TemporaryDirectory() as tmp, patch.object(confirm, "ROOT", Path(tmp)), \
                patch.object(confirm, "PARTS", {"part1": (32, 96)}), \
                patch.object(confirm.arch, "Engines"), \
                patch.object(confirm.train.stable, "play", side_effect=fake) as play:
            args = SimpleNamespace()
            confirm.run_part(args, None, None, {}, "part1")
            self.assertEqual(play.call_count, 4)
            confirm.run_part(args, None, None, {}, "part1")
            self.assertEqual(play.call_count, 4)
            batch = args.out / "G2/000032.json"
            data = confirm.arch.read(batch)
            data["runs"][0]["floor"] = 47
            confirm.arch.write_json(batch, data)
            with self.assertRaisesRegex(ValueError, "Changed shard"):
                confirm.run_part(args, None, None, {}, "part1")
