from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import confirm_local_g2 as confirm


class ConfirmLocalTests(TestCase):
    def test_holdout_is_new_and_excludes_training_and_validation(self):
        ck = dict(train_seeds=["train"], validation_seeds=["validation"])
        original = dict(train_seeds=["local"], validation_seeds=["val"])
        confirm.check_split({"Mixed": ck}, original, confirm.SEEDS)
        self.assertEqual(len(confirm.SEEDS), 2048)
        for bad in ("train", "validation", "local", "val", "LGRE0001FF", "LGPT000000",
                    "LGRT00017F", "LGRC00007F", "ARLTE0000FF", confirm.SEEDS[0]):
            with self.assertRaises(ValueError):
                confirm.check_split({"Mixed": ck}, original, [confirm.SEEDS[0], bad])

    def test_paired_interval(self):
        self.assertIsNone(confirm.interval({"complete_pairs": 1}))
        left, right = confirm.interval(dict(complete_pairs=512, gained=88, lost=65,
                                             delta_pp=100 * 23 / 512))
        self.assertAlmostEqual(left, -0.23, places=2)
        self.assertAlmostEqual(right, 9.22, places=2)

    def test_crosscheck_batches_and_keep_engine_errors_separate(self):
        seeds = confirm.SEEDS[:4]
        plan = {"schema": "fixture"}
        outcomes = {"G2": ["won", "lost", "lost", "lost"],
                    "Control": ["lost", "won", "truncated", "lost"],
                    "Mixed": ["won", "lost", "won", "engine_failed"]}
        with TemporaryDirectory() as temp, patch.multiple(
                confirm, ROOT=Path(temp), COUNT=4, SEEDS=seeds, ENVS=2):
            for arm, results in outcomes.items():
                root = Path(temp) / arm
                folder = root / f"eval-{arm}"
                folder.mkdir(parents=True)
                rows = [dict(seed=s, outcome=o, start_source_seed=None, act=2, floor=48)
                        for s, o in zip(seeds, results, strict=True)]
                confirm.arch.write_json(root / "manifest.json", dict(plan, arm=arm))
                confirm.arch.write_json(root / "summary.json", confirm.receipt(arm, rows))
                for offset in (0, 2):
                    confirm.arch.write_json(folder / f"{offset:06d}.json", {"runs": rows[offset:offset+2]})
            result = confirm.compare(plan)
            self.assertEqual(result["evaluation"]["Mixed"]["unknown"], 1)
            wins = result["comparisons"]["Mixed_minus_Control"]["wins"]
            self.assertEqual((wins["gained"], wins["lost"], wins["unknown_pairs"]), (1, 1, 2))
            self.assertEqual(wins["planned_delta_bounds_pp"], [-50.0, 50.0])
            rows[0]["floor"] = 47
            confirm.arch.write_json(folder / "000000.json", {"runs": rows[:2]})
            with self.assertRaisesRegex(ValueError, "Unverified"):
                confirm.compare(plan)
            confirm.arch.write_json(folder / "000000.json", {"runs": rows[2:]})
            with self.assertRaisesRegex(ValueError, "Invalid"):
                confirm.compare(plan)
