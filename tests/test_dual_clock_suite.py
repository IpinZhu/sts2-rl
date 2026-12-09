import unittest

from scripts.study_dual_clock_ppo import paired


class PairedHoldoutTests(unittest.TestCase):
    def test_unknowns_are_not_losses_and_unattempted_seeds_are_unknown(self):
        def row(a, b):
            return {"arms": {"G0": {"outcome": a}, "G3": {"outcome": b}}}

        rows = [row("lost", "won"), row("won", "lost"), row("lost", "won"),
                row("won", "truncated"), row("engine_failed", "lost")]
        report = paired(rows, "G0", "G3", lambda r: r["outcome"] == "won", 6)
        self.assertEqual(report["complete_pairs"], 3)
        self.assertEqual(report["unknown_pairs"], 3)
        self.assertEqual((report["gained"], report["lost"]), (2, 1))
        self.assertAlmostEqual(report["delta_pp"], 100 / 3)
        self.assertEqual(report["planned_delta_bounds_pp"], [-100 / 3, 200 / 3])
        self.assertEqual(report["exact_p_two_sided"], 1.0)

    def test_empty_holdout(self):
        report = paired([], "G0", "G3", lambda r: r["outcome"] == "won", 10)
        self.assertIsNone(report["delta_pp"])
        self.assertIsNone(report["exact_p_two_sided"])
        self.assertEqual(report["planned_delta_bounds_pp"], [-100, 100])


if __name__ == "__main__":
    unittest.main()
