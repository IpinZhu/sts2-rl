"""Unit tests for unified confirmation schedule disjointness and qualification logic."""

import unittest

from scripts import collect_unified_whole_game as whole
from scripts import confirm_unified_student as confirm
from sts2_rl.local_core import assert_disjoint_seeds


class UnifiedConfirmTest(unittest.TestCase):
    def test_seed_partitions_complete_and_disjoint(self):
        self.assertEqual(len(whole.CONFIRM_SEEDS), 4096)
        self.assertEqual(sum(confirm.CONFIRM_PARTS.values(), []), whole.CONFIRM_SEEDS)
        assert_disjoint_seeds(
            whole.TRAIN_SEEDS,
            whole.VALID_SEEDS,
            whole.PILOT_SEEDS,
            whole.CONFIRM_SEEDS,
            whole.STALL_SEEDS,
            whole.AUDIT_SEEDS,
        )

    def test_qualifies_pilot_thresholds(self):
        self.assertTrue(
            confirm.qualifies_pilot(
                dict(status="complete", full=dict(complete_pairs=2048, delta_pp=2.5, exact_p_two_sided=0.01))
            )
        )
        self.assertFalse(
            confirm.qualifies_pilot(
                dict(status="complete", full=dict(complete_pairs=2048, delta_pp=1.5, exact_p_two_sided=0.0525))
            )
        )
        self.assertFalse(
            confirm.qualifies_pilot(
                dict(status="complete", full=dict(complete_pairs=2048, delta_pp=-1.0, exact_p_two_sided=0.001))
            )
        )


if __name__ == "__main__":
    unittest.main()
