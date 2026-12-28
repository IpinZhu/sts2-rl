"""Unit tests for capacity ablation and A10 probe seed disjointness and schemas."""

import unittest

from scripts import collect_unified_whole_game as whole
from scripts import eval_a10_probe as a10
from scripts import eval_capacity_ablation as ablation
from scripts import train_ablation_64x2 as train64
from scripts import train_unified_student as train128
from sts2_rl.local_core import assert_disjoint_seeds


class AblationAndA10Test(unittest.TestCase):
    def test_seed_groups_disjoint(self):
        self.assertEqual(len(a10.SEEDS), 512)
        self.assertEqual(sum(a10.PARTS.values(), []), a10.SEEDS)
        self.assertEqual(len(ablation.SEEDS), 1024)
        self.assertEqual(sum(ablation.PARTS.values(), []), ablation.SEEDS)
        assert_disjoint_seeds(
            whole.TRAIN_SEEDS,
            whole.VALID_SEEDS,
            whole.PILOT_SEEDS,
            whole.CONFIRM_SEEDS,
            whole.STALL_SEEDS,
            whole.AUDIT_SEEDS,
            a10.SEEDS,
            ablation.SEEDS,
        )

    def test_ablation_matches_128x4_recipe_except_capacity(self):
        self.assertEqual(train64.CFG["width"], 64)
        self.assertEqual(train64.CFG["layers"], 2)
        for key in ("architecture", "updates", "batch_size", "lr", "min_lr", "warmup_updates", "weight_decay", "grad_clip", "rng"):
            self.assertEqual(train64.CFG[key], train128.CFG[key], f"Mismatch in {key}")


if __name__ == "__main__":
    unittest.main()
