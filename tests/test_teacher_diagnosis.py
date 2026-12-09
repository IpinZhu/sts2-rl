import math
import unittest

import torch

from scripts.diagnose_teacher_guidance import candidate_aliases
from sts2_rl.student import Position


class CandidateAliasTests(unittest.TestCase):
    def test_identical_scoring_inputs_force_equal_logits(self):
        position = Position(torch.zeros(1), torch.zeros((1, 1), dtype=torch.long),
                            torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 5]]),
                            torch.zeros((3, 1)))
        report = candidate_aliases(position, torch.tensor([0., 1., 0.]))
        self.assertEqual(report["top1_alias"], 1)
        self.assertEqual(report["teacher_top1_unreachable_by_first_tie"], 1)
        self.assertAlmostEqual(report["alias_kl"], math.log(2), places=6)

    def test_uniform_target_within_alias_has_no_unavoidable_extra_kl(self):
        position = Position(torch.zeros(1), torch.zeros((1, 1), dtype=torch.long),
                            torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]), torch.zeros((2, 1)))
        report = candidate_aliases(position, torch.tensor([0.5, 0.5]))
        self.assertAlmostEqual(report["alias_kl"], 0.)


if __name__ == "__main__":
    unittest.main()
