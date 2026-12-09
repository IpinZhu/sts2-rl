import math
import unittest

import torch
from torch import nn

from sts2_rl.student import Position
from sts2_rl.teacher_replay import TeacherReplay


class TeacherReplayTests(unittest.TestCase):
    def test_replay_cross_entropy_only_over_legal_candidates(self):
        position = Position(torch.zeros(1), torch.zeros((1, 1), dtype=torch.long),
                            torch.zeros((2, 4), dtype=torch.long), torch.zeros((2, 1)))
        replay = TeacherReplay({(0, True): [(position, torch.tensor([1., 0.]))]})

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = nn.Parameter(torch.zeros(2))

            def forward(self, context, entities, candidates, features, legal):
                return self.logits.expand(legal.shape).masked_fill(~legal, -torch.inf)

        learner = Policy()
        loss = replay.loss(learner, torch.device("cpu"), count=4)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        torch.testing.assert_close(learner.logits.grad, torch.tensor([-.5, .5]))

    def test_empty_replay_rejected(self):
        with self.assertRaises(ValueError):
            TeacherReplay({})


if __name__ == "__main__":
    unittest.main()
