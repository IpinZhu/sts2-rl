import unittest

import torch

from sts2_rl.online_ppo import Decision, advantages, dual_clock_advantages, normalize_advantages


def decision(combat, value=0.0, reward=0.0):
    return Decision(None, 0, 0.0, value, reward, combat)


class DualClockTests(unittest.TestCase):
    def test_terminal_reward_crosses_combat_without_extra_strategic_decay(self):
        steps = [decision(False)] + [decision(True)] * 100 + [decision(False, reward=1.0)]
        baseline = advantages(steps, 0.0, 0.95)
        dual = dual_clock_advantages(steps, 0.0, 0.95, 0.95)
        self.assertAlmostEqual(baseline[0], 0.95 ** 101)
        self.assertAlmostEqual(dual[0], 0.95)
        self.assertEqual(dual[1:], baseline[1:])

    def test_rewards_aggregate_and_live_endpoint_bootstraps(self):
        steps = [decision(False, 0.2, 0.04), decision(True, 0.3, 0.06),
                 decision(False, 0.4, 0.01), decision(True, 0.5, 0.02)]
        dual = dual_clock_advantages(steps, 0.6, 0.9, 0.8)
        last = 0.03 + 0.6 - 0.4
        self.assertAlmostEqual(dual[2], last)
        self.assertAlmostEqual(dual[0], 0.1 + 0.4 - 0.2 + 0.8 * last)
        self.assertAlmostEqual(dual[3], 0.02 + 0.6 - 0.5)

    def test_combat_only_and_strategic_only(self):
        for combat in (True, False):
            steps = [decision(combat, 0.2), decision(combat, 0.3, 1.0)]
            expected = advantages(steps, 0.0, 0.9 if combat else 0.8)
            self.assertEqual(dual_clock_advantages(steps, 0.0, 0.9, 0.8), expected)
        self.assertEqual(dual_clock_advantages([], 0.2, 0.9, 0.8), [])

    def test_lambda_one_matches_undiscounted_returns(self):
        steps = [decision(False, 0.1), decision(True, 0.9, 0.2),
                 decision(False, 0.5), decision(True, 0.4, 0.1)]
        expected = advantages(steps, 0.4, 1.0)
        for actual, target in zip(dual_clock_advantages(steps, 0.4, 1.0, 1.0), expected):
            self.assertAlmostEqual(actual, target)

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            dual_clock_advantages([decision(None)], 0.0, 0.95, 0.95)

    def test_separate_normalization(self):
        gae = torch.tensor([1., 3., 20., 24.])
        combat = torch.tensor([True, True, False, False])
        torch.testing.assert_close(normalize_advantages(gae, combat, 0), torch.tensor([-1., 1., -1., 1.]))
        torch.testing.assert_close(normalize_advantages(gae, combat, 4), torch.tensor([-.25, .25, -.5, .5]))
        torch.testing.assert_close(normalize_advantages(gae, None, 0), (gae - gae.mean()) / gae.std(unbiased=False))

    def test_normalization_empty_or_single_category(self):
        gae = torch.tensor([1., 2.])
        torch.testing.assert_close(normalize_advantages(gae, torch.ones(2, dtype=torch.bool), 0), torch.tensor([-1., 1.]))
        torch.testing.assert_close(normalize_advantages(gae, torch.tensor([False, True]), 0), torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
