import unittest

from scripts.study_teacher_guidance import anchor_passed


class TeacherAuditTests(unittest.TestCase):
    def mutation(self, **kwargs):
        return dict(hidden_changed=True, public_differences=[], max_probability_difference=0.0,
                    runtime_max_probability_difference=5.27501106262207e-6) | kwargs

    def test_observed_cuda_jitter_with_exact_public_arrays_and_cpu_shadow(self):
        self.assertTrue(anchor_passed([], [self.mutation()], 6e-6))

    def test_public_or_cpu_difference_never_exempted(self):
        self.assertFalse(anchor_passed([], [self.mutation(public_differences=["cand_feats"])], 0.0))
        self.assertFalse(anchor_passed([], [self.mutation(max_probability_difference=5e-6)], 0.0))
        self.assertFalse(anchor_passed(["tok_ints"], [self.mutation()], 0.0))

    def test_real_hidden_change_must_be_demonstrated(self):
        self.assertFalse(anchor_passed([], [self.mutation(hidden_changed=False)], 0.0))

    def test_unstable_runtime_rejected(self):
        self.assertFalse(anchor_passed([], [self.mutation()], 3e-5))
        self.assertFalse(anchor_passed([], [self.mutation(runtime_max_probability_difference=3e-5)], 0.0))


if __name__ == "__main__":
    unittest.main()
