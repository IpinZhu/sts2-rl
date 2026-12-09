import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.study_entity_followup import (
    FROZEN, assert_disjoint, canonical_hash, evaluation_seeds,
    fit_continuation, load_entity, sample_indices, summarize,
)
from sts2_rl.entity_student import EntityStudent, PublicPosition, RAW_SCHEMA
from scripts.study_entity_architecture import save_pt


class FollowupTests(unittest.TestCase):
    def test_paired_accounts_for_failed_engines(self):
        seeds = ["a", "b", "c", "d"]

        def run(seed, outcome):
            return dict(seed=seed, outcome=outcome, act=2, floor=50)

        a = [run(s, o) for s, o in zip(seeds, ["lost", "won", "lost", "engine_failed"])]
        b = [run(s, o) for s, o in zip(seeds, ["won", "won", "lost", "won"])]
        arms, contrasts = summarize({"A2": a, "A3": b}, seeds, (("A2", "A3"),))
        self.assertEqual(arms["A2"]["unknown"], 1)
        self.assertEqual(arms["A2"]["planned_win_rate_bounds_pp"], [25, 50])
        paired = contrasts["A3_minus_A2"]["wins"]
        self.assertEqual(paired["complete_pairs"], 3)
        self.assertEqual(paired["unknown_pairs"], 1)
        self.assertEqual(paired["gained"], 1)
        self.assertEqual(paired["planned_delta_bounds_pp"], [0, 50])
        with self.assertRaises(ValueError):
            summarize({"A2": a, "A3": b[::-1]}, seeds, (("A2", "A3"),))

    def test_holdout_seed_isolation(self):
        a = evaluation_seeds(SimpleNamespace(prefix="AR2", eval_count=2048))
        b = evaluation_seeds(SimpleNamespace(prefix="AR3", eval_count=512))
        self.assertEqual(len(set(a)), 2048)
        assert_disjoint(a, b, ["AR1E000000", "AR3S000000", "AR3VS000000"])
        with self.assertRaises(ValueError):
            assert_disjoint(a, [a[2]])

    def test_same_teacher_and_matched_old_student_samples(self):
        pools = {"teacher": list(range(30)), "student": list(range(30, 60)),
                 "a3": list(range(60, 90))}
        a = sample_indices(pools, "B0", 64, 0)
        b = sample_indices(pools, "B1", 64, 0)
        self.assertEqual(len(a), 64)
        self.assertEqual(len(b), 64)
        np.testing.assert_array_equal(a[:48], b[:48])
        self.assertTrue(np.all(a[32:] < 60))
        self.assertTrue(np.all(b[48:] >= 60))
        np.testing.assert_array_equal(b, sample_indices(pools, "B1", 64, 0))

    def test_load_entity_and_reject_wrong_schema_or_digest(self):
        init = EntityStudent("attention")
        ck = dict(schema=RAW_SCHEMA, arm="A3", vocab_sha256="v", architecture="attention",
                  width=64, layers=2, state=init.state_dict())
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder) / "model.pt"
            save_pt(path, ck)
            restored, _ = load_entity(path, "A3", "v")
            for a, b in zip(restored.parameters(), init.parameters(), strict=True):
                torch.testing.assert_close(a, b)
            with self.assertRaises(ValueError):
                load_entity(path, "A3", "wrong")
            with self.assertRaises(ValueError):
                load_entity(path, "A3", "v", FROZEN["A3"])

    def test_continuation_export_and_resume(self):
        torch.set_num_threads(2)
        header = torch.zeros(34, dtype=torch.int32)
        header[0] = 28
        pos = PublicPosition(
            header, torch.tensor([[1, 0, 0, -1, 0], [2, 13, 1, -1, 0]]),
            torch.randn(2, 30), torch.tensor([[2, 1, -1, 13, 0], [1, -1, -1, 0, 0]]),
            torch.randn(2, 20))
        data = [SimpleNamespace(public=pos, source=s, combat=True, target=torch.tensor([0.3, 0.7]))
                for s in ("teacher", "student", "a3")]
        dataset = dict(old_train_seeds=["AR1T000000", "AR1S000000"], new_train_seeds=["AR3S000000"],
                       validation_seeds=["AR3VS000000"])
        init = EntityStudent("attention").eval()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            args = SimpleNamespace(out=Path(folder), student_device="cpu", batch_size=4,
                                   fit_updates=2, deadline=None)
            model, result = fit_continuation(args, "B1", init, data, data, "v", dataset)
            self.assertEqual(result["updates"], 2)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(model.parameters(), init.parameters())))
            model2, result2 = fit_continuation(args, "B1", init, data, data, "v", dataset)
            self.assertEqual(result, result2)
            for a, b in zip(model.parameters(), model2.parameters()):
                torch.testing.assert_close(a, b)
            ck = torch.load(args.out / "B1.pt", weights_only=True)
            self.assertEqual(ck["data_sha256"], canonical_hash(dataset))
            self.assertIn("AR3S000000", ck["train_seeds"])
            with self.assertRaises(ValueError):
                fit_continuation(args, "B1", init, data, data, "v",
                                 dict(dataset, new_train_seeds=["different"]))


if __name__ == "__main__":
    unittest.main()
