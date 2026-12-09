from copy import deepcopy
import unittest

from scripts.study_entity_dagger_confirm import (
    AR3_DRIVER_SHA, AUDIT_ENGINE_SHA, FROZEN_AR4, ORIGINAL_ENGINE_SHA,
    SOURCE_AR1, verify_ar3_report, verify_seeds,
)


def reported_ar3():
    info = dict(training_engine_sha256=ORIGINAL_ENGINE_SHA, audit_engine_sha256=AUDIT_ENGINE_SHA)
    plan = dict(schema="entity-followup-v1", driver_sha256=AR3_DRIVER_SHA, evaluation="greedy",
                fit_lr=1e-4, sample_quarters={"B0": [2, 2, 0], "B1": [2, 1, 1]},
                config=dict(mode="dagger", prefix="AR3", eval_count=512, collect_count=128,
                            validation_count=32, fit_updates=4096, batch_size=64, audit_count=4,
                            qualification_seeds=8, combat_stride=3, audit_engine_info=info),
                **SOURCE_AR1)
    report = dict(plan=deepcopy(plan), status="complete", audit="passed",
                  audit_protocol="isolated-inplace-audit-v1", audit_engine_info=info,
                  eval_prefix="AR3E", planned_seeds=512, primary_metric="whole_run_wins",
                  primary_comparison="B1_minus_B0",
                  training={a: dict(updates=4096, parameters=387521, checkpoint_sha256=FROZEN_AR4[a])
                            for a in ("B0", "B1")},
                  evaluation={a: dict(complete=512, unknown=0, outcomes={"won": w})
                              for a, w in (("A3", 111), ("B0", 131), ("B1", 182))})
    return plan, report, dict(status="passed", checks=[dict(passed=True) for _ in range(8)])


class DaggerConfirmTests(unittest.TestCase):
    def test_source_is_exact_completed_ar3(self):
        plan, report, audit = reported_ar3()
        verify_ar3_report(plan, report, audit)
        report["training"]["B1"]["checkpoint_sha256"] = FROZEN_AR4["B0"]
        with self.assertRaises(ValueError):
            verify_ar3_report(plan, report, audit)

    def test_reject_incomplete_or_failed_audit(self):
        plan, report, audit = reported_ar3()
        report["evaluation"]["B1"]["unknown"] = 1
        with self.assertRaises(ValueError):
            verify_ar3_report(plan, report, audit)
        plan, report, audit = reported_ar3()
        audit["checks"][0]["passed"] = False
        with self.assertRaises(ValueError):
            verify_ar3_report(plan, report, audit)

    def test_seed_groups_and_ar4_overlap(self):
        ar1 = dict(train_seeds=["AR1T000000", "AR1S000000"], validation_seeds=["AR1VS000000"])
        ar3 = dict(old_train_seeds=ar1["train_seeds"].copy(),
                   new_train_seeds=[f"AR3S{i:06X}" for i in range(128)],
                   validation_seeds=ar1["validation_seeds"] + [f"AR3VS{i:06X}" for i in range(32)])
        train, new_train, val = verify_seeds(ar1, ar3, 2048)
        self.assertEqual((len(train), len(new_train), len(val)), (2, 128, 33))
        ar1["train_seeds"].append("AR4E000001")
        ar3["old_train_seeds"].append("AR4E000001")
        with self.assertRaisesRegex(ValueError, "collision"):
            verify_seeds(ar1, ar3, 2048)

    def test_reject_wrong_trajectory_corpus(self):
        ar1 = dict(train_seeds=["AR1T000000"], validation_seeds=["AR1VS000000"])
        ar3 = dict(old_train_seeds=ar1["train_seeds"], new_train_seeds=[],
                   validation_seeds=ar1["validation_seeds"])
        with self.assertRaisesRegex(ValueError, "corpus"):
            verify_seeds(ar1, ar3, 2048)


if __name__ == "__main__":
    unittest.main()
