from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import study_entity_ar10 as ar10


class AR10Tests(unittest.TestCase):
    def test_pinned_report_and_unknowns(self):
        report=dict(status="complete",schema="entity-ar9-paired-comparison-v1",
            primary_comparison="L1_minus_H1",primary_metric="whole_run_wins",planned_seeds=512,
            eval_prefix="AR9PE",baseline_source="low",baseline_repeated_known_disagreements=0,
            training=deepcopy(ar10.TRAINING),
            evaluation={a:dict(complete=512,unknown=0,outcomes=dict(won=w,lost=512-w),act2=a2,act3=a3)
                        for a,w,a2,a3 in (("D0",243,417,318),("L1",245,415,320),("H1",226,423,310))},
            comparisons={a:dict(wins=dict(complete_pairs=512,unknown_pairs=0,gained=g,lost=l))
                         for a,g,l in (("L1_minus_H1",89,70),("L1_minus_D0",86,84),("H1_minus_D0",66,83))})
        ar10.verify_report(report)
        report["evaluation"]["L1"]["unknown"]=1
        with self.assertRaises(ValueError):
            ar10.verify_report(report)

    def test_seed_isolation(self):
        original=dict(train_seeds=["old"],validation_seeds=["val"])
        a3=dict(new_train_seeds=["a3"])
        ar10.verify_seeds(original,a3)
        a3["new_train_seeds"].append("AR10E000007")
        with self.assertRaisesRegex(ValueError,"collision"):
            ar10.verify_seeds(original,a3)

    def test_history_counts_and_metrics(self):
        rows=[]
        for i in range(12):
            runs=[dict(seed=f"AR9PT{j:06X}",outcome="won" if j%32<10 else "lost",decisions=400)
                  for j in range(i*32,(i+1)*32)]
            rows.append(dict(update=i+1,kind="critic-only" if i<2 else "actor-critic",runs=runs,
                outcomes=dict(Counter(r["outcome"] for r in runs)),decisions=12800,available_decisions=10000,
                optimization_samples=8192,unique_optimization_samples=8192,
                metrics=dict(policy_loss=-.01,value_loss=.2,entropy=.3,anchor_kl=.001*i,approx_kl=.002,clip_fraction=.03)))
        expected=dict(outcomes={"won":120,"lost":264},interactions=12*12800,available_decisions=120000,
                      optimization_samples=98304,unique_optimization_samples=98304)
        with patch.object(ar10,"TRAINING",{"L1":expected}):
            result=ar10.history_summary(rows,"L1")
            self.assertEqual(result["warmup_wins"],20)
            self.assertEqual(result["actor_phase_wins"],100)
            self.assertAlmostEqual(result["final_anchor_kl"],.011)
            rows[0]["unique_optimization_samples"]=8191
            with self.assertRaises(ValueError):
                ar10.history_summary(rows,"L1")


if __name__=="__main__":
    unittest.main()
