from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import study_entity_ar7 as ar7
from scripts.study_entity_ar8 import (AR7_SHA, FROZEN, DAGGER, choose_action, rng_key,
    verify_ar7, verify_history, verify_new_seeds, diagnostic_rollout)
from sts2_rl.entity_student import EntityStudent
from test_entity_ar7 import FakeEngines


def source_report(mode):
    protocol = dict(collectors=ar7.COLLECTORS, collect_count=128, validation_count=32,
                    collect_prefix="AR7S", validation_prefix="AR7VS", fit_updates=4096,
                    batch_size=64, lr=1e-4, sample_quarters=[2, 1, 1]) if mode == "dagger" else ar7.PPO
    prefix, primary = ("AR7E", "D1_minus_D0") if mode == "dagger" else ("AR7PE", "P1_minus_C1")
    plan = dict(schema="entity-ar7-v1", mode=mode, driver_sha256=AR7_SHA, provenance={"test":1},
                vocabulary_sha256="v", frozen=ar7.FROZEN, init=FROZEN["C1"],
                audit="source_qualified_not_new_mutation_test", protocol=protocol, eval_prefix=prefix,
                planned_seeds=512, evaluation="greedy", envs=4, engine_timeout=45,
                primary_comparison=primary, primary_metric="whole_run_wins")
    data = (("C1",223,512,0),("D0",245,512,0),("D1",246,511,1)) if mode=="dagger" else (("C1",218,512,0),("P1",187,512,0))
    contrasts = (("D1_minus_D0",511,1,86,84),("D1_minus_C1",511,1,95,72),("D0_minus_C1",512,0,101,79)) if mode=="dagger" else (("P1_minus_C1",512,0,75,106),)
    training = {arm:dict(updates=4096,parameters=387521,checkpoint_sha256=FROZEN[arm],**spec)
                for arm,spec in DAGGER.items()} if mode=="dagger" else {"P1":dict(checkpoint_sha256=FROZEN["P1"],
                updates=16,actor_updates=14,parameters=387521,interactions=99921,trained_decisions=88587,
                training_outcomes={"lost":227,"won":29})}
    report = dict(status="complete",audit=plan["audit"],plan=deepcopy(plan),primary_comparison=primary,
        eval_prefix=prefix,planned_seeds=512,training=training,
        evaluation={a:dict(outcomes=dict(won=w),complete=c,unknown=u) for a,w,c,u in data},
        comparisons={a:dict(wins=dict(complete_pairs=c,unknown_pairs=u,gained=g,lost=l)) for a,c,u,g,l in contrasts})
    return plan,report


class AR8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pin_both_source_reports(self):
        for mode in ("dagger","ppo"):
            p,r=source_report(mode)
            verify_ar7(ar7,mode,p,r,p["provenance"],"v")
            r["training"]["D1" if mode=="dagger" else "P1"]["checkpoint_sha256"]="wrong"
            with self.assertRaises(ValueError):
                verify_ar7(ar7,mode,p,r,p["provenance"],"v")

    def test_seed_isolation(self):
        ar1=dict(train_seeds=["old"],validation_seeds=["val"])
        ar3=dict(new_train_seeds=["new"])
        verify_new_seeds(ar1,ar3)
        ar1["train_seeds"].append("AR8TE000001")
        with self.assertRaisesRegex(ValueError,"collision"):
            verify_new_seeds(ar1,ar3)

    def test_temperature_mask_and_stable_seed(self):
        logits=torch.tensor([1.,0.9,-torch.inf])
        a=torch.Generator().manual_seed(rng_key("seed"))
        b=torch.Generator().manual_seed(rng_key("seed"))
        self.assertEqual(choose_action(logits,0,a),0)
        first=[choose_action(logits,0.7,a) for _ in range(100)]
        self.assertEqual(first,[choose_action(logits,0.7,b) for _ in range(100)])
        self.assertNotIn(2,first)
        self.assertIn(1,first)
        with self.assertRaises(ValueError):
            choose_action(logits,-0.1,a)

    def test_rollout_records_failed_run_and_sampling(self):
        # Reuse AR7 fake driver; force index 2 to end by wrapping after its second step.
        engine=FakeEngines()
        base=engine.call
        def call(commands):
            replies=base(commands)
            if engine.count[2]>=2 and 2 in replies:
                ob,err=replies[2]; ob.done=True;ob.hp=0
            return replies
        engine.call=call
        with patch("scripts.study_teacher_guidance.check_visible"):
            rows=diagnostic_rollout(engine,["a","b","c","d"],EntityStudent("attention").eval(),0.7,
                                    SimpleNamespace(deadline=None))
        self.assertEqual([r["outcome"] for r in rows],["won","lost","lost","engine_failed"])
        self.assertEqual(rows[0]["sampling"]["combat_choices"],2)
        self.assertEqual(rows[1]["sampling"]["combat_choices"],1)
        self.assertEqual(engine.replaced,[3])

    def test_history_validates_each_completed_seed_and_totals(self):
        history=[]
        for i in range(16):
            count=2 if i<13 else 1
            runs=[dict(seed=f"AR7PT{j:06X}",outcome="won" if j%16<count else "lost",decisions=10)
                  for j in range(i*16,(i+1)*16)]
            history.append(dict(update=i+1,critic_only=i<2,runs=runs,outcomes=dict(Counter(r["outcome"] for r in runs)),
                decisions=160,trained_decisions=144,metrics=dict(policy_loss=0.,value_loss=0.1,entropy=0.2,
                    anchor_kl=i/100,approx_kl=0.01,clip_fraction=0.05)))
        result=dict(training_outcomes={"won":29,"lost":227},interactions=2560,trained_decisions=2304)
        summary=verify_history(history,result)
        self.assertEqual(summary["warmup_wins"],4)
        self.assertEqual(summary["actor_phase_wins"],25)
        history[3]["runs"][0]["seed"]="AR8E000000"
        with self.assertRaises(ValueError):
            verify_history(history,result)


if __name__=="__main__":
    unittest.main()
