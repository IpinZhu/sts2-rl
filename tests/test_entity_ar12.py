from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import study_entity_ar11 as ar11
from scripts import study_entity_ar12 as ar12
from scripts import study_entity_ar9 as ar9
from scripts.study_entity_followup import summarize
from scripts.train_alphadefect_ppo import write_json


def report_fixture():
    return dict(status="complete",schema="entity-ar11-loss-comparison-v1",
                primary_comparison="J1_minus_R1",primary_metric="whole_run_wins",planned_seeds=512,
                eval_prefix="AR11E",baseline_source="ppo",baseline_repeated_known_disagreements={"replay":0,"hybrid":0},
                training=deepcopy(ar12.TRAINING),
                evaluation={a:dict(complete=512,unknown=0,outcomes=dict(won=w,lost=512-w),act2=a2,act3=a3)
                            for a,w,a2,a3 in (("L1",219,400,293),("R1",240,416,310),("T1",237,402,297),("J1",241,411,310))},
                comparisons={a:dict(wins=dict(complete_pairs=512,unknown_pairs=0,gained=g,lost=l))
                             for a,g,l in (("J1_minus_R1",78,77),("J1_minus_T1",91,87),("J1_minus_L1",82,60),
                                           ("R1_minus_L1",82,61),("T1_minus_L1",100,82))})


def online_fixture(arm):
    expected=ar12.TRAINING[arm]
    quotient,remainder=divmod(expected["outcomes"]["won"],12)
    decisions,extra=divmod(expected["interactions"],384)
    history=[]
    for i in range(12):
        wins=quotient+(i<remainder)
        runs=[dict(seed=f"AR11PT{j:06X}",outcome="won" if j%32<wins else "lost",
                   decisions=decisions+(j<extra)) for j in range(i*32,(i+1)*32)]
        n=sum(r["decisions"] for r in runs)
        teacher=arm=="J1" and i>=2
        history.append(dict(update=i+1,kind="critic-only" if i<2 else "actor-critic",
                            outcomes=dict(Counter(r["outcome"] for r in runs)),decisions=n,runs=runs,
                            available_decisions=n-10,optimization_samples=8192,unique_optimization_samples=8192,
                            metrics=dict(policy_loss=-.01,value_loss=.2,entropy=.1,anchor_kl=.001*i,
                                         approx_kl=.002,clip_fraction=.03,teacher_ce=.8-i*.01 if teacher else None,
                                         teacher_samples=8192 if teacher else 0,optimizer_steps=128)))
    return history


class AR12Tests(unittest.TestCase):
    def test_frozen_source_driver(self):
        path=Path(ar11.__file__)
        self.assertEqual(ar12.digest(path),ar12.AR11_SHA)
        mod=ar12.frozen_module(path)
        self.assertEqual(mod.ACTOR_STEPS,1280)

    def test_pinned_ar11_report(self):
        report=report_fixture()
        ar12.verify_report(report)
        report["comparisons"]["J1_minus_R1"]["wins"]["lost"]=76
        with self.assertRaisesRegex(ValueError,"paired outcome"):
            ar12.verify_report(report)
        report=report_fixture()
        report["training"]["T1"]["teacher_samples"]-=1
        with self.assertRaisesRegex(ValueError,"receipts"):
            ar12.verify_report(report)

    def test_online_history_and_pairs(self):
        r1,j1=online_fixture("R1"),online_fixture("J1")
        r,j=ar12.online_history(r1,"R1"),ar12.online_history(j1,"J1")
        self.assertIsNone(r["mean_actor_teacher_ce"])
        self.assertEqual(j["totals"]["teacher_samples"],81920)
        self.assertEqual(j["totals"]["actor_optimizer_steps"],1280)
        self.assertAlmostEqual(j["mean_actor_teacher_ce"],.735)
        pairs=ar12.training_pairs(r1,j1)
        self.assertEqual(sum(p["gained"]-p["lost"] for p in pairs["updates"]),20)
        j1[0]["metrics"]["teacher_ce"]=.8
        with self.assertRaisesRegex(ValueError,"metrics"):
            ar12.online_history(j1,"J1")

    def test_replacement_budget(self):
        rows=online_fixture("R1")
        rows[0]["available_decisions"]=7000
        rows[0]["unique_optimization_samples"]=5000
        ar12.online_history(rows,"R1")
        rows[0]["available_decisions"]=4900
        with self.assertRaisesRegex(ValueError,"update"):
            ar12.online_history(rows,"R1")

    def test_replay_history(self):
        history=[dict(step=i+1,teacher_ce=.75-i/10000) for i in range(1280)]
        result=ar12.replay_history(history)
        self.assertEqual(len(result["blocks"]),10)
        self.assertEqual(sum(b["teacher_samples"] for b in result["blocks"]),81920)
        history[-1]["teacher_ce"]=float("nan")
        with self.assertRaises(ValueError):
            ar12.replay_history(history)

    def test_seed_isolation(self):
        original=dict(train_seeds=["old"],validation_seeds=["val"])
        ar3=dict(new_train_seeds=["other"])
        dataset=dict(old_train_seeds=["old"],new_train_seeds=["AR11S000000"],validation_seeds=["val"])
        ar12.verify_seeds(ar11,original,ar3,dataset)
        dataset["new_train_seeds"].append("AR12E000000")
        with self.assertRaisesRegex(ValueError,"collision"):
            ar12.verify_seeds(ar11,original,ar3,dataset)

    def test_approx_paired_interval(self):
        ci=ar12.paired_ci(report_fixture()["comparisons"])["J1_minus_R1"]
        self.assertLess(ci[0],0)
        self.assertGreater(ci[1],0)
        self.assertAlmostEqual(sum(ci)/2,100/512)
        self.assertIsNone(ar12.paired_ci({"none":{"wins":dict(complete_pairs=0,gained=0,lost=0)}})["none"])

    def test_load_sources_reconstructs_and_checks_artifacts(self):
        """Exercise archive plumbing with synthetic histories and eval batches, not game results."""
        original=dict(train_seeds=["old"],validation_seeds=["val"])
        dataset=dict(old_train_seeds=["old"],new_train_seeds=["AR11S000000"],validation_seeds=["val"])
        seeds=[f"AR11E{i:06X}" for i in range(512)]
        baserows=[dict(seed=s,outcome="won" if i%3==0 else "lost",act=2,floor=47) for i,s in enumerate(seeds)]
        ckpts={}
        def load_entity(path,arm,vocab,expected):
            self.assertEqual(expected,ar12.FROZEN[arm])
            return object(),ckpts[arm]
        driver=SimpleNamespace(load_entity=load_entity,summarize=summarize)
        source=SimpleNamespace(load_sources=lambda a,v:(driver,None,ar9,object(),original,{}),
                               load_shared=lambda *a:(dataset,None,{}),verify_seeds=ar11.verify_seeds,
                               arm_plan=ar11.arm_plan,seed_group=ar11.seed_group)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            paths={k:Path(folder)/k/"run" for k in ("ppo_source","replay_source","hybrid_source","corpus_source","ar11_compare","dagger_source")}
            for root in paths.values():
                root.mkdir(parents=True)
                (root.parent/f"driver-{ar12.AR11_SHA}.py").write_bytes(Path(ar11.__file__).read_bytes())
            args=SimpleNamespace(**paths)
            write_json(args.dagger_source/"dataset.json",dict(new_train_seeds=["other"]))
            evaluated={"L1":baserows}
            for mode,arm in ar12.ARMS.items():
                root=paths[mode+"_source"]
                plan=ar11.arm_plan(mode,{},"v",{})
                write_json(root/"manifest.json",plan)
                fit=ar12.TRAINING[arm]
                write_json(root/f"{arm}-fit.json",fit)
                train=set() if mode=="replay" else ar11.seed_group("AR11PT",384)
                if mode!="ppo":train.update(dataset["old_train_seeds"]+dataset["new_train_seeds"])
                state={"x":torch.ones(1)}
                ckpts[arm]=dict(updates=fit["updates"],init_sha256=ar12.FROZEN["L1"],
                                training_plan_sha256=ar12.canonical(plan),train_seeds=sorted(train),
                                validation_seeds=[] if mode=="ppo" else dataset["validation_seeds"],state=state)
                h=[dict(step=i+1,teacher_ce=.8) for i in range(1280)] if mode=="replay" else online_fixture(arm)
                write_json(root/"training-history.json",dict(updates=h))
                prefix="" if mode=="replay" else "policy."
                torch.save(dict(plan=plan,updates=fit["updates"],history=h,model={prefix+"x":state["x"]}),root/"latest.pt")
                rows=[dict(r,outcome="won" if (i+1)%3==0 else "lost") for i,r in enumerate(baserows)]
                evaluated[arm]=rows
                for name,rs in (("L1",baserows),(arm,rows)):
                    sub=root/f"eval-{name}";sub.mkdir()
                    for i in range(0,len(rs),4):
                        write_json(sub/f"{i:06d}.json",dict(runs=rs[i:i+4]))
                e,c=summarize({"L1":baserows,arm:rows},seeds,(("L1",arm),))
                write_json(root/"summary.json",dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c))
            e,c=summarize(evaluated,seeds,ar12.CONTRASTS)
            report=dict(evaluation=e,comparisons=c,baseline_repeated_known_disagreements={"replay":0,"hybrid":0})
            write_json(args.ar11_compare/"summary.json",report)
            with patch.object(ar12,"frozen_module",return_value=source),patch.object(ar12,"verify_report"):
                _,models,provenance,h=ar12.load_sources(args,"v")
                self.assertEqual(set(models),set(ar12.FROZEN))
                self.assertIn("ar11_comparison_sha256",provenance)
                self.assertEqual(h["J1"]["totals"]["teacher_samples"],81920)
                ckpts["J1"]["state"]["x"]*=0
                with self.assertRaisesRegex(ValueError,"actor export"):
                    ar12.load_sources(args,"v")


if __name__=="__main__":
    unittest.main()
