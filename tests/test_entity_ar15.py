from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import importlib.util
import json
import math
import sys
import unittest
from unittest.mock import patch

p=Path(__file__).resolve().parents[1]/"scripts/study_entity_ar15.py"
spec=importlib.util.spec_from_file_location("ar15_test_driver",p)
ar15=importlib.util.module_from_spec(spec);spec.loader.exec_module(ar15)


def fixture():
    r=dict(status="complete",primary_comparison="G2_minus_F2",primary_metric="whole_run_wins",
           eval_prefix="AR14E",planned_seeds=4096,evaluation={},comparisons={})
    for a,w,l,u,a2,a3 in (("J1",2022,2074,0,3250,2504),("F2",2027,2068,1,3331,2520),
                         ("G2",2049,2046,1,3356,2566)):
        o=dict(won=w,lost=l)
        if u:o["truncated"]=u
        r["evaluation"][a]=dict(outcomes=o,complete=4096-u,unknown=u,act2=a2,act3=a3)
    for a,u,pairs in (("G2_minus_F2",2,((612,590),(326,300),(590,543))),
                      ("G2_minus_J1",1,((601,574),(364,257),(585,523))),
                      ("F2_minus_J1",1,((619,614),(365,284),(569,553)))):
        r["comparisons"][a]={m:dict(complete_pairs=4096-u,unknown_pairs=u,gained=g,lost=l)
                            for m,(g,l) in zip(("wins","act2","act3"),pairs)}
    return r


def scalar_mix(ppo,teacher,project):
    assert not project
    pn=math.sqrt(sum(x*x for x in ppo if x is not None))
    tn=math.sqrt(sum(x*x for x in teacher if x is not None))
    dot=sum((p or 0.)*(t or 0.) for p,t in zip(ppo,teacher,strict=True))
    result=[None if p is None and t is None else (p or 0.)+(t or 0.)
            for p,t in zip(ppo,teacher,strict=True)]
    return result,dict(teacher_to_ppo_ratio=tn/pn if pn else None,weighted_teacher_norm=tn,
                       ppo_norm=pn,projected=False,conflict=dot<0,
                       retained_weighted_teacher_norm=tn,cosine=dot/(pn*tn) if pn and tn else None)


def scalar_summary(rows):
    return dict(steps=len(rows),projected_steps=sum(r["projected"] for r in rows))


fake_ar13=SimpleNamespace(mix_gradients=scalar_mix,gradient_summary=scalar_summary)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding="utf-8")


class AR15Tests(unittest.TestCase):
    def test_pin_ar14(self):
        r=fixture();ar15.verify_ar14(r)
        for change in (
            lambda r:r["evaluation"]["G2"]["outcomes"].update(won=2050),
            lambda r:r["evaluation"]["F2"].update(unknown=0),
            lambda r:r["comparisons"]["G2_minus_F2"]["wins"].update(unknown_pairs=1),
        ):
            bad=deepcopy(r);change(bad)
            with self.assertRaises(ValueError):ar15.verify_ar14(bad)

    def test_weight_rule_and_bounds(self):
        self.assertEqual(ar15.norm_scale(.05,False),1.)
        self.assertAlmostEqual(ar15.norm_scale(.05,True),3.)
        self.assertEqual(ar15.norm_scale(.001,True),4.)
        self.assertEqual(ar15.norm_scale(.50,True),.5)
        self.assertEqual(ar15.norm_scale(None,True),1.)
        self.assertEqual(ar15.norm_scale(0.,True),1.)
        for ratio in (float("nan"),float("inf"),-1.):
            with self.assertRaises(ValueError):ar15.norm_scale(ratio,True)

    def test_mix_preserves_actor_component_and_none(self):
        p=[10.,None,None]
        t=[None,.5,None]
        fixed,r=ar15.mix(fake_ar13,p,t,False)
        self.assertEqual(fixed,[10.,.5,None]);self.assertAlmostEqual(r["effective_teacher_weight"],.2)
        balanced,r=ar15.mix(fake_ar13,p,t,True)
        self.assertEqual(balanced[0],10.)
        self.assertAlmostEqual(balanced[1],1.5)
        self.assertIsNone(balanced[2])
        self.assertAlmostEqual(r["teacher_to_ppo_ratio"],.15)
        self.assertAlmostEqual(r["base_teacher_to_ppo_ratio"],.05)
        self.assertAlmostEqual(r["effective_teacher_weight"],.6)
        _,r=ar15.mix(fake_ar13,[10.],[-.5],True)
        self.assertTrue(r["conflict"]);self.assertFalse(r["projected"])
        self.assertAlmostEqual(r["teacher_to_ppo_ratio"],.15)
        _,r=ar15.mix(fake_ar13,[None],[.5],True)
        self.assertIsNone(r["teacher_to_ppo_ratio"]);self.assertEqual(r["teacher_scale"],1.)

    def test_gradient_summary_and_history(self):
        cfg=dict(updates=2,critic_warmup_updates=1,runs_per_update=2,samples_per_update=4,minibatch=4,epochs=1)
        ar11=SimpleNamespace(REPLAY_BATCH=4)
        _,r=ar15.mix(fake_ar13,[10.],[.5],True)
        r.update(global_clip_factor=.05,teacher_ce=.9)
        gs=[r]
        h=[]
        for i in range(2):
            runs=[dict(seed=f"AR15PT{k:06X}",outcome=o,decisions=2) for k,o in zip(range(i*2,i*2+2),("won","lost"))]
            g=[] if i==0 else gs
            h.append(dict(update=i+1,kind="critic-only" if i==0 else "actor-critic",
                          runs=runs,outcomes=dict(won=1,lost=1),decisions=4,optimization_samples=4,
                          metrics=dict(optimizer_steps=1,gradient=ar15.grad_summary(fake_ar13,g),teacher_samples=4*len(g)),
                          gradient_steps=g))
        fit=ar15.history_fit(h,ar11,fake_ar13,cfg,True)
        self.assertEqual(fit["actor_optimizer_steps"],1);self.assertEqual(fit["teacher_samples"],4)
        self.assertAlmostEqual(fit["gradient"]["median_effective_teacher_weight"],.6)
        self.assertEqual(fit["gradient"]["within_10pct_target_steps"],1)
        with self.assertRaisesRegex(ValueError,"weighting rule"):
            ar15.history_fit(h,ar11,fake_ar13,cfg,False)

    def test_seed_and_base_provenance(self):
        d=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
        ar15.seed_isolation(d,["dagger"],384)
        for s in ("AR15PT000000","AR15E000000"):
            with self.assertRaises(ValueError):ar15.seed_isolation(d,[s],384)
        self.assertEqual(ar15.base_provenance(dict(previous="x",ar13="y",ar11_corpus="q",ar12_summary_sha256="z")),
                         {"previous":"x"})

    def test_load_sources_reconstructs_and_verifies_ar14(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            args=SimpleNamespace(ar14_source=root/"ar14/run",source=root/"ar1/run",dagger_source=root/"ar3/run")
            provenance=dict(previous="p",ar11_corpus={"corpus":"hash"},ar13={"fixed":"hash"})
            dataset=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
            write(args.source/"dataset.json",{})
            write(args.dagger_source/"dataset.json",dict(new_train_seeds=["dagger"]))
            frozen={"J1":"j","F2":"f","G2":ar15.INIT_SHA}
            cfg=dict(updates=12,runs_per_update=32)
            r=fixture()
            r["ar13_gradient"]={"F2":{"norm":1},"G2":{"norm":2}}
            r["approx_complete_pair_95ci_pp"]={"comparison":[-1,2]}
            plan=dict(schema="entity-ar14-frozen-gradient-confirm-v1",driver_sha256=ar15.AR14_SHA,
                      source_provenance=provenance,checkpoints=frozen,vocabulary_sha256="v",
                      audit="source_qualified_not_new_mutation_test",evaluation="greedy",
                      eval_prefix="AR14E",planned_seeds=4096,envs=4,engine_timeout=45,
                      primary_comparison="G2_minus_F2",primary_metric="whole_run_wins")
            r["plan"]=plan
            write(args.ar14_source/"manifest.json",plan);write(args.ar14_source/"summary.json",r)
            def load_shared(a,d,o,base,v,need):
                self.assertEqual(base,{"previous":"p"})
                self.assertTrue(need)
                return dataset,"replay",provenance["ar11_corpus"]
            ar11=SimpleNamespace(load_shared=load_shared,CFG=cfg,TEACHER_WEIGHT=.2,ACTOR_STEPS=1280)
            ar12=SimpleNamespace(paired_ci=lambda c:r["approx_complete_pair_95ci_pp"])
            ar9=SimpleNamespace(eval_rows=lambda root,arm,seeds:[arm,len(seeds)])
            d=SimpleNamespace(summarize=lambda ev,seeds,c:(r["evaluation"],r["comparisons"]))
            ar14=SimpleNamespace(FROZEN=frozen,CONTRASTS=(("F2","G2"),),
                                 load_sources=lambda *a:(d,ar11,ar12,{"G2":"model"},provenance,
                                     {"training":{k:{"gradient":v} for k,v in r["ar13_gradient"].items()}}))
            with patch.object(ar15,"frozen_ar14",return_value=ar14),patch.dict(sys.modules,{"_frozen_ar13":fake_ar13,
                                                     "_frozen_ar7":object(),"_frozen_ar9":ar9}):
                result=ar15.load_sources(args,"v",True)
                self.assertEqual(result[6],"model")
                self.assertEqual(result[8],"replay")
                self.assertIn("ar14_summary_sha256",result[-1])
                bad=deepcopy(r);bad["evaluation"]["G2"]["outcomes"]["won"]=2050
                write(args.ar14_source/"summary.json",bad)
                with self.assertRaises(ValueError):ar15.load_sources(args,"v",True)

    def test_real_torch_mixing_if_repo_available(self):
        try:
            import torch
            from scripts import study_entity_ar13 as ar13
        except ImportError:
            self.skipTest("Requires project checkout and PyTorch")
        p=[torch.tensor([10.,0.]),None]
        t=[torch.tensor([0.,.3]),torch.tensor([.4])]
        fixed,r=ar15.mix(ar13,p,t,False)
        torch.testing.assert_close(fixed[0],torch.tensor([10.,.3]))
        mixed,r=ar15.mix(ar13,p,t,True)
        torch.testing.assert_close(mixed[0],torch.tensor([10.,.9]))
        torch.testing.assert_close(mixed[1],torch.tensor([1.2]))
        self.assertAlmostEqual(r["teacher_to_ppo_ratio"],.15,places=6)


    def test_real_fixed_update_parity_if_repo_available(self):
        try:
            import torch
            from scripts import study_entity_ar7 as ar7, study_entity_ar11 as ar11, study_entity_ar13 as ar13
            from scripts.study_entity_architecture import microbatches, labeled_batch
            from sts2_rl.entity_student import EntityStudent
            from test_entity_ar11 import samples_for, replay_pool
        except ImportError:
            self.skipTest("Requires project checkout and PyTorch")
        torch.set_num_threads(2)
        actor=EntityStudent("attention").eval()
        ref=deepcopy(actor).requires_grad_(False)
        a=ar7.EntityActorCritic(deepcopy(actor));b=deepcopy(a)
        opt1=torch.optim.AdamW(a.parameters(),lr=1e-4)
        opt2=torch.optim.AdamW(b.parameters(),lr=1e-4)
        cfg=dict(ar11.CFG,minibatch=4)
        samples=samples_for(a,cfg,["won","lost","won","lost"])
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch)
        rep=replay_pool()
        with patch.object(ar11,"REPLAY_BATCH",4),patch.object(ar11,"ACTOR_STEPS",0):
            torch.manual_seed(8)
            old,_=ar13.joint_update(ar7,ar11,driver,a,ref,opt1,samples,cfg,2,rep,False)
            torch.manual_seed(8)
            new,_=ar15.joint_update(ar7,ar11,ar13,driver,b,ref,opt2,samples,cfg,2,rep,False)
        for k in old:
            if k!="gradient":self.assertAlmostEqual(new[k],old[k],places=6)
        for p,q in zip(a.parameters(),b.parameters(),strict=True):
            torch.testing.assert_close(p,q,atol=2e-7,rtol=2e-6)
        self.assertEqual(new["gradient"]["median_effective_teacher_weight"],.2)


if __name__=="__main__":
    unittest.main()
