from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import study_entity_ar7 as ar7
from scripts import study_entity_ar9 as ar9
from scripts import study_entity_ar11 as ar11
from scripts import study_entity_ar12 as ar12
from scripts import study_entity_ar13 as ar13
from scripts.study_entity_architecture import microbatches, labeled_batch, save_pt
from scripts.study_entity_followup import load_entity, summarize
from scripts.train_alphadefect_ppo import write_json
from sts2_rl.entity_student import EntityStudent
from test_entity_ar11 import samples_for, replay_pool
from test_entity_ar9 import FakeEngines


class AR13Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_conflicting_component_projection(self):
        p=[torch.tensor([2.,0.]),None]
        t=[torch.tensor([-1.,3.]),torch.tensor([4.])]
        fixed,a=ar13.mix_gradients(p,t,False)
        mixed,b=ar13.mix_gradients(p,t,True)
        torch.testing.assert_close(fixed[0],torch.tensor([1.,3.]))
        torch.testing.assert_close(mixed[0],torch.tensor([2.,3.]))
        torch.testing.assert_close(mixed[1],torch.tensor([4.]))
        self.assertTrue(a["conflict"]);self.assertFalse(a["projected"])
        self.assertTrue(b["projected"])
        self.assertAlmostEqual(b["ppo_dot_applied_teacher"],0.)
        self.assertAlmostEqual(b["retained_weighted_teacher_norm"],5.)
        self.assertAlmostEqual(a["teacher_to_ppo_ratio"],26**.5/2)

    def test_projection_no_conflict_or_missing_gradients(self):
        p=[torch.tensor([1.,2.]),None,torch.tensor([3.]),None]
        t=[torch.tensor([2.,1.]),torch.tensor([2.]),None,None]
        a,r=ar13.mix_gradients(p,t,True)
        self.assertFalse(r["projected"])
        torch.testing.assert_close(a[0],torch.tensor([3.,3.]))
        torch.testing.assert_close(a[1],t[1]);torch.testing.assert_close(a[2],p[2]);self.assertIsNone(a[3])
        a,r=ar13.mix_gradients([None],[t[1]],True)
        self.assertIsNone(r["cosine"]);self.assertIsNone(r["teacher_to_ppo_ratio"])
        torch.testing.assert_close(a[0],t[1])
        # Projection must correct all PPO dimensions, including teacher-missing ones.
        a,r=ar13.mix_gradients([torch.tensor([1.]),torch.tensor([1.])],[torch.tensor([-2.]),None],True)
        self.assertTrue(r["projected"])
        torch.testing.assert_close(a[0],torch.tensor([0.]));torch.testing.assert_close(a[1],torch.tensor([2.]))
        with self.assertRaises(RuntimeError):ar13.mix_gradients([torch.tensor([float("nan")])],[torch.ones(1)],True)

    def test_fixed_gradient_update_matches_ar11_and_warmup(self):
        actor=EntityStudent("attention").eval();ref=deepcopy(actor).requires_grad_(False)
        a=ar7.EntityActorCritic(deepcopy(actor));b=deepcopy(a)
        cfg=dict(ar11.CFG,minibatch=4)
        samples=samples_for(a,cfg,["won","lost","won","lost"])
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch)
        rep=replay_pool()
        opt1=torch.optim.AdamW(a.parameters(),lr=1e-4);opt2=torch.optim.AdamW(b.parameters(),lr=1e-4)
        with patch.object(ar11,"REPLAY_BATCH",4),patch.object(ar11,"ACTOR_STEPS",0):
            torch.manual_seed(5);old=ar11.joint_update(ar7,driver,a,ref,opt1,samples,cfg,0,rep,warmup=True)
            torch.manual_seed(5);new,records=ar13.joint_update(ar7,ar11,driver,b,ref,opt2,samples,cfg,0,rep,False,warmup=True)
            self.assertEqual(records,[]);self.assertEqual(new["teacher_samples"],0)
            self.assertEqual(new["optimizer_steps"],old["optimizer_steps"])
            self.assertTrue(all(torch.equal(p,q) for p,q in zip(b.policy.parameters(),ref.parameters())))
            torch.manual_seed(8);old=ar11.joint_update(ar7,driver,a,ref,opt1,samples,cfg,2,rep)
            torch.manual_seed(8);new,records=ar13.joint_update(ar7,ar11,driver,b,ref,opt2,samples,cfg,2,rep,False)
        self.assertEqual(new["teacher_samples"],old["teacher_samples"])
        for k,v in old.items():self.assertAlmostEqual(new[k],v,places=6)
        for p,q in zip(a.parameters(),b.parameters(),strict=True):torch.testing.assert_close(p,q,atol=2e-7,rtol=2e-6)
        self.assertEqual(len(records),1);self.assertGreater(records[0]["weighted_teacher_norm"],0)
        self.assertGreater(records[0]["ppo_norm"],0)
        self.assertFalse(records[0]["projected"])

    def test_ar12_source_report_pinned(self):
        self.assertEqual(ar13.digest(Path(ar12.__file__)),ar13.AR12_SHA)
        report=dict(status="complete",primary_comparison="J1_minus_R1",primary_metric="whole_run_wins",
                    eval_prefix="AR12E",planned_seeds=2048,evaluation={},comparisons={})
        for a,w,l,u,a2,a3 in (("L1",947,1101,0,1592,1180),("R1",942,1105,1,1591,1170),
                             ("T1",935,1113,0,1576,1190),("J1",995,1053,0,1600,1219)):
            o=dict(won=w,lost=l)
            if u:o["truncated"]=u
            report["evaluation"][a]=dict(outcomes=o,complete=2048-u,unknown=u,act2=a2,act3=a3)
        for a,g,l,u in (("J1_minus_R1",355,303,1),("J1_minus_T1",379,319,0),("J1_minus_L1",335,287,0),
                        ("R1_minus_L1",284,288,1),("T1_minus_L1",334,346,0)):
            report["comparisons"][a]=dict(wins=dict(complete_pairs=2048-u,unknown_pairs=u,gained=g,lost=l))
        ar13.verify_ar12(report)
        report["evaluation"]["R1"]["outcomes"]["lost"]+=1
        with self.assertRaisesRegex(ValueError,"result differs"):ar13.verify_ar12(report)

    def test_tiny_project_training_resume(self):
        actor=EntityStudent("attention").eval()
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch,save_pt=save_pt,load_entity=load_entity)
        cfg=dict(ar11.CFG,updates=3,runs_per_update=2,critic_warmup_updates=1,minibatch=4,
                 samples_per_update=4,minimum_complete_runs=2)
        dataset=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
        calls=[]
        def collect(engine,seeds,model,args,cfg):
            calls.append(seeds)
            return ([dict(seed=s,outcome=o,decisions=2) for s,o in zip(seeds,["won","lost"])],
                    samples_for(model,cfg,["won","won","lost","lost"]))
        fake=SimpleNamespace(EntityActorCritic=ar7.EntityActorCritic,collect_episodes=collect,
                             micro_indices=ar7.micro_indices,batch_positions=ar7.batch_positions)
        with (TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,
              patch.object(ar11,"REPLAY_BATCH",4),patch("scripts.train_alphadefect_ppo.Engines",FakeEngines),
              redirect_stdout(io.StringIO())):
            root=Path(folder)
            args=SimpleNamespace(out=root,student_device="cpu",deadline=None,envs=2)
            plan=ar13.make_plan("project",{},"v",cfg,ar11)
            _,fit=ar13.run_online(args,driver,fake,ar9,ar11,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(fit["actor_optimizer_steps"],2)
            self.assertEqual(fit["teacher_samples"],8)
            self.assertEqual(fit["gradient"]["steps"],2)
            self.assertEqual(fit["gradient"]["projected_steps"],fit["gradient"]["conflicts"])
            _,resumed=ar13.run_online(args,driver,fake,ar9,ar11,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(resumed,fit);self.assertEqual(len(calls),3)
            hist=ar13.read(root/"training-history.json")["updates"]
            hist[1]["gradient_steps"].clear()
            with self.assertRaisesRegex(ValueError,"gradient records"):ar13.history_fit(hist,ar11,cfg)

    def test_compare_reconstructs_paired_runs(self):
        actor=EntityStudent("attention").eval()
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch,save_pt=save_pt,
                               load_entity=load_entity,summarize=summarize)
        cfg=dict(ar11.CFG,updates=2,runs_per_update=2,critic_warmup_updates=1,minibatch=4,
                 samples_per_update=4,minimum_complete_runs=2)
        dataset=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
        def collect(engine,seeds,model,args,cfg):
            return ([dict(seed=s,outcome=o,decisions=2) for s,o in zip(seeds,["won","lost"])],
                    samples_for(model,cfg,["won","won","lost","lost"]))
        fake=SimpleNamespace(EntityActorCritic=ar7.EntityActorCritic,collect_episodes=collect,
                             micro_indices=ar7.micro_indices,batch_positions=ar7.batch_positions)
        with (TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,
              patch.object(ar11,"REPLAY_BATCH",4),patch.object(ar13,"EVAL",4),
              patch("scripts.train_alphadefect_ppo.Engines",FakeEngines),redirect_stdout(io.StringIO())):
            root=Path(folder)
            seeds=[f"AR13E{i:06X}" for i in range(4)]
            def rows(outcomes):return [dict(seed=s,outcome=o,act=2,floor=47) for s,o in zip(seeds,outcomes)]
            base=rows(["won","lost","lost","lost"])
            args=SimpleNamespace(fixed_source=root/"fixed",project_source=root/"project",student_device="cpu",deadline=None,envs=2)
            for mode,arm in ar13.ARMS.items():
                args.out=getattr(args,mode+"_source");args.out.mkdir()
                plan=ar13.make_plan(mode,{},"v",cfg,ar11)
                write_json(args.out/"manifest.json",plan)
                _,fit=ar13.run_online(args,driver,fake,ar9,ar11,actor,"v",plan,replay_pool(),dataset)
                other=rows(["won","won","lost","lost"] if mode=="fixed" else ["won","lost","won","won"])
                for name,rs in (("J1",base),(arm,other)):
                    d=args.out/f"eval-{name}";d.mkdir();write_json(d/"000000.json",dict(runs=rs))
                e,c=summarize({"J1":base,arm:other},seeds,(("J1",arm),))
                write_json(args.out/"summary.json",dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c))
            args.out=root/"compare"
            ar13.compare(args,driver,ar9,ar11,ar12,"v",{},cfg,dataset)
            result=ar13.read(args.out/"summary.json")
            self.assertEqual(result["comparisons"]["G2_minus_F2"]["wins"]["gained"],2)
            self.assertEqual(result["comparisons"]["G2_minus_F2"]["wins"]["lost"],1)
            self.assertEqual(result["baseline_repeated_known_disagreements"],0)


if __name__=="__main__":
    unittest.main()
