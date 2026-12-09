from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Categorical

from scripts import study_entity_ar7 as ar7
from scripts import study_entity_ar9 as ar9
from scripts import study_entity_ar10 as ar10
from scripts import study_entity_ar11 as ar11
from scripts.study_entity_architecture import labeled_batch, microbatches, save_pt
from scripts.study_entity_followup import load_entity, summarize
from scripts.train_alphadefect_ppo import write_json
from sts2_rl.entity_student import EntityStudent
from test_entity_ar7 import example
from test_entity_ar9 import FakeEngines


def replay_pool():
    return ar11.ReplayPool([SimpleNamespace(public=example(),target=torch.tensor([.9,.1]),source=s)
                            for s in ("teacher","student","a3") for _ in range(3)])


def samples_for(model,cfg,outcomes):
    samples=[ar7.Sample(example(),i%2,0.,0.,float(o=="won")) for i,o in enumerate(outcomes)]
    model.eval()
    with torch.no_grad():
        logits,values=model(*ar7.batch_positions(samples,torch.device("cpu")))
        dist=Categorical(logits=logits/cfg["temperature"])
        actions=torch.tensor([s.action for s in samples])
        for s,lp,v in zip(samples,dist.log_prob(actions).tolist(),values.tolist()):
            s.logp,s.value=lp,v
    return samples


class AR11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_replay_match_and_quarters(self):
        pool=replay_pool()
        a,b=pool.batch(4),pool.batch(4)
        self.assertEqual([id(x) for x in a],[id(x) for x in b])
        self.assertEqual(Counter(x.source for x in a),{"teacher":32,"student":16,"a3":16})

    def test_pure_joint_matches_original_ppo(self):
        actor=EntityStudent("attention").eval()
        ref=deepcopy(actor).eval().requires_grad_(False)
        a=ar7.EntityActorCritic(deepcopy(actor));b=deepcopy(a)
        cfg=dict(ar11.CFG,minibatch=4)
        samples=samples_for(a,cfg,["won","lost","won","lost"])
        opt1=torch.optim.AdamW(a.parameters(),lr=1e-4);opt2=torch.optim.AdamW(b.parameters(),lr=1e-4)
        torch.manual_seed(8)
        expected=ar7.ppo_update(a,ref,opt1,samples,cfg)
        torch.manual_seed(8)
        actual=ar11.joint_update(ar7,None,b,ref,opt2,samples,cfg,2)
        for k,v in expected.items():self.assertAlmostEqual(actual[k],v,places=7)
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-7)
        self.assertEqual(actual["teacher_samples"],0)

    def test_hybrid_teacher_gradient_and_warmup(self):
        actor=EntityStudent("attention").eval();ref=deepcopy(actor).requires_grad_(False)
        a=ar7.EntityActorCritic(deepcopy(actor));b=deepcopy(a)
        cfg=dict(ar11.CFG,minibatch=4)
        samples=samples_for(a,cfg,["won","lost","won","lost"])
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch)
        rep=replay_pool()
        opt1=torch.optim.AdamW(a.parameters(),lr=1e-4);opt2=torch.optim.AdamW(b.parameters(),lr=1e-4)
        with patch.object(ar11,"REPLAY_BATCH",4):
            warm=ar11.joint_update(ar7,driver,b,ref,opt2,samples,cfg,0,rep,warmup=True)
            self.assertEqual(warm["teacher_samples"],0)
            self.assertTrue(all(torch.equal(p,q) for p,q in zip(b.policy.parameters(),ref.parameters())))
            # Same critic warmup for control; then isolate teacher auxiliary term.
            ar11.joint_update(ar7,driver,a,ref,opt1,samples,cfg,0,None,warmup=True)
            torch.manual_seed(7);pure=ar11.joint_update(ar7,driver,a,ref,opt1,samples,cfg,2)
            torch.manual_seed(7);hybrid=ar11.joint_update(ar7,driver,b,ref,opt2,samples,cfg,2,rep)
        self.assertEqual(pure["teacher_samples"],0)
        self.assertEqual(hybrid["teacher_samples"],4)
        self.assertGreater(hybrid["teacher_ce"],0)
        self.assertTrue(any(not torch.equal(p,q) for p,q in zip(a.policy.parameters(),b.policy.parameters())))

    def test_tiny_replay_and_online_resume(self):
        actor=EntityStudent("attention").eval()
        driver=SimpleNamespace(microbatches=microbatches,labeled_batch=labeled_batch,save_pt=save_pt,load_entity=load_entity)
        cfg=dict(ar11.CFG,updates=3,runs_per_update=2,critic_warmup_updates=1,minibatch=4,
                 samples_per_update=4,minimum_complete_runs=2)
        dataset=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
        calls=[]
        def collect(engine,seeds,model,args,cfg):
            calls.append(seeds)
            n=int(seeds[0][-6:],16)//2
            outcomes=["lost","lost"] if n==1 else ["won","lost"]
            return ([dict(seed=s,outcome=o,decisions=2) for s,o in zip(seeds,outcomes)],
                    samples_for(model,cfg,[outcomes[0],outcomes[0],outcomes[1],outcomes[1]]))
        fake=SimpleNamespace(EntityActorCritic=ar7.EntityActorCritic,collect_episodes=collect,
                             micro_indices=ar7.micro_indices,batch_positions=ar7.batch_positions)
        with (TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,
              patch.object(ar11,"CFG",cfg), patch.object(ar11,"ACTOR_STEPS",2),
              patch.object(ar11,"REPLAY_BATCH",4), patch("scripts.train_alphadefect_ppo.Engines",FakeEngines),
              redirect_stdout(io.StringIO())):
            out=Path(folder)
            r=out/"replay";r.mkdir()
            args=SimpleNamespace(out=r,student_device="cpu",deadline=None,envs=2)
            plan=ar11.arm_plan("replay",{},"v",{})
            _,fit=ar11.run_replay(args,driver,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(fit["teacher_samples"],8)
            _,resumed=ar11.run_replay(args,driver,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(fit,resumed)
            r=out/"hybrid";r.mkdir();args.out=r
            plan=ar11.arm_plan("hybrid",{},"v",{})
            _,fit=ar11.run_online(args,driver,fake,ar9,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(fit["actor_optimizer_steps"],1)
            self.assertEqual(fit["teacher_samples"],4)
            self.assertEqual(fit["skipped_updates"],1)
            _,resumed=ar11.run_online(args,driver,fake,ar9,actor,"v",plan,replay_pool(),dataset)
            self.assertEqual(fit,resumed)
            self.assertEqual(len(calls),3)

    def test_seed_isolation(self):
        a=dict(train_seeds=["old"],validation_seeds=["val"])
        b=dict(new_train_seeds=["old2"])
        ar11.verify_seeds(a,b)
        b["new_train_seeds"].append("AR11E000000")
        with self.assertRaisesRegex(ValueError,"collision"):ar11.verify_seeds(a,b)

    def test_compare_three_arms(self):
        driver=SimpleNamespace(summarize=summarize)
        seeds=[f"AR11E{i:06X}" for i in range(4)]
        def rows(outcomes):return [dict(seed=s,outcome=o,act=2,floor=50) for s,o in zip(seeds,outcomes)]
        baseline=rows(["lost","won","lost","lost"])
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,patch.object(ar11,"EVAL",4):
            d=Path(folder)
            for mode,arm,outcomes in (("ppo","R1",["lost","won","won","lost"]),("replay","T1",["won","won","lost","lost"]),
                                     ("hybrid","J1",["won","won","lost","won"])):
                root=d/mode;root.mkdir();plan=ar11.arm_plan(mode,{},"v",{})
                write_json(root/"manifest.json",plan)
                p=root/f"{arm}.pt";p.write_bytes(arm.encode())
                fit=dict(checkpoint_sha256=ar11.digest(p));write_json(root/f"{arm}-fit.json",fit)
                result=rows(outcomes)
                for name,r in (("L1",baseline),(arm,result)):
                    sub=root/f"eval-{name}";sub.mkdir();write_json(sub/"000000.json",dict(runs=r))
                e,c=summarize({"L1":baseline,arm:result},seeds,(("L1",arm),))
                write_json(root/"summary.json",dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c))
            args=SimpleNamespace(out=d/"compare",ppo_source=d/"ppo",replay_source=d/"replay",hybrid_source=d/"hybrid")
            with redirect_stdout(io.StringIO()):ar11.compare(args,driver,"v",{}, {})
            result=ar11.read(args.out/"summary.json")
            self.assertEqual(result["comparisons"]["J1_minus_R1"]["wins"]["gained"],2)
            self.assertEqual(result["comparisons"]["J1_minus_R1"]["wins"]["lost"],1)


if __name__=="__main__":
    unittest.main()
