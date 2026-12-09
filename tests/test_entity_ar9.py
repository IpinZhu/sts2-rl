import io
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Categorical

from scripts import study_entity_ar7 as ar7
from scripts import study_entity_ar9 as ar9
from scripts.study_entity_architecture import save_pt
from scripts.study_entity_followup import load_entity, summarize
from scripts.train_alphadefect_ppo import write_json
from sts2_rl.entity_student import EntityStudent
from test_entity_ar7 import example


class FakeEngines:
    def __init__(self,*args): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass


class AR9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_only_temperature_differs(self):
        low, high = ar9.config("low"), ar9.config("high")
        self.assertEqual(low.pop("temperature"),0.2)
        self.assertEqual(high.pop("temperature"),0.7)
        self.assertEqual(low,high)

    def test_fixed_sample_budget_and_repeatability(self):
        samples=list(range(20))
        a,n=ar9.sample_budget(samples,8,0)
        self.assertEqual(n,8)
        self.assertEqual(a,ar9.sample_budget(samples,8,0)[0])
        a,n=ar9.sample_budget(samples,40,0)
        self.assertEqual(len(a),40)
        self.assertEqual(len(set(a)),n)
        self.assertLessEqual(n,20)

    def test_skip_homogeneous_only_after_warmup(self):
        cfg=ar9.config("low")
        self.assertEqual(ar9.update_kind(0,Counter(lost=32),cfg),"critic-only")
        self.assertEqual(ar9.update_kind(2,Counter(lost=32),cfg),"skipped-homogeneous")
        self.assertEqual(ar9.update_kind(2,Counter(won=32),cfg),"skipped-homogeneous")
        self.assertEqual(ar9.update_kind(2,Counter(won=1,lost=31),cfg),"actor-critic")

    def test_seed_isolation(self):
        a1=dict(train_seeds=["old"],validation_seeds=["val"])
        a3=dict(new_train_seeds=["a3"])
        ar9.verify_seeds(a1,a3)
        a1["train_seeds"].append("AR9PE000000")
        with self.assertRaisesRegex(ValueError,"collision"):
            ar9.verify_seeds(a1,a3)

    def test_tiny_training_resume_and_homogeneous_skip(self):
        initial=EntityStudent("attention").eval()
        driver=SimpleNamespace(save_pt=save_pt,load_entity=load_entity)
        cfg=dict(ar9.config("low"),updates=3,runs_per_update=2,critic_warmup_updates=1,
                 minimum_complete_runs=2,samples_per_update=4,minibatch=4)
        plan=dict(arm="L1",protocol=cfg)
        calls=[]

        def collect(engines,seeds,model,args,config):
            calls.append(seeds)
            n=int(seeds[0][-6:],16)//2
            outcomes=["lost","lost"] if n==1 else ["won","lost"]
            samples=[ar7.Sample(example(),i%2,0.,0.,float(outcomes[i//2]=="won")) for i in range(4)]
            model.eval()
            with torch.no_grad():
                logits,values=model(*ar7.batch_positions(samples,torch.device("cpu")))
                dist=Categorical(logits=logits/config["temperature"])
                actions=torch.tensor([s.action for s in samples])
                for s,lp,v in zip(samples,dist.log_prob(actions).tolist(),values.tolist()):
                    s.logp,s.value=lp,v
            return [dict(seed=s,outcome=o,decisions=2) for s,o in zip(seeds,outcomes)],samples

        fake=SimpleNamespace(EntityActorCritic=ar7.EntityActorCritic,collect_episodes=collect,ppo_update=ar7.ppo_update)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            args=SimpleNamespace(out=Path(folder),student_device="cpu",envs=2,deadline=None)
            with patch("scripts.train_alphadefect_ppo.Engines",FakeEngines),redirect_stdout(io.StringIO()):
                model,r=ar9.run_arm(args,driver,fake,initial,"v",plan)
                _,resume=ar9.run_arm(args,driver,fake,initial,"v",plan)
            self.assertEqual(r,resume)
            self.assertEqual(len(calls),3)
            self.assertEqual((r["actor_updates"],r["skipped_updates"],r["optimization_samples"]),(1,1,8))
            self.assertTrue(any(not torch.equal(p,q) for p,q in zip(model.parameters(),initial.parameters())))

    def test_common_comparison_recomputes_saved_pairs(self):
        driver=SimpleNamespace(summarize=summarize)
        seeds=[f"AR9PE{i:06X}" for i in range(4)]
        def rows(outcomes):
            return [dict(seed=s,outcome=o,act=2,floor=50) for s,o in zip(seeds,outcomes)]
        base=rows(["lost","won","lost","lost"])
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory, patch.object(ar9,"EVAL",4):
            d=Path(directory)
            for mode,arm,data in (("low","L1",rows(["won","won","lost","won"])),
                                  ("high","H1",rows(["lost","won","won","lost"]))):
                root=d/mode;root.mkdir()
                plan=ar9.make_plan(mode,{"source":"hash"},"v");write_json(root/"manifest.json",plan)
                p=root/f"{arm}.pt";p.write_bytes(arm.encode())
                fit=dict(checkpoint_sha256=ar9.digest(p),updates=12)
                write_json(root/f"{arm}-fit.json",fit)
                for name,run in (("D0",base),(arm,data)):
                    f=root/("eval-"+name);f.mkdir()
                    write_json(f/"000000.json",dict(runs=run))
                e,c=summarize({"D0":base,arm:data},seeds,(("D0",arm),))
                write_json(root/"summary.json",dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c))
            args=SimpleNamespace(out=d/"compare",low_source=d/"low",high_source=d/"high")
            with redirect_stdout(io.StringIO()):
                ar9.compare(args,driver,{"source":"hash"},"v")
            result=ar9.read(args.out/"summary.json")
            self.assertEqual(result["comparisons"]["L1_minus_H1"]["wins"]["gained"],2)
            self.assertEqual(result["comparisons"]["L1_minus_H1"]["wins"]["lost"],1)
            self.assertEqual(result["baseline_repeated_known_disagreements"],0)


if __name__=="__main__":
    unittest.main()
