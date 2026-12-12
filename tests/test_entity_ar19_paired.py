import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import study_entity_ar19_paired as a


class Engine:
    def __init__(self, n):
        self.steps = [0]*n
        self.actions = [[] for _ in range(n)]

    def call(self, batch):
        frames = [(0,0,2), (1,0,2), (1,0,1), (1,1,2), (2,1,2)]
        answers = {}
        for i, cmd in batch.items():
            if cmd["op"] == "step":
                self.actions[i].append(cmd["action"])
                self.steps[i] += 1
            if self.steps[i] < len(frames):
                act, battle, count = frames[self.steps[i]]
                answers[i] = SimpleNamespace(act=act, in_combat=battle, num_actions=count,
                    floor=self.steps[i], header=[0]*13), None
        return answers


def run_batch(arm, offset, block):
    engine = Engine(len(block))
    teacher = SimpleNamespace(probabilities=lambda obs: [[0.1,0.9] for _ in obs])
    captures = {}

    def rollout(engine, seeds):
        obs = engine.call({i:dict(op="reset",seed=s) for i,s in enumerate(seeds)})
        while obs:
            proposed = {i:dict(op="step",action=0) for i in obs}
            obs = engine.call(proposed)
            assert all(c["action"] == 0 for c in proposed.values())
        return True

    a.instrument_rollout(rollout, arm, teacher, lambda x:None,
        lambda o:a.fingerprint(vars(o)), captures)(engine, block)
    expected = [0, int(arm in (a.S,a.J)), 0, int(arm in (a.C,a.J)), 0]
    assert all(actions == expected for actions in engine.actions)
    return [dict(row=dict(seed=s, act=2, outcome="won" if arm==a.J else "lost",
                          floor=48,decisions=5), trace=captures[s]) for s in block]


class TestAR19(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        self.plan = dict(planned_seeds=12)
        self.ref = {f"S{i}":dict(seed=f"S{i}",act=2,floor=48,outcome="lost",decisions=5)
                    for i in range(12)}

    def run_plan(self, batch=run_batch, attempt="A"):
        return a.execute(self.out, self.plan, self.ref, batch, lambda:None, attempt)

    def test_first_batch_and_core_priority(self):
        calls = []
        def watched(arm, offset, seeds):
            calls.append((arm,offset))
            if arm==a.J and offset>0:
                self.assertEqual(a.read(self.out/"core.json")["paired_seeds_processed"], 12)
            return run_batch(arm, offset, seeds)
        r = self.run_plan(watched)
        self.assertEqual(calls[:4], [(a,0) for a in ("G2","teacher_combat","teacher_strategy","teacher_both")])
        self.assertEqual(len(calls), 12)
        self.assertEqual(r["control_archive_exact"],12)
        self.assertEqual(r["interaction_both_minus_combat_minus_strategy_plus_G2"]["wins"]["delta_pp"],100)
        self.assertEqual(r["comparisons"]["teacher_combat_minus_teacher_strategy"]["wins"]["delta_pp"],0)
        self.assertEqual(a.read(self.out/"ready-A.json")["pilot_seeds"],4)

    def test_resume_does_not_trust_old_ready(self):
        def pause(arm,off,block):
            if off==4:
                raise TimeoutError()
            return run_batch(arm,off,block)
        with self.assertRaises(TimeoutError):
            self.run_plan(pause)
        self.assertTrue((self.out/"ready-A.json").exists())
        with self.assertRaises(TimeoutError):
            self.run_plan(pause,"B")
        self.assertFalse((self.out/"ready-B.json").exists())
        calls=[]
        def cached(arm,off,block):
            calls.append(off)
            return run_batch(arm,off,block)
        self.run_plan(cached,"C")
        self.assertEqual(calls,[4,4,4,8,8,8,4,8])
        self.assertTrue((self.out/"ready-C.json").exists())

    def test_archive_mismatch_blocks_ready(self):
        self.ref["S0"]["decisions"] = 99
        with self.assertRaisesRegex(RuntimeError, "control_archive_mismatch"):
            self.run_plan()
        self.assertFalse((self.out/"ready-A.json").exists())

    def test_prefix_change_after_entry(self):
        def corrupt(arm, off, block):
            records=run_batch(arm,off,block)
            if off==4 and arm==a.C:
                records[0]["trace"]["prefix_hash"]="wrong"
            return records
        r=self.run_plan(corrupt)
        for name in ("teacher_combat_minus_teacher_strategy","teacher_combat_minus_G2","teacher_both_minus_teacher_combat"):
            self.assertEqual(r["comparisons"][name]["wins"]["unknown_pairs"],1)
        self.assertEqual(r["comparisons"]["teacher_strategy_minus_G2"]["wins"]["unknown_pairs"],0)
        self.assertEqual(r["interaction_both_minus_combat_minus_strategy_plus_G2"]["act3"]["complete_pairs"],11)

    def test_cache_and_plan(self):
        self.run_plan()
        path=self.out/"batches/G2/000000.json"
        data=a.read(path)
        data["records"][0]["row"]["floor"]=1
        a.save(path,data)
        with self.assertRaisesRegex(ValueError,"Invalid AR19 cache"):
            self.run_plan()
        self.plan["changed"]=True
        with self.assertRaisesRegex(ValueError,"plan changed"):
            self.run_plan()

    def test_unknown_truncation(self):
        def truncated(arm,off,block):
            records=run_batch(arm,off,block)
            if off==8 and arm==a.J:
                records[0]["row"]["outcome"]="truncated"
            return records
        r=self.run_plan(truncated)
        self.assertEqual(r["comparisons"]["teacher_both_minus_G2"]["wins"]["unknown_pairs"],1)
        self.assertEqual(r["comparisons"]["teacher_combat_minus_G2"]["wins"]["unknown_pairs"],0)

    def test_effects(self):
        self.assertEqual(a.exact(0,0),1)
        self.assertAlmostEqual(a.exact(328,274),0.03067853361033)
        self.assertEqual(a.effect([1,-1,0],4)["planned_delta_bounds_pp"],[-25,25])
        self.assertEqual(a.effect([1,-1,0],4,True)["planned_delta_bounds_pp"],[-50,50])


if __name__ == "__main__":
    unittest.main()
