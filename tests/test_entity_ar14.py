from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import importlib.util
import json
import unittest
from unittest.mock import patch

# Load the new driver directly; archive-only unit tests require no torch or engine.
p = Path(__file__).resolve().parents[1] / "scripts/study_entity_ar14.py"
spec = importlib.util.spec_from_file_location("ar14_test_driver", p)
ar14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar14)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture():
    report = dict(status="complete", schema="entity-ar13-gradient-comparison-v1",
                  primary_comparison="G2_minus_F2", primary_metric="whole_run_wins",
                  eval_prefix="AR13E", planned_seeds=1024, baseline_source="fixed",
                  baseline_repeated_known_disagreements=0, evaluation={}, training={}, comparisons={})
    for a, w, a2, a3 in (("J1", 502, 826, 631), ("F2", 495, 822, 617), ("G2", 513, 853, 638)):
        report["evaluation"][a] = dict(complete=1024, unknown=0, outcomes=dict(won=w, lost=1024-w),
                                       act2=a2, act3=a3)
    for a, w, n, c, p in (("F2", 164, 196925, 647, 0), ("G2", 179, 200700, 623, 623)):
        report["training"][a] = dict(checkpoint_sha256=ar14.FROZEN[a], parameters=387521,
                                     updates=12, actor_updates=10, actor_optimizer_steps=1280,
                                     interactions=n, optimization_samples=98304, teacher_samples=81920,
                                     outcomes=dict(won=w, lost=384-w),
                                     gradient=dict(steps=1280, defined_cosines=1280, conflicts=c,
                                                   projected_steps=p, global_clipped_steps=1280))
    for a, pairs in (("G2_minus_F2", ((159, 141), (92, 61), (152, 131))),
                     ("G2_minus_J1", ((152, 141), (85, 58), (131, 124))),
                     ("F2_minus_J1", ((144, 151), (78, 82), (124, 138)))):
        report["comparisons"][a] = {m:dict(complete_pairs=1024, unknown_pairs=0, gained=g, lost=l)
                                    for m, (g, l) in zip(("wins","act2","act3"), pairs)}
    return report


class AR14Tests(unittest.TestCase):
    def test_report_pins_checkpoint_pairs_and_unknown(self):
        report = fixture()
        ar14.verify_report(report)
        for change in (
            lambda r: r["training"]["G2"].update(checkpoint_sha256="different"),
            lambda r: r["evaluation"]["F2"].update(unknown=1),
            lambda r: r["comparisons"]["G2_minus_F2"]["wins"].update(gained=160),
            lambda r: r["training"]["F2"]["gradient"].update(projected_steps=1),
        ):
            wrong = deepcopy(report)
            change(wrong)
            with self.assertRaises(ValueError):
                ar14.verify_report(wrong)

    def test_seed_isolation(self):
        dataset = dict(old_train_seeds=["previous"],new_train_seeds=["new"],validation_seeds=["val"])
        ar14.verify_seed_isolation(dataset, ["dagger"])
        with self.assertRaisesRegex(ValueError, "collision"):
            ar14.verify_seed_isolation(dataset, ["AR14E00000F"])
        dataset["validation_seeds"].append("AR14E0000FF")
        with self.assertRaisesRegex(ValueError, "collision"):
            ar14.verify_seed_isolation(dataset, [])

    def test_frozen_module_rejects_mismatch(self):
        with TemporaryDirectory() as root:
            p=Path(root)/"driver.py"
            p.write_text("raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError,"AR13 driver differs"):
                ar14.frozen_ar13(p)

    def test_reconstruct_comparison_in_new_directory(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            args=SimpleNamespace(ar13_compare=root/"source",out=root/"new")
            args.out.mkdir()
            report=fixture()
            write(args.ar13_compare/"summary.json", report)
            calls=[]
            def compare(a,*unused):
                self.assertNotEqual(a.out,args.ar13_compare)
                self.assertEqual(a.out.parent,args.out)
                calls.append(a.out)
                write(a.out/"summary.json",report)
            fake=SimpleNamespace(compare=compare)
            self.assertEqual(ar14.verify_archived_comparison(args,fake,None,None,None,None,"v",{}, {}, {}),report)
            self.assertFalse(calls[0].exists())
            wrong=deepcopy(report)
            wrong["training"]["G2"]["gradient"]["detail"]=0.123
            fake.compare=lambda a,*unused:write(a.out/"summary.json",wrong)
            with self.assertRaisesRegex(ValueError,"reconstructed"):
                ar14.verify_archived_comparison(args,fake,None,None,None,None,"v",{}, {}, {})
            self.assertEqual(ar14.read(args.ar13_compare/"summary.json"),report)

    def test_load_sources_and_checkpoint_hashes(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            args=SimpleNamespace(fixed_source=root/"fixed/run",project_source=root/"project/run",
                                 ar13_compare=root/"compare/run",dagger_source=root/"dagger/run",out=root/"new/run")
            blob=b"# mock archived driver\n"
            sha=__import__("hashlib").sha256(blob).hexdigest()
            frozen=dict(ar14.FROZEN)
            for d in (args.fixed_source,args.project_source,args.ar13_compare):
                d.mkdir(parents=True)
                (d.parent/f"driver-{sha}.py").write_bytes(blob)
            for arm, d in (("F2", args.fixed_source),("G2",args.project_source)):
                (d/f"{arm}.pt").write_bytes(arm.encode())
                frozen[arm]=ar14.digest(d/f"{arm}.pt")
                for file in ("manifest.json","summary.json","training-history.json",f"{arm}-fit.json"):
                    write(d/file,{"arm":arm})
            write(args.dagger_source/"dataset.json",{"new_train_seeds":["old-dagger"]})
            ds=dict(old_train_seeds=["old"],new_train_seeds=["new"],validation_seeds=["val"])
            ar12=SimpleNamespace(FROZEN={"J1":frozen["J1"]})
            def load(p,arm,vocab,expected):
                self.assertEqual(ar14.digest(p),expected)
                return arm,dict(init_sha256=frozen["J1"],updates=12,
                                training_plan_sha256=ar14.canonical(ar14.read(p.parent/"manifest.json")))
            d=SimpleNamespace(load_entity=load)
            fake=SimpleNamespace(J1_SHA=frozen["J1"],
                  load_sources=lambda *a:(d,None,None,None,ar12,"J1",ds,None,{},{"previous":"digest"}))
            with patch.object(ar14,"AR13_SHA",sha),patch.object(ar14,"FROZEN",frozen),patch.object(ar14,"frozen_ar13",return_value=fake):
                report=fixture()
                write(args.ar13_compare/"summary.json",report)
                fake.compare=lambda a,*unused:write(a.out/"summary.json",report)
                _,_,_,models,provenance,result=ar14.load_sources(args,"v")
                self.assertEqual(models,{x:x for x in ("J1","F2","G2")})
                self.assertEqual(result,report)
                self.assertEqual(provenance["ar13_driver_sha256"],sha)
                (args.project_source/"G2.pt").write_bytes(b"not the frozen checkpoint")
                with self.assertRaisesRegex(ValueError,"checkpoint differs: G2"):
                    ar14.load_sources(args,"v")


if __name__ == "__main__":
    unittest.main()
