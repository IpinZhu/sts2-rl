"""Isolate teacher tie breaks from student reproducibility on the Elite repeat sample."""

from pathlib import Path

from scripts import local_elite_cards as trial
from scripts import recheck_local_early_boss as probe
from scripts.local_elite_cards import PARTS, ROOT, WIDTH, arch


def main():
    args, models, plan = trial.prepare()
    width = WIDTH//2
    repeat = ROOT/"repeat"
    report = arch.read(ROOT/"summary.json")
    if report["plan"] != plan or arch.read(repeat/"manifest.json") != dict(
            plan, width=width, summary=arch.digest(ROOT/"summary.json")):
        raise ValueError("Changed repeat experiment")
    args.out = ROOT/"fixed"
    probes, count = [], 0
    with trial.source.running(args.out):
        trial.base.bind(args.out, dict(plan, script=arch.digest(Path(__file__)), probe=arch.digest(Path(probe.__file__)),
                                       repeat=arch.digest(repeat/"summary.json")))
        teacher = arch.Teacher(args)
        with arch.Engines(args, "fixed", width) as engines:
            for part, seeds in PARTS.items():
                folder = ROOT/part
                if (arch.digest(folder/"summary.json") != report["archives"][part] or
                        arch.digest(folder/"000000.json") != arch.read(folder/"summary.json")["hashes"]["000000.json"]):
                    raise ValueError("Changed reference trajectories")
                block = seeds[:width][::-1]
                original = arch.read(folder/"000000.json")["Elite"][:width][::-1]
                alternate = arch.read(repeat/(part+".json"))["Elite"]
                if [r["run"]["seed"] for r in alternate] != block:
                    raise ValueError("Different repeat seeds")
                fixed = probe.FixedActions(engines, original, alternate, teacher)
                rows = trial.play(fixed, block, models, "Elite", fixed)
                if any(fixed.expected) or fixed.changes or rows != original:
                    raise ValueError("Divergence after fixing teacher actions")
                probes.extend(dict(seed=block[p["lane"]], **p) for p in fixed.probes)
                count += len(block)
                arch.progress(args, "fixed", count, width*len(PARTS))
        summary = dict(status="complete", matched=count, first_differences=len(probes),
                       same_features=sum(p["same_features"] for p in probes),
                       max_top_gap=max((p["top_gap"] for p in probes), default=None))
        arch.write_json(args.out/"summary.json", dict(summary, probes=probes))
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=count, planned=count))
        print(summary)


if __name__ == "__main__":
    main()
