"""Repeat pairs with reversed lanes and independently run the original baseline."""

from argparse import ArgumentParser
from pathlib import Path

from scripts import eval_local_elite as evaluation
from scripts.collect_local_elite import ROOT, WIDTH, arch, base, play, prior, source


def repeat(phase):
    args, models, student, plan = evaluation.prepare(phase)
    root = ROOT/phase
    report = arch.read(root/"summary.json")
    if report["plan"] != plan or report["pairs"] != arch.digest(root/"pairs.csv"):
        raise ValueError("Invalid evaluation reference")
    width = WIDTH//2
    args.out = root/"repeat"
    changes, unknown, seeds = [], [], []
    with source.running(args.out):
        base.bind(args.out, dict(plan, repeat_width=width, report=arch.digest(root/"summary.json"),
                                 check=arch.digest(Path(__file__))))
        parts = evaluation.partitions(phase)
        with arch.Engines(args, "repeat", width) as engines:
            for part, group in parts.items():
                block = group[:width][::-1]
                folder = root/part
                path = folder/"000000.json"
                if (arch.digest(folder/"summary.json") != report["archives"][part]
                        or arch.read(folder/"summary.json")["hashes"][path.name] != arch.digest(path)):
                    raise ValueError("Changed reference archive")
                ref = arch.read(path)
                baseline = prior.pilot.play(engines, block, *models)
                candidate, _ = play(engines, block, models, student=student)
                fresh = dict(Base=baseline, Elite=candidate)
                for k in evaluation.ARMS:
                    for seed, a, b in zip(block, ref[k][:width][::-1], fresh[k], strict=True):
                        if seed != a["run"]["seed"] or seed != b["run"]["seed"]:
                            raise ValueError("Wrong repeat seed")
                        keys = ["tape", "entries", "run"] + (["elite"] if k == "Elite" else [])
                        diff = [key for key in keys if a[key] != b[key]]
                        if diff:
                            changes.append(dict(seed=seed, arm=k, keys=diff,
                                                outcome_changed=a["run"]["outcome"] != b["run"]["outcome"]))
                        if b["run"]["outcome"] not in arch.NORMAL:
                            unknown.append(dict(seed=seed, arm=k))
                arch.write_json(args.out/(part+".json"), fresh)
                seeds.extend(block)
                arch.progress(args, "repeat", len(seeds), width*len(parts))
        result = dict(status="failed" if changes or unknown else "complete", seeds=seeds, games=2*len(seeds),
                      changes=changes, unknown=unknown)
        arch.write_json(args.out/"summary.json", result)
        arch.write_json(args.out/"progress.json", dict(status=result["status"], completed=len(seeds), planned=len(seeds)))
        print(result)
        if changes or unknown:
            raise ValueError("Review stability check")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=evaluation.SCHEDULE, default="pilot")
    repeat(parser.parse_args().phase)
