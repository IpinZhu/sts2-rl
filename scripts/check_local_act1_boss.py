"""Repeat 64 openings with reversed lanes and smaller student inference batches."""

from pathlib import Path

from scripts import eval_local_act1_boss as evaluation
from scripts.collect_local_act1_boss import EVAL, ROOT, WIDTH, arch, base, prepare, source


def main():
    args, g2, second, final, plan = prepare()
    first, fit = evaluation.training.load(plan)
    first.to(args.student_device)
    args.out = ROOT/"repeat"
    references = {k: ROOT/k/"000000.json" for k in EVAL}
    seeds = [s for group in EVAL.values() for s in group[:WIDTH]][::-1]
    width = WIDTH//2
    with source.running(args.out):
        base.bind(args.out, dict(plan, checkpoint=fit["checkpoint_sha256"], seeds=seeds, repeat_width=width,
                                inputs={k: arch.digest(f) for k, f in references.items()},
                                runner=arch.digest(Path(evaluation.__file__)), check=arch.digest(Path(__file__))))
        rows = []
        with arch.Engines(args, "repeat", width) as engines:
            for i in range(0, len(seeds), width):
                rows.extend(evaluation.play(engines, seeds[i:i+width], g2, first, second, final))
                arch.progress(args, "repeat", len(rows), len(seeds))
        old = [r for path in references.values() for r in arch.read(path)][::-1]
        if [r["run"]["seed"] for r in old] != seeds or [r["run"]["seed"] for r in rows] != seeds:
            raise ValueError("Incorrect stability sample")
        changes = [dict(seed=a["run"]["seed"], keys=[k for k in a if a[k] != b[k]],
                        outcome_changed=a["run"]["outcome"] != b["run"]["outcome"])
                   for a, b in zip(old, rows, strict=True) if a != b]
        report = dict(status="complete", count=len(rows), bosses=sum(bool(r["entries"][0]) for r in rows),
                      changes=changes, unknown=sum(r["run"]["outcome"] not in arch.NORMAL for r in rows))
        arch.write_json(args.out/"runs.json", rows)
        arch.write_json(args.out/"summary.json", report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(rows), planned=len(seeds)))
        print(report)


if __name__ == "__main__":
    main()
