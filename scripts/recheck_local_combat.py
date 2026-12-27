"""Recheck the first 64 final specialist trajectories in reversed, smaller batches."""

from scripts import eval_local_combat as evaluation
from scripts.train_local_combat import ROOT, EVAL, TEST, arch, base, load_policy, prepare, source, stable


def main():
    args, g2, _, plan = prepare()
    policy, fit = load_policy(plan)
    policy.to(args.student_device)
    folder = EVAL / "Combat0"
    expected = evaluation.branch(plan, "Combat0", fit["checkpoint_sha256"])
    if arch.read(folder / "manifest.json") != expected:
        raise ValueError("Evaluation provenance mismatch")
    original = {}
    for offset in (0, 32):
        batch = arch.read(folder / f"{offset:06d}.json")
        evaluation.validate(batch, TEST[offset:offset+32], False)
        for r, t in zip(batch["runs"], batch["traces"], strict=True):
            original[r["seed"]] = r, t
    args.out = ROOT / "recheck"
    seeds = TEST[:64][::-1]
    with source.running(args.out):
        base.bind(args.out, dict(expected, recheck_width=16, seeds=seeds))
        dest = args.out / "summary.json"
        if dest.exists():
            print(arch.read(dest))
            return
        errors, decisions = [], 0
        arch.progress(args, "repeat-final", 0, 64)
        with arch.Engines(args, "repeat", 16) as engines:
            for start in range(0, len(seeds), 16):
                block = seeds[start:start+16]
                batch, _ = stable.play(engines, block, g2, policy)
                evaluation.validate(batch, block, False)
                arch.write_json(args.out / f"{start:06d}.json", batch)
                for r, t in zip(batch["runs"], batch["traces"], strict=True):
                    if r["outcome"] not in arch.NORMAL or original[r["seed"]] != (r, t):
                        errors.append(r["seed"])
                    decisions += r["decisions"]
                arch.progress(args, "repeat-final", start+16, 64)
        report = dict(status="failed" if errors else "complete", errors=errors, matched=64-len(errors),
                      decisions=decisions, checkpoint_sha256=fit["checkpoint_sha256"])
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status=report["status"], completed=64, planned=64))
        print(report)
        if errors:
            raise ValueError("Candidate repeatability check failed")


if __name__ == "__main__":
    main()
