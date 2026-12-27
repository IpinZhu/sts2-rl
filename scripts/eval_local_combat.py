"""Stable paired evaluation of the final second-act combat specialist and frozen G2."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts import train_local_combat as study
from scripts.train_local_combat import EVAL, ROOT, TEST, TRAIN, arch, base, canonical_hash, source, stable
from scripts.study_entity_followup import summarize
from scripts import study_entity_ar19_paired as paired


ENVS = 32
SLICES = dict(G2=(0, 2048), Combat0=(0, 704), Combat1=(704, 1408), Combat2=(1408, 2048))


def branch(plan, name, digest):
    start, stop = SLICES[name]
    return dict(plan=plan, driver=arch.digest(Path(__file__)), policy=digest,
                start=start, stop=stop, name=name, paired=arch.digest(Path(paired.__file__)))


def validate(batch, seeds, control):
    if [r["seed"] for r in batch["runs"]] != seeds:
        raise ValueError("Evaluation seed mismatch")
    for r, t in zip(batch["runs"], batch["traces"], strict=True):
        if (r["start_source_seed"] is not None or r["outcome"] not in (*arch.NORMAL, "truncated", "engine_failed")
                or len(t["checkpoints"]) != (t["combat"] if control else 0)
                or (control and t["changed"]) or not 0 <= t["changed"] <= t["combat"]
                or bool(t["changed"]) != bool(t["first"])):
            raise ValueError("Invalid combat action trace")


def audit_pair(reference, candidate):
    r, g = reference
    s, c = candidate
    if r["seed"] != s["seed"]:
        raise ValueError("Unpaired seeds")
    if r["outcome"] not in arch.NORMAL or s["outcome"] not in arch.NORMAL:
        return "unknown"
    if g["entry"] != c["entry"]:
        return "different_entry"
    f = c["first"]
    if f is not None:
        i = f["index"]
        if not 0 <= i < len(g["checkpoints"]) or g["checkpoints"][i] != [f["prefix"], f["proposed"]]:
            return "different_prefix"
    elif r != s or g["trajectory"] != c["trajectory"]:
        return "different_without_change"
    return None


def read_slice(name, expected):
    folder = EVAL / name
    if arch.read(folder / "manifest.json") != expected:
        raise ValueError("Wrong evaluation plan")
    records, hashes = [], {}
    for i in range(*SLICES[name], ENVS):
        path = folder / f"{i:06d}.json"
        batch = arch.read(path)
        validate(batch, TEST[i:i+ENVS], name == "G2")
        hashes[path.name] = arch.digest(path)
        records.extend(zip(batch["runs"], batch["traces"], strict=True))
    return records, hashes


def evaluate(args, g2, specialist, plan, name, digest):
    args.out = EVAL / name
    lo, hi = SLICES[name]
    expected = branch(plan, name, digest)
    with source.running(args.out):
        base.bind(args.out, expected)
        missing = [i for i in range(lo, hi, ENVS) if not (args.out / f"{i:06d}.json").exists()]
        if missing:
            arch.progress(args, "eval", missing[0]-lo, hi-lo)
            with arch.Engines(args, "eval", ENVS) as engines:
                for i in missing:
                    seeds = TEST[i:i+ENVS]
                    batch, _ = stable.play(engines, seeds, g2, specialist, capture=name == "G2")
                    validate(batch, seeds, name == "G2")
                    arch.write_json(args.out / f"{i:06d}.json", batch)
                    arch.progress(args, "eval", i+ENVS-lo, hi-lo)
                    print(name, i+ENVS-lo, "/", hi-lo, flush=True)
        records, hashes = read_slice(name, expected)
        dest = args.out / "summary.json"
        report = dict(status="complete", hashes=hashes,
                      outcomes=dict(Counter(r["outcome"] for r, _ in records)))
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Archived records changed")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=hi-lo, planned=hi-lo))


def compare(plan, fit):
    records = {"G2": [], "Combat": []}
    for name in SLICES:
        arm = "G2" if name == "G2" else "Combat"
        digest = base.G2_SHA if arm == "G2" else fit["checkpoint_sha256"]
        runs, hashes = read_slice(name, branch(plan, name, digest))
        if arch.read(EVAL / name / "summary.json")["hashes"] != hashes:
            raise ValueError("Archived batch hashes changed")
        records[arm].extend(runs)
    if arch.digest(TRAIN / "Combat.pt") != fit["checkpoint_sha256"]:
        raise ValueError("Candidate changed")
    rows = {k: [r for r, _ in v] for k, v in records.items()}
    stats, contrasts = summarize(rows, TEST, [("G2", "Combat")])
    problems, qualified = {}, []
    for a, b in zip(records["G2"], records["Combat"], strict=True):
        reason = audit_pair(a, b)
        if reason:
            problems[a[0]["seed"]] = reason
        else:
            qualified.append((a, b))
    strict = {}
    for key, fn in (("wins", lambda row: row["outcome"] == "won"), ("act3", lambda row: row["act"] >= 2)):
        strict[key] = paired.effect([int(fn(b[0]))-int(fn(a[0])) for a, b in qualified], len(TEST))
    return dict(status="complete", plan=plan, training=fit, evaluation=stats, all_normal=contrasts,
                primary="strict.wins", strict=strict, excluded=problems,
                changed_seeds=sum(b[1]["changed"] > 0 for _, b in qualified),
                changed_actions=sum(b[1]["changed"] for _, b in qualified),
                combat_actions=sum(b[1]["combat"] for _, b in qualified),
                batch_driver=arch.digest(Path(__file__)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=SLICES)
    opts = parser.parse_args()
    args, g2, _, plan = study.prepare()
    if arch.read(TRAIN / "manifest.json") != plan:
        raise ValueError("Training runtime differs")
    for name in ([opts.part] if opts.part else SLICES):
        policy, digest = None, base.G2_SHA
        if name != "G2":
            policy, fit = study.load_policy(plan)
            policy.to(args.student_device)
            digest = fit["checkpoint_sha256"]
        evaluate(args, g2, policy, plan, name, digest)
    if all((EVAL / name / "summary.json").exists() for name in SLICES):
        with arch.run_lock(ROOT):
            result = compare(plan, arch.read(TRAIN / "fit.json"))
            arch.write_json(ROOT / "summary.json", result)
            print(result["strict"], Counter(result["excluded"].values()))


if __name__ == "__main__":
    main()
