"""Independent 4,096-pair confirmation of the frozen G2 Act 2 combat specialist."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts import eval_local_combat as pilot
from scripts import train_local_combat as train
from scripts.stable_g2 import arch, base, source
from scripts.study_entity_followup import assert_disjoint, summarize


ROOT = base.local.RUNS / "local-g2-v115-combat-confirm-v1"
ORIGINAL = train.ROOT / "summary.json"
ORIGINAL_SHA = "a91455a4e2ec4d867416f697d53db1cac063fd993acb2e757cf7bc10ead2e523"
COMBAT_SHA = "d7daaeedbc0b5788a7001f9720584c997937716a148f0600a0a3fec8bc0865be"
ARMS = ("G2", "Combat")
SEEDS = [f"LGVE{i:06X}" for i in range(4096)]
PARTS = {"part0": (0, 1376), "part1": (1376, 2752), "part2": (2752, 4096)}
WIDTH = 32


def check_seeds(ck, dataset):
    train.confirm.check_split({"G2": ck}, dataset, SEEDS)
    assert_disjoint(SEEDS, train.SEEDS, train.TEST, train.confirm.SEEDS, train.split.NEW,
                    train.split.pilot.TRAIN, train.split.pilot.HOLDOUT)
    if [i for lo, hi in PARTS.values() for i in range(lo, hi)] != list(range(len(SEEDS))):
        raise ValueError("Incorrect shard schedule")


def prepare():
    args, g2, ck, plan = train.prepare()
    if arch.digest(ORIGINAL) != ORIGINAL_SHA:
        raise ValueError("Original evaluation changed")
    prior = arch.read(ORIGINAL)
    specialist, fit = train.load_policy(plan)
    if (prior["status"] != "complete" or prior["plan"] != plan or prior["training"] != fit
            or fit["checkpoint_sha256"] != COMBAT_SHA or arch.digest(Path(pilot.__file__)) != prior["batch_driver"]
            or plan["envs"] != WIDTH or arch.read(train.TRAIN / "manifest.json") != plan):
        raise ValueError("Unexpected original training or evaluation protocol")
    check_seeds(ck, arch.read(base.SOURCE / "dataset.json"))
    args.envs, args.prefix, args.eval_count = WIDTH, "LGV", len(SEEDS)
    experiment = dict(schema="combat-confirm-v1", source=ORIGINAL_SHA, G2=base.G2_SHA, Combat=COMBAT_SHA,
                      prefix="LGVE", count=len(SEEDS), envs=WIDTH, primary="strict.wins",
                      tolerance=plan["tolerance"], protocol=prior["batch_driver"],
                      driver=arch.digest(Path(__file__)), statistics=arch.digest(Path(pilot.paired.__file__)))
    return args, g2, specialist.to(args.student_device), experiment


def read_arm(folder, name, arm):
    lo, hi = PARTS[name]
    records, hashes = [], {}
    for i in range(lo, hi, WIDTH):
        key = f"{arm}/{i:06d}.json"
        batch = arch.read(folder / key)
        pilot.validate(batch, SEEDS[i:i+WIDTH], arm == "G2")
        hashes[key] = arch.digest(folder / key)
        records.extend(zip(batch["runs"], batch["traces"], strict=True))
    return records, hashes


def run_part(args, g2, specialist, plan, name):
    args.out = ROOT / name
    lo, hi = PARTS[name]
    size = hi-lo
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=name, lo=lo, hi=hi))
        hashes = {}
        order = ARMS[::-1] if name == "part1" else ARMS
        for index, arm in enumerate(order):
            directory = args.out / arm
            directory.mkdir(exist_ok=True)
            pending = [i for i in range(lo, hi, WIDTH) if not (directory / f"{i:06d}.json").exists()]
            done = (index+1)*size-len(pending)*WIDTH
            if pending:
                arch.progress(args, arm, done, size*2)
                with arch.Engines(args, arm, WIDTH) as engines:
                    for i in pending:
                        block = SEEDS[i:i+WIDTH]
                        batch, _ = train.stable.play(engines, block, g2, specialist if arm == "Combat" else None,
                                                     capture=arm == "G2")
                        pilot.validate(batch, block, arm == "G2")
                        arch.write_json(directory / f"{i:06d}.json", batch)
                        done += WIDTH
                        arch.progress(args, arm, done, size*2)
                        print(name, arm, done, "/", size*2, flush=True)
            hashes.update(read_arm(args.out, name, arm)[1])
        result = dict(status="complete", hashes=hashes)
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != result:
            raise ValueError("Changed shard")
        arch.write_json(dest, result)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=size*2, planned=size*2))


def compare(records):
    rows = {a: [r for r, _ in records[a]] for a in ARMS}
    stats, normal = summarize(rows, SEEDS, [ARMS])
    excluded, pairs = {}, []
    for a, b in zip(records["G2"], records["Combat"], strict=True):
        reason = pilot.audit_pair(a, b)
        if reason:
            excluded[a[0]["seed"]] = reason
        else:
            pairs.append((a, b))
    strict = {}
    for key, fn in (("wins", lambda r: r["outcome"] == "won"), ("act3", lambda r: r["act"] >= 2)):
        deltas = [int(fn(b[0]))-int(fn(a[0])) for a, b in pairs]
        strict[key] = pilot.paired.effect(deltas, len(SEEDS))
        strict[key]["counts"] = {arm: sum(fn(pair[j][0]) for pair in pairs) for j, arm in enumerate(ARMS)}
    return dict(evaluation=stats, all_normal=normal, strict=strict, excluded=excluded,
                changed_seeds=sum(b[1]["changed"] > 0 for _, b in pairs),
                changed_actions=sum(b[1]["changed"] for _, b in pairs),
                combat_actions=sum(b[1]["combat"] for _, b in pairs))


def finalize(plan):
    records = {a: [] for a in ARMS}
    for name, (lo, hi) in PARTS.items():
        folder = ROOT / name
        if arch.read(folder / "manifest.json") != dict(plan, part=name, lo=lo, hi=hi):
            raise ValueError("Wrong shard manifest")
        hashes = {}
        for arm in ARMS:
            rows, receipts = read_arm(folder, name, arm)
            records[arm].extend(rows)
            hashes.update(receipts)
        if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes):
            raise ValueError("Changed evaluation archive")
    if arch.digest(train.TRAIN / "Combat.pt") != COMBAT_SHA or arch.digest(base.G2) != base.G2_SHA:
        raise ValueError("Changed weights")
    report = dict(status="complete", plan=plan, **compare(records))
    arch.write_json(ROOT / "summary.json", report)
    print(report["strict"], Counter(report["excluded"].values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, g2, specialist, plan = prepare()
    for name in [opt.part] if opt.part else PARTS:
        run_part(args, g2, specialist, plan, name)
    if all((ROOT / name / "summary.json").exists() for name in PARTS):
        with arch.run_lock(ROOT):
            finalize(plan)


if __name__ == "__main__":
    main()
