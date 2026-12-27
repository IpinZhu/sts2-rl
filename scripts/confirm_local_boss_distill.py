"""Independent 4096-seed confirmation of the frozen final-boss student."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from scripts import collect_local_boss_distill as data
from scripts import eval_local_boss_distill as pilot
from scripts import run_local_boss_student as direct
from scripts import train_local_boss_distill as training
from scripts.collect_local_boss_distill import WIDTH, arch, base, combat, source
from scripts.study_entity_followup import assert_disjoint
from scripts.train_alphadefect_ppo import atomic_write


ROOT = base.local.RUNS / "local-g2-v115-boss-distill-confirm-v1"
PREVIOUS = data.ROOT / "summary.json"
PREVIOUS_SHA = "cf15d0e79d8d0401c28a2f42e4e4d0a1c70a8d2364521bf2f191a2a983a7bd72"
BOSS_SHA = "93f014bc76032788e01cfc4cdab7a82c563278b52120bcfd61dc0a2c1a37e478"
PROTOCOL_SHA = "be1542b05221ab86a77b466e61ea3dc50c63ecc5fb79ec669ba9f5870cc01e85"
SEEDS = [f"LZCE{i:06X}" for i in range(4096)]
PARTS = {"part0": (0, 1376), "part1": (1376, 2752), "part2": (2752, 4096)}


def verify_seeds(g2, boss, dataset):
    combat.confirm.check_split({"G2": g2, "Boss": boss}, dataset, SEEDS)
    assert_disjoint(SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS,
                    combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if ([i for lo, hi in PARTS.values() for i in range(lo, hi)] != list(range(len(SEEDS)))
            or any(lo % WIDTH or hi % WIDTH for lo, hi in PARTS.values())):
        raise ValueError("Invalid confirmation schedule")


def prepare():
    if arch.digest(PREVIOUS) != PREVIOUS_SHA or arch.digest(Path(pilot.__file__)) != PROTOCOL_SHA:
        raise ValueError("Changed pilot or evaluation protocol")
    args, g2, ck, recipe = data.prepare()
    boss, fit = training.load(recipe)
    previous = arch.read(PREVIOUS)
    if (previous["status"] != "complete" or previous["plan"] != recipe or previous["training"] != fit
            or fit["checkpoint_sha256"] != BOSS_SHA or recipe["scope"] != "act3_boss_only"):
        raise ValueError("Unverified specialist")
    student = torch.load(training.MODEL, weights_only=True, map_location="cpu")
    verify_seeds(ck, student, arch.read(base.SOURCE / "dataset.json"))
    plan = dict(schema="boss-distill-confirm-v1", previous=PREVIOUS_SHA, G2=base.G2_SHA, Boss=BOSS_SHA,
                scope=recipe["scope"], width=WIDTH, prefix="LZCE", count=len(SEEDS), teacher=False,
                tolerance=recipe["tolerance"], primary="full.delta_pp", direct_per_part=WIDTH,
                protocol=PROTOCOL_SHA, runner=arch.digest(Path(direct.__file__)),
                stats=arch.digest(Path(data.prior.pilot.paired.__file__)), driver=arch.digest(Path(__file__)))
    return args, g2, boss.to(args.student_device), plan


def validate_batch(batch, seeds, verify_direct):
    refs, variants = batch["references"], batch["interventions"]
    if [r["run"]["seed"] for r in refs] != seeds:
        raise ValueError("Wrong batch seeds")
    rows = pilot.merge(refs, variants)
    index = {p["seed"]: p for p in variants}
    for r in refs:
        p = index.get(r["run"]["seed"])
        if p and (r["choices"] != p["control"]["choices"]
                  or p["changed"] != (r["choices"] != p["candidate"]["choices"])):
            raise ValueError("Control replay changed")
    if verify_direct:
        for r, actual in zip(refs, batch["direct"], strict=True):
            target = index.get(r["run"]["seed"], {}).get("candidate", r)
            if (r["anchor"] != actual["anchor"] or actual["run"] != target["run"]
                    or target["choices"] != actual["choices"]
                    or (not r["anchor"] and actual["trajectory"] != r["trajectory"])):
                raise ValueError(f"End-to-end mismatch {r['run']['seed']}")
    return rows


def evaluate(engines, seeds, g2, student, verify_direct):
    refs, _ = data.baseline(engines, seeds, g2, False)
    cases = [r for r in refs if r["anchor"] and r["run"]["outcome"] in arch.NORMAL]
    variants = pilot.compare_batch(engines, cases, g2, student) if cases else []
    sample = direct.play(engines, seeds, g2, student) if verify_direct else []
    batch = dict(references=refs, interventions=variants, direct=sample)
    validate_batch(batch, seeds, verify_direct)
    return batch


def run_part(args, g2, student, plan, name):
    lo, hi = PARTS[name]
    args.out = ROOT / name
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=name, lo=lo, hi=hi))
        hashes, pending = {}, []
        for i in range(lo, hi, WIDTH):
            path = args.out / f"{i:06d}.json"
            if path.exists():
                validate_batch(arch.read(path), SEEDS[i:i+WIDTH], i == lo)
                hashes[path.name] = arch.digest(path)
            else:
                pending.append((i, path))
        done = len(hashes)*WIDTH
        if pending:
            arch.progress(args, "paired", done, hi-lo)
            with arch.Engines(args, "paired", WIDTH) as engines:
                for i, path in pending:
                    batch = evaluate(engines, SEEDS[i:i+WIDTH], g2, student, i == lo)
                    arch.write_json(path, batch)
                    hashes[path.name] = arch.digest(path)
                    done += WIDTH
                    arch.progress(args, "paired", done, hi-lo)
                    print(name, done, "/", hi-lo, flush=True)
        report = dict(status="complete", hashes=hashes)
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed result archive")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=done, planned=hi-lo))


def finalize(plan):
    rows, archives = [], {}
    for name, (lo, hi) in PARTS.items():
        folder = ROOT / name
        if arch.read(folder / "manifest.json") != dict(plan, part=name, lo=lo, hi=hi):
            raise ValueError("Wrong partition")
        hashes = {}
        for i in range(lo, hi, WIDTH):
            path = folder / f"{i:06d}.json"
            rows.extend(validate_batch(arch.read(path), SEEDS[i:i+WIDTH], i == lo))
            hashes[path.name] = arch.digest(path)
        if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes):
            raise ValueError("Broken partition archive")
        archives[name] = arch.digest(folder / "summary.json")
    if arch.digest(training.MODEL) != BOSS_SHA or arch.digest(base.G2) != base.G2_SHA:
        raise ValueError("Weights changed")
    csv = ROOT / "pairs.csv"
    atomic_write(csv, lambda p: pilot.write_pairs(p, rows))
    result = dict(status="complete", plan=plan, archives=archives, pairs=arch.digest(csv),
                  **pilot.summarize(rows), quarters=[pilot.effect(rows[i:i+1024]) for i in range(0, len(rows), 1024)])
    dest = ROOT / "summary.json"
    if dest.exists() and arch.read(dest) != result:
        raise ValueError("Confirmation results changed")
    arch.write_json(dest, result)
    print(result["full"], result["final_fights"], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, g2, student, plan = prepare()
    for name in [opt.part] if opt.part else PARTS:
        run_part(args, g2, student, plan, name)
    if all((ROOT / name / "summary.json").exists() for name in PARTS):
        with arch.run_lock(ROOT):
            finalize(plan)


if __name__ == "__main__":
    main()
