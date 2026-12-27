"""Confirm the fixed Act 2 boss specialist on 4096 new paired openings."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from scripts import collect_local_act2_boss as study
from scripts import eval_local_act2_boss as pilot
from scripts.collect_local_act2_boss import WIDTH, arch, assert_disjoint, base, combat, data, early, frozen, source
from scripts.train_alphadefect_ppo import atomic_write


ROOT = base.local.RUNS / "local-g2-v115-act2-boss-confirm-v1"
ORIGINAL = study.ROOT/"summary.json"
PILOT_SHA = "4dc07c34b7eb8c5b973b8e7f3b99b4e276296452874f768da8a09d1144a7f609"
MODEL_SHA = "14b8c4494fe795464a60c26dae493a484b55040892e819136e22df1e11b74d60"
SEEDS = [f"LZBC{i:06X}" for i in range(4096)]
PARTS = {"part0": SEEDS[:1376], "part1": SEEDS[1376:2752], "part2": SEEDS[2752:]}


def check_split(checkpoints, original):
    combat.confirm.check_split(checkpoints, original, SEEDS)
    assert_disjoint(SEEDS, study.TRAIN, study.VALID, study.TEST, early.SEEDS, study.previous.TEST, frozen.SEEDS,
                    data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS, combat.SEEDS, combat.TEST,
                    combat.confirm.SEEDS, combat.split.NEW, combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sum(PARTS.values(), []) != SEEDS or len(SEEDS) != 4096 or any(len(v) % WIDTH for v in PARTS.values()):
        raise ValueError("Incorrect confirmation split")


def prepare():
    if arch.digest(ORIGINAL) != PILOT_SHA:
        raise ValueError("Changed initial evaluation")
    args, g2, final, previous = study.prepare()
    second, fit = pilot.training.load(previous)
    report = arch.read(ORIGINAL)
    if (report["plan"] != previous or report["training"] != fit or report["status"] != "complete"
            or fit["checkpoint_sha256"] != MODEL_SHA or previous["scope"] != "act2_boss_only"):
        raise ValueError("Unexpected frozen student")
    for name in study.EVAL:
        folder = study.ROOT/name
        if (arch.digest(folder/"summary.json") != report["hashes"][name]
                or arch.read(folder/"manifest.json") != pilot.manifest(name, previous, fit)):
            raise ValueError("Changed evaluation protocol")
    weights = {"G2": base.G2, "Act2Boss": pilot.training.MODEL, "Boss": frozen.training.MODEL}
    check_split({k: torch.load(p, map_location="cpu", weights_only=True) for k, p in weights.items()},
                arch.read(base.SOURCE/"dataset.json"))
    plan = dict(schema="act2-boss-confirm-v1", previous=PILOT_SHA, G2=base.G2_SHA, final=frozen.BOSS_SHA,
                second=MODEL_SHA, prefix="LZBC", count=len(SEEDS), width=WIDTH, teacher=False,
                scope=previous["scope"], tolerance=previous["tolerance"], primary="full.delta_pp",
                driver=arch.digest(Path(__file__)), runner=arch.digest(Path(pilot.__file__)),
                baseline=arch.digest(Path(early.__file__)), stats=arch.digest(Path(pilot.stats.__file__)),
                paired=arch.digest(Path(data.prior.pilot.paired.__file__)))
    return args, g2, second.to(args.student_device), final, plan


def run_batch(engines, seeds, g2, second, final):
    starts = [dict(seed=s, entries=[], tape=[]) for s in seeds]
    control = early.play(engines, starts, g2, final)
    treatment = pilot.play(engines, seeds, g2, second, final)
    return dict(control=control, treatment=treatment)


def validate(batch, seeds):
    pilot.reference.validate(batch["control"], seeds)
    rows = [pilot.pair(a, b) for a, b in zip(batch["control"], batch["treatment"], strict=True)]
    if any(r["Base_boss2"] and r["Base_boss2"] not in study.BOSSES for r in rows):
        raise ValueError("Unexpected second boss encounter")
    return rows


def collect(args, g2, second, final, plan, part):
    args.out, seeds = ROOT/part, PARTS[part]
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        rows, hashes = [], {}
        arch.progress(args, "paired", 0, len(seeds))
        with arch.Engines(args, "direct", WIDTH) as engines:
            for i in range(0, len(seeds), WIDTH):
                block = seeds[i:i+WIDTH]
                path = args.out/f"{i:06d}.json"
                batch = arch.read(path) if path.exists() else run_batch(engines, block, g2, second, final)
                rows.extend(validate(batch, block))
                if not path.exists():
                    arch.write_json(path, batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired", len(rows), len(seeds))
                print(part, len(rows), "/", len(seeds), flush=True)
        dest = args.out/"summary.json"
        report = dict(status="complete", hashes=hashes, **pilot.summarize(rows))
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed confirmation results")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(rows), planned=len(seeds)))


def finalize(plan):
    rows, archives = [], {}
    for part, seeds in PARTS.items():
        folder = ROOT/part
        if arch.read(folder/"manifest.json") != dict(plan, part=part):
            raise ValueError("Incompatible confirmation")
        group, hashes = [], {}
        for i in range(0, len(seeds), WIDTH):
            path = folder/f"{i:06d}.json"
            hashes[path.name] = arch.digest(path)
            group.extend(validate(arch.read(path), seeds[i:i+WIDTH]))
        if arch.read(folder/"summary.json") != dict(status="complete", hashes=hashes, **pilot.summarize(group)):
            raise ValueError("Changed paired archive")
        archives[part] = arch.digest(folder/"summary.json")
        rows.extend(group)
    if ([r["seed"] for r in rows] != SEEDS or arch.digest(base.G2) != plan["G2"]
            or arch.digest(frozen.training.MODEL) != plan["final"] or arch.digest(pilot.training.MODEL) != plan["second"]
            or arch.digest(ORIGINAL) != PILOT_SHA):
        raise ValueError("Changed seed schedule or weights")
    csv, dest = ROOT/"pairs.csv", ROOT/"summary.json"
    atomic_write(csv, lambda path: frozen.pilot.write_pairs(path, rows))
    report = dict(status="complete", plan=plan, archives=archives, pairs=arch.digest(csv),
                  quarters=[pilot.stats.compare(rows[i:i+1024], "Base", "Act2") for i in range(0, len(rows), 1024)],
                  **pilot.summarize(rows))
    if dest.exists() and arch.read(dest) != report:
        raise ValueError("Changed final report")
    arch.write_json(dest, report)
    print(report["full"], report["act3"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, g2, second, final, plan = prepare()
    for part in [opt.part] if opt.part else PARTS:
        collect(args, g2, second, final, plan, part)
    if all((ROOT/k/"summary.json").exists() for k in PARTS):
        with arch.run_lock(ROOT):
            finalize(plan)
