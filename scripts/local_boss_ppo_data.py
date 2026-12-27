"""Freeze the distilled controller and build unseen G2 game prefixes for Boss PPO."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from scripts import confirm_local_boss_distill as frozen
from scripts.collect_local_boss_distill import WIDTH, arch, base, combat, source
from scripts.confirm_local_boss_distill import data, training
from scripts.study_entity_followup import assert_disjoint


ROOT = base.local.RUNS / "local-g2-v115-boss-ppo-v1"
CONFIRM_SHA = "9a8fed3824cbd24fc7a0ddd5ee9d9af3fce4c3f03f817ed6bab9e0e198790edf"
TEST = [f"LZPE{i:06X}" for i in range(4096)]
PARTS = {"ref0": TEST[:2048], "ref1": TEST[2048:]}
RNG = 20261229
CFG = dict(combat.CFG, updates=64, runs_per_update=64, temperature=0.45, epochs=1, minibatch=128,
           learning_rate=1e-5, anchor_kl_weight=0.5, critic_warmup_updates=2, minimum_complete_runs=56)


def check_split(ck, original):
    combat.confirm.check_split({"Boss": ck}, original, TEST)
    assert_disjoint(TEST, frozen.SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS,
                    combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sum(PARTS.values(), []) != TEST or len(TEST) != 4096:
        raise ValueError("Wrong evaluation schedule")


def prepare():
    args, g2, boss, prior = frozen.prepare()
    path = frozen.ROOT / "summary.json"
    if arch.digest(path) != CONFIRM_SHA or arch.read(path)["plan"] != prior:
        raise ValueError("Changed confirmation study")
    ck = torch.load(training.MODEL, weights_only=True, map_location="cpu")
    check_split(ck, arch.read(base.SOURCE / "dataset.json"))
    recipe = arch.read(frozen.PREVIOUS)["plan"]
    plan = dict(schema="final-boss-ppo-v1", source=CONFIRM_SHA, G2=base.G2_SHA, Boss=frozen.BOSS_SHA,
                config=CFG, rng=RNG, vocab=recipe["vocab"], scope="act3_boss_only", selection="last",
                actor_reference="Boss", fallback="G2", teacher=False, prefix="LZPE", count=len(TEST),
                primary="paired_full_run_wins", width=WIDTH, tolerance=prior["tolerance"],
                data_driver=arch.digest(Path(__file__)))
    return args, g2, boss, ck, recipe, plan


def reference(part):
    args, g2, _, _, _, plan = prepare()
    args.out = ROOT / part
    seeds = PARTS[part]
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        files, pending = {}, []
        for i in range(0, len(seeds), WIDTH):
            path = args.out / f"{i:06d}.json"
            block = seeds[i:i+WIDTH]
            if not path.exists():
                pending.append((path, block))
            elif [r["run"]["seed"] for r in arch.read(path)] != block:
                raise ValueError("Changed reference batch")
            else:
                files[path.name] = arch.digest(path)
        done = len(files)*WIDTH
        if pending:
            arch.progress(args, "G2", done, len(seeds))
            with arch.Engines(args, "G2", WIDTH) as engines:
                for path, block in pending:
                    rows, _ = data.baseline(engines, block, g2, False)
                    if [r["run"]["seed"] for r in rows] != block:
                        raise ValueError("Unexpected seed")
                    arch.write_json(path, rows)
                    files[path.name] = arch.digest(path)
                    done += len(block)
                    arch.progress(args, "G2", done, len(seeds))
                    print(part, done, "/", len(seeds), flush=True)
        report = dict(status="complete", hashes=files)
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed reference archive")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=done, planned=done))


def read_references(part, plan):
    folder = ROOT / part
    if arch.read(folder / "manifest.json") != dict(plan, part=part):
        raise ValueError("Incompatible G2 prefixes")
    hashes, rows = {}, []
    for i in range(0, len(PARTS[part]), WIDTH):
        path = folder / f"{i:06d}.json"
        hashes[path.name] = arch.digest(path)
        rows.extend(arch.read(path))
    if (arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes)
            or [r["run"]["seed"] for r in rows] != PARTS[part]):
        raise ValueError("Invalid G2 reference archive")
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS, required=True)
    reference(parser.parse_args().part)
