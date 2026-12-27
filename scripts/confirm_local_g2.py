"""Confirm three frozen v0.115.0 policies on a new, paired 2,048-seed holdout."""

from argparse import ArgumentParser
from math import sqrt
from pathlib import Path

import torch

from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_architecture as arch
from scripts import study_dual_clock_ppo as paired_stats
from scripts.study_entity_followup import assert_disjoint, canonical_hash, load_entity, summarize


ROOT = base.local.RUNS / "local-g2-v115-confirm-v1"
PREVIOUS = source.ROOT / "summary.json"
PREVIOUS_SHA = "c80887573f178961b468fa584a0ed439262aaf79b362910234973a114aa58585"
ARMS = ("G2", "Control", "Mixed")
CONTRASTS = (("Control", "Mixed"), ("G2", "Mixed"), ("G2", "Control"))
PREFIX, COUNT, ENVS = "LGF", 2048, 32
SEEDS = [f"{PREFIX}E{i:06X}" for i in range(COUNT)]


def check_split(checkpoints, original, seeds):
    prior = set(original["train_seeds"] + original["validation_seeds"])
    for ck in checkpoints.values():
        prior.update(ck["train_seeds"])
        prior.update(ck["validation_seeds"])
    for prefix, n in (("ARLTE", 256), ("LGPT", 64), ("LGRA", 4), ("LGRC", 128),
                      ("LGRT", 384), ("LGRE", 512)):
        prior.update(f"{prefix}{i:06X}" for i in range(n))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate confirmation seeds")
    assert_disjoint(prior, seeds)


def prepare():
    if arch.digest(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError("Unexpected replay comparison")
    old = arch.read(PREVIOUS)
    args, g2, ck, info = base.prepare(ROOT, PREFIX, COUNT)
    args.envs = info["envs"] = ENVS
    provenance = old["plan"]["source"]
    original = base.SOURCE / "dataset.json"
    if (old["status"] != "complete" or arch.digest(original) != provenance["original_dataset"]
            or any(provenance[k] != v for k, v in info.items() if k not in ("eval_prefix", "count"))):
        raise ValueError("Runtime differs from the original replay study")
    models, checkpoints, hashes = {"G2": g2}, {"G2": ck}, {"G2": base.G2_SHA}
    for arm in ARMS[1:]:
        hashes[arm] = old["training"][arm]["checkpoint_sha256"]
        path = source.ROOT / arm / f"{arm}.pt"
        model, candidate = load_entity(path, arm, info["vocab_sha256"], hashes[arm])
        if (candidate["init_sha256"] != base.G2_SHA or candidate["updates"] != 12
                or candidate["plan_sha256"] != canonical_hash(dict(old["plan"], arm=arm))):
            raise ValueError(f"Unexpected {arm} training provenance")
        models[arm], checkpoints[arm] = model, candidate
    check_split(checkpoints, arch.read(original), SEEDS)
    for model in models.values():
        model.eval().requires_grad_(False)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite policy")
    plan = dict(info, schema="local-g2-confirm-v1", previous=PREVIOUS_SHA, weights=hashes,
                confirmation=arch.digest(Path(__file__)), statistics=arch.digest(Path(paired_stats.__file__)),
                primary="Mixed_minus_Control.wins", baseline="G2", teacher=False)
    return args, models, plan


def interval(test):
    """Normal approximation using the sample variance of paired binary differences."""
    n = test["complete_pairs"]
    if n < 2:
        return None
    a, b = test["gained"], test["lost"]
    variance = (a + b - (a-b)**2 / n) / (n-1)
    margin = 196 * sqrt(variance / n)
    return [test["delta_pp"] - margin, test["delta_pp"] + margin]


def archived(arm):
    folder = ROOT / arm / f"eval-{arm}"
    rows = []
    for offset in range(0, COUNT, ENVS):
        batch = arch.read(folder / f"{offset:06d}.json")["runs"]
        if ([r["seed"] for r in batch] != SEEDS[offset:offset+ENVS]
                or any(r["outcome"] not in {"won", "lost", "engine_failed", "truncated"}
                       or r["start_source_seed"] is not None for r in batch)):
            raise ValueError(f"Invalid {arm} holdout batch at {offset}")
        rows.extend(batch)
    return rows


def receipt(arm, rows):
    stats, _ = summarize({arm: rows}, SEEDS, [])
    return dict(status="complete", evaluation=stats, rows_sha256=canonical_hash(rows))


def evaluate(args, arm, model, plan):
    args.out = ROOT / arm
    with source.running(args.out):
        base.bind(args.out, dict(plan, arm=arm))
        result = args.out / "summary.json"
        if result.exists():
            if arch.read(result) != receipt(arm, archived(arm)):
                raise ValueError(f"Changed {arm} records")
        else:
            arch.progress(args, "eval-" + arm, 0, COUNT)
            rows = arch.evaluate_cohort(args, arm, None, model.to(args.student_device))
            if rows != archived(arm):
                raise ValueError(f"Saved {arm} rows differ")
            report = receipt(arm, rows)
            arch.write_json(result, report)
            print(report["evaluation"], flush=True)
        arch.write_json(args.out / "progress.json", dict(status="complete"))


def compare(plan):
    results = {}
    for arm in ARMS:
        out = ROOT / arm
        results[arm] = archived(arm)
        if (arch.read(out / "manifest.json") != dict(plan, arm=arm)
                or arch.read(out / "summary.json") != receipt(arm, results[arm])):
            raise ValueError(f"Unverified {arm} evaluation")
    stats, comparisons = summarize(results, SEEDS, CONTRASTS)
    for paired in comparisons.values():
        for test in paired.values():
            test["approx_ci95_pp"] = interval(test)
    return dict(status="complete", plan=plan, evaluation=stats, comparisons=comparisons)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, help="Only evaluate this policy")
    opt = parser.parse_args()
    args, models, plan = prepare()
    for arm in ([opt.arm] if opt.arm else ARMS):
        evaluate(args, arm, models[arm], plan)
    if all((ROOT / name / "summary.json").exists() for name in ARMS):
        with arch.run_lock(ROOT):
            report = compare(plan)
            arch.write_json(ROOT / "summary.json", report)
            for key, contrasts in report["comparisons"].items():
                print(key, contrasts["wins"])


if __name__ == "__main__":
    main()
