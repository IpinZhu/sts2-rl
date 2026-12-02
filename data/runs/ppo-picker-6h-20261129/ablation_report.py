"""Pair each ablation with the reference's existing whole-run evaluations."""

from collections import Counter
import json
from pathlib import Path
import sys

from picker import VARIANTS, compare_pairs


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(run, manifest):
    rows = {}
    for path in sorted((run / "batches").glob("*.json")):
        offset = int(path.stem)
        batch = read(path)["ppo"]
        expected = [f"{manifest['eval_prefix']}{i:05X}" for i in range(offset, offset + len(batch))]
        if [row["seed"] for row in batch] != expected or rows.keys() & set(expected):
            raise ValueError(f"Unexpected evaluation seeds in {path}")
        rows.update(zip(expected, batch, strict=True))
    return rows


def report(ref_dir, ablations):
    if not (ref_dir / "summary.json").is_file():
        print("Waiting for the reference evaluation to finish.")
        return
    ref = read(ref_dir / "manifest.json")
    fields = (
        "game_version", "checkpoints", "vocab_sha256", "torch_version", "device", "engine_sha256",
        "envs", "decision_limit", "eval_prefix", "train_prefix", "train_seconds", "eval_count",
        "sampling_temperature", "learning_rate", "evaluation", "training_reward",
    )
    if (ref["advantage_floor"], ref["reference_kl_weight"]) != VARIANTS["reference"]:
        raise ValueError("Reference has an unexpected PPO configuration")
    ref_rows = load_rows(ref_dir, ref)
    ref_train = read(ref_dir / "train-summary.json")
    for variant in ("no-adv-floor", "lower-kl"):
        run = ablations / variant / "run"
        if not (run / "summary.json").is_file():
            continue
        manifest = read(run / "manifest.json")
        if any(ref[name] != manifest[name] for name in fields):
            raise ValueError(f"{variant} evaluation or training configuration differs from the reference")
        if (manifest["advantage_floor"], manifest["reference_kl_weight"]) != VARIANTS[variant]:
            raise ValueError(f"{variant} has an unexpected PPO configuration")
        rows = load_rows(run, manifest)
        common = sorted(ref_rows.keys() & rows.keys())
        result = compare_pairs(((ref_rows[seed], rows[seed]) for seed in common), ref["eval_count"])
        training = read(run / "train-summary.json")
        print(json.dumps(dict(
            variant=variant, shared_evaluation_seeds=len(common),
            reference_updates=ref_train["updates"], variant_updates=training["updates"],
            reference_outcomes=dict(Counter(ref_rows[seed]["outcome"] for seed in common)),
            variant_outcomes=dict(Counter(rows[seed]["outcome"] for seed in common)),
            variant_minus_reference=result,
        ), indent=2))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
