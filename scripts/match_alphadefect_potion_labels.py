"""Match the number of added potion decisions within each collection seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from alphadefect_rollout import potion_choice_under_attack
from sts2_rl.student import LABEL_SCHEMA


def read_source(root: Path, seed: str, policy: str, manifest: dict) -> tuple[dict, list[dict]]:
    source = root / f"{policy}-source"
    result = json.loads((source / f"{seed}.result.jsonl").read_text(encoding="utf-8"))
    if result["seed"] != seed or result["policy"] != policy:
        raise ValueError(f"Unexpected source for {seed} in {source}")
    if result["outcome"] not in {"won", "lost"} and not (
        result.get("reason") == "completed first act" and result["act"] == 1
    ):
        raise ValueError(f"Unexpected source ending for {seed} in {source}")
    actor_hash = manifest["teacher_sha256"] if policy == "teacher" else manifest["base_sha256"]
    if result["checkpoint_sha256"] != actor_hash or (
        policy == "student" and result["annotator_sha256"] != manifest["teacher_sha256"]
    ):
        raise ValueError(f"Unexpected model weights for {seed} in {source}")

    labels = []
    with (source / f"{seed}.jsonl").open(encoding="utf-8") as stream:
        count = 0
        for count, raw in enumerate(stream, start=1):
            row = json.loads(raw)
            if row["decision_index"] != count - 1:
                raise ValueError(f"Unexpected decision index for {seed} in {source}")
            eligible = potion_choice_under_attack(row)
            if policy == "student" and ("teacher_probs" in row) != eligible:
                raise ValueError(f"Missing or unexpected annotation for {seed} in {source}")
            if eligible:
                if policy == "teacher":
                    row["teacher_action"] = row["a"]
                row["seed"] = seed
                labels.append(row)
    if count != result["decisions"] or (policy == "student" and len(labels) != result["annotations"]):
        raise ValueError(f"Unexpected trajectory or annotation length for {seed} in {source}")
    return result, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with manifest and source trajectories")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    seeds = manifest["collection"]
    cap = manifest["max_labels_per_seed"]
    if len(seeds) != len(set(seeds)) or set(seeds) & set(manifest["held_out"]) or cap < 1:
        raise ValueError("Expected unique collection seeds disjoint from the holdout and a positive cap")

    sources = ("teacher", "student")
    labels = {policy: [] for policy in sources}
    format_keys = ("game_version", "character", "ascension", "observation_format", "vocab_sha256")
    label_format = None
    counts = {}
    rng = random.Random(manifest["rng_seed"])
    for seed in seeds:
        pools = {}
        for policy in sources:
            result, pools[policy] = read_source(args.data, seed, policy, manifest)
            current_format = {key: result[key] for key in format_keys}
            if label_format is not None and current_format != label_format:
                raise ValueError(f"Incompatible rollout format for {seed}")
            label_format = current_format
        selected = min(cap, *(len(pool) for pool in pools.values()))
        counts[seed] = dict(selected=selected, **{policy: len(pool) for policy, pool in pools.items()})
        for policy, pool in pools.items():
            labels[policy].extend(sorted(rng.sample(pool, selected), key=lambda row: row["decision_index"]))
    if not labels["teacher"]:
        raise ValueError("No matched labels")

    for policy in sources:
        header = dict(schema=LABEL_SCHEMA, source_policy=policy, teacher_sha256=manifest["teacher_sha256"], **label_format)
        target = args.data / f"{policy}-labels.jsonl"
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(header) + "\n")
            for row in labels[policy]:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    with (args.data / "label-counts.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(counts, stream, indent=2)
        stream.write("\n")
    print(f"Selected {len(labels['teacher'])} matched labels per arm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
