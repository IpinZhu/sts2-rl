"""Replay teacher trajectories to collect reachable Act 3 starts for PPO."""

from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from train_alphadefect_ppo import Engines, request, write_json


def collect(engines, paths, count, metadata):
    records, failures = [], []
    workers = len(engines.envs)
    for offset in range(0, len(paths), workers):
        batch = paths[offset:offset + workers]
        rows = {i: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                for i, path in enumerate(batch)}
        frames = engines.call({i: dict(request(path.stem), snapshots=True) for i, path in enumerate(batch)})
        step = 0
        while frames:
            choices = {}
            for i, (obs, error) in frames.items():
                seed = batch[i].stem
                if error or obs.done or obs.stuck or step >= len(rows[i]):
                    failures.append(dict(seed=seed, step=step, reason=error or "ended before Act 3"))
                    if error or obs.stuck:
                        engines.replace(i)
                    continue
                prior = rows[i][step]
                observed = engines.describe(obs, 0, np.zeros(obs.num_actions))
                if obs.decision.name != prior["kind"] or observed["c"] != prior["c"] or observed["g"] != prior["g"]:
                    failures.append(dict(seed=seed, step=step, reason="recorded decision mismatch"))
                    continue
                snapshot = (obs.extra or {}).get("act_start")
                if snapshot and snapshot.get("Act") == 2:
                    records.append(dict(source_seed=seed, source_step=step, start_floor=obs.floor,
                                        act_start=snapshot, public_hp=obs.hp))
                else:
                    choices[i] = dict(op="step", action=prior["a"])
            frames = engines.call(choices)
            step += 1
        if len(records) >= count:
            return dict(**metadata, records=records[:count], failures=failures)
    raise RuntimeError(f"Collected only {len(records)}/{count} starts for {metadata['split']}: {failures}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "out", "train-replays", "eval-replays"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=16)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--engine-timeout", type=float, default=45)
    parser.add_argument("--seed", type=int, default=28114)
    args = parser.parse_args()
    if min(args.train_count, args.eval_count, args.envs, args.engine_timeout) <= 0:
        parser.error("Counts, environment count and timeout must be positive")
    upstream = args.upstream.resolve(strict=True)
    version = (upstream / "engine/game_version.txt").read_text(encoding="utf-8").strip()
    if version != "v0.114.0":
        raise ValueError(f"Expected v0.114.0, found {version}")
    candidates = {split: sorted(path for path in directory.glob("*.jsonl") if not path.name.endswith(".result.jsonl"))
                  for split, directory in (("train", args.train_replays), ("eval", args.eval_replays))}
    if {p.stem for p in candidates["train"]} & {p.stem for p in candidates["eval"]}:
        raise ValueError("Training and evaluation trajectories must use distinct source seeds")
    if any((args.out / f"{split}-starts.json").exists() for split in candidates):
        raise ValueError("Snapshot files already exist; choose a new output directory")
    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    sys.path.insert(0, str(upstream / "python"))
    vocab = upstream / "engine/catalog/vocab.txt"
    engine = upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    meta = dict(schema="alphadefect-act-start-v1", version=version, character="IRONCLAD", ascension=0,
                vocab_sha256=hashlib.sha256(vocab.read_bytes()).hexdigest(),
                engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest())
    rng = random.Random(args.seed)
    with Engines(args, "snapshot-replay", args.envs) as engines:
        for split, count in (("train", args.train_count), ("eval", args.eval_count)):
            paths = candidates[split]
            rng.shuffle(paths)
            result = collect(engines, paths, count, dict(**meta, split=split))
            write_json(args.out / f"{split}-starts.json", result)
            print(f"{split}: {len(result['records'])} starts, {len(result['failures'])} rejected trajectories", flush=True)


if __name__ == "__main__":
    main()
