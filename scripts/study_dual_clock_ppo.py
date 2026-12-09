"""Run four fixed-budget PPO credit-assignment ablations and a paired holdout."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import comb, isfinite
from pathlib import Path
from time import monotonic
import json
import os
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_alphadefect_ppo import (
    Engines, Game, Start, episode, outcome, policy_batch, run_lock, set_frame, write_json,
)
from sts2_rl.student import load_policy, vocabulary_hash

ARMS = {
    "G0": [],
    "G1": ["--strategic-gae-lambda", "0.95"],
    "G2": ["--separate-advantage-normalization"],
    "G3": ["--strategic-gae-lambda", "0.95", "--separate-advantage-normalization"],
}
INIT_SHA256 = "eab242cf635c5aa18cab8276b67aae9b33153da7f35e625b1019fee2a620598a"
NORMAL = {"won", "lost"}


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completed(path):
    latest = path / "latest.pt"
    if not latest.exists():
        return 0
    return int(torch.load(latest, map_location="cpu", weights_only=True)["counters"]["updates"])


def train_arm(args, arm, deadline):
    dest = args.out / arm
    remaining = deadline - monotonic() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        return dict(updates=completed(dest), state="pending")
    initial = completed(dest)
    if initial == args.updates and (dest / "student.pt").exists():
        blob = torch.load(dest / "student.pt", map_location="cpu", weights_only=True)
        if blob.get("ppo_updates") == args.updates:
            return dict(updates=initial, state="complete", sha256=digest(dest / "student.pt"))
    if initial > args.updates:
        raise ValueError(f"{arm} exceeds the fixed training budget")
    command = [sys.executable, "-u", str(ROOT / "scripts/train_alphadefect_ppo.py"),
               "--upstream", str(args.upstream), "--game-bin", str(args.game_bin), "--dotnet", str(args.dotnet),
               "--init", str(args.init), "--out", str(dest), "--device", args.device,
               "--seed", str(args.seed), "--envs", str(args.envs), "--threads", "1",
               "--rollout-steps", str(args.rollout_steps), "--updates", str(args.updates),
               "--epochs", str(args.epochs), "--minibatch", "128", "--episode-limit", "6000",
               "--eval-runs", str(args.eval_runs), "--eval-every", str(args.eval_every),
               "--learning-rate", "1e-5", "--reference-kl-weight", "0.2", "--sampling-temperature", "0.7",
               "--advantage-min-std", "0.05", "--gae-lambda", "0.95", *ARMS[arm]]
    if remaining is not None:
        command.extend(("--max-hours", str(max(remaining / 3600, 0.0001))))
    if (dest / "latest.pt").exists():
        command.append("--resume")
    dest.mkdir(exist_ok=True)
    with (dest / "worker.log").open("ab", buffering=0) as log:
        print(f"{arm} starting at update {initial}/{args.updates}", flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    n = completed(dest)
    if result.returncode:
        return dict(updates=n, state="failed", exit_code=result.returncode)
    if n != args.updates:
        return dict(updates=n, state="incomplete")
    blob = torch.load(dest / "student.pt", map_location="cpu", weights_only=True)
    if blob.get("ppo_updates") != args.updates:
        raise RuntimeError(f"{arm} exported the wrong checkpoint")
    return dict(updates=n, state="complete", sha256=digest(dest / "student.pt"))


@torch.inference_mode()
def eval_batch(engines, policy, seeds):
    """Only the projected public observation is passed to the greedy student."""
    replies = engines.call({i: Start(seed).request() for i, seed in enumerate(seeds)})
    games = [Game(seed) for seed in seeds]
    results = [None] * len(seeds)
    while replies:
        indices, positions = [], []
        for i, (obs, error) in replies.items():
            game = games[i]
            state, reason = outcome(obs, error, game.decisions, 6000)
            if not game.decisions and state is not None:
                state, reason = "engine_failed", reason or "invalid initial observation"
            set_frame(game, obs)
            if state is not None:
                results[i] = episode(game, state, reason)
                if state == "engine_failed":
                    engines.replace(i)
                continue
            indices.append(i)
            positions.append(engines.project(obs, policy.power_ids))
        if not indices:
            break
        action = policy(*policy_batch(positions, torch.device("cpu"))).argmax(dim=-1).tolist()
        for i in indices:
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=a) for i, a in zip(indices, action, strict=True)})
    return results


def paired(rows, a, b, predicate, planned):
    gain = loss = complete = 0
    for row in rows:
        left, right = row["arms"][a], row["arms"][b]
        if left["outcome"] not in NORMAL or right["outcome"] not in NORMAL:
            continue
        complete += 1
        x, y = predicate(left), predicate(right)
        gain += y and not x
        loss += x and not y
    unknown = planned - complete
    n = gain + loss
    return dict(complete_pairs=complete, unknown_pairs=unknown, gained=gain, lost=loss,
                delta_pp=100 * (gain - loss) / complete if complete else None,
                planned_delta_bounds_pp=[100 * (gain - loss - unknown) / planned,
                                         100 * (gain - loss + unknown) / planned],
                exact_p_two_sided=min(1.0, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / (1 << n))
                if complete else None)


def summarize(rows, planned):
    names = ("initial", *ARMS)
    arms = {}
    for arm in names:
        runs = [row["arms"][arm] for row in rows]
        complete = [r for r in runs if r["outcome"] in NORMAL]
        arms[arm] = dict(outcomes=dict(Counter(r["outcome"] for r in runs)),
                         act2=sum(r["act"] >= 1 for r in complete), act3=sum(r["act"] >= 2 for r in complete),
                         mean_end_floor=sum(r["floor"] for r in complete) / len(complete) if complete else None)
    contrasts = {}
    for a, b in [("G0", "G1"), ("G0", "G2"), ("G0", "G3"), ("G1", "G3"), ("G2", "G3"),
                 *(("initial", arm) for arm in ARMS)]:
        contrasts[f"{b}_minus_{a}"] = dict(
            wins=paired(rows, a, b, lambda r: r["outcome"] == "won", planned),
            act2=paired(rows, a, b, lambda r: r["act"] >= 1, planned),
            act3=paired(rows, a, b, lambda r: r["act"] >= 2, planned),
        )
    return dict(planned=planned, attempted=len(rows), arms=arms, contrasts=contrasts)


def holdout(args, vocab, trained, deadline):
    os.environ["STS2_GAME_DIR"] = str(args.game_bin)
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet)
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(args.upstream / "python"))
    torch.set_num_threads(1)
    hashes = dict(initial=digest(args.init), **{k: v["sha256"] for k, v in trained.items()})
    folder = args.out / "holdout"
    folder.mkdir(exist_ok=True)
    plan = dict(checkpoints=hashes, prefix=args.eval_prefix, count=args.eval_count, envs=args.eval_envs)
    manifest = folder / "manifest.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("Holdout checkpoint or seed plan changed")
    if not manifest.exists():
        write_json(manifest, plan)
    paths = dict(initial=args.init, **{k: args.out / k / "student.pt" for k in ARMS})
    policies = {k: load_policy(p, vocab).eval() for k, p in paths.items()}
    rows = []
    with Engines(Namespace(out=args.out, engine_timeout=45), "holdout", args.eval_envs) as engines:
        for offset in range(0, args.eval_count, args.eval_envs):
            seeds = [f"{args.eval_prefix}{i:06X}" for i in range(offset, min(offset + args.eval_envs, args.eval_count))]
            path = folder / f"batch-{offset:06d}.json"
            if path.exists():
                batch = read(path)["rows"]
                if [row["seed"] for row in batch] != seeds or any(set(row["arms"]) != set(policies) for row in batch):
                    raise ValueError(f"Saved holdout differs at {path}")
            else:
                if deadline is not None and monotonic() >= deadline:
                    break
                results = {k: eval_batch(engines, policy, seeds) for k, policy in policies.items()}
                batch = [dict(seed=seed, arms={k: r[i] for k, r in results.items()}) for i, seed in enumerate(seeds)]
                write_json(path, dict(rows=batch))
            rows.extend(batch)
            if len(rows) % 32 == 0 or len(rows) == args.eval_count:
                print(f"holdout {len(rows)}/{args.eval_count}", flush=True)
    return summarize(rows, args.eval_count)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "init", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=64111)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=4096)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-runs", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=128)
    parser.add_argument("--eval-count", type=int, default=1024)
    parser.add_argument("--eval-envs", type=int, default=4)
    parser.add_argument("--eval-prefix", default="DG1E")
    parser.add_argument("--max-hours", type=float, default=6)
    args = parser.parse_args()
    if (min(args.envs, args.parallel_jobs, args.rollout_steps, args.updates, args.epochs, args.eval_count,
            args.eval_runs, args.eval_every, args.eval_envs) < 1 or args.parallel_jobs > len(ARMS)
        or args.rollout_steps < 2 or args.rollout_steps % args.envs or not 0 <= args.seed <= 65535
        or not isfinite(args.max_hours) or args.max_hours < 0 or args.eval_count > 0x1000000
        or not args.eval_prefix.startswith("DG") or not args.eval_prefix.isalnum() or not args.eval_prefix.isupper()):
        parser.error("Invalid budget or seed prefix (use a fresh DG... prefix)")
    for name in ("upstream", "game_bin", "dotnet", "init"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    if digest(args.init) != INIT_SHA256:
        raise ValueError("Expected the frozen #16 initialization checkpoint")
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    load_policy(args.init, vocab)
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k not in ("max_hours", "parallel_jobs")}
    code = {name: digest(ROOT / name) for name in ("scripts/study_dual_clock_ppo.py", "scripts/train_alphadefect_ppo.py",
                                                   "sts2_rl/online_ppo.py", "sts2_rl/student.py")}
    plan = dict(schema="dual-clock-suite-v1", config=config, arms=ARMS, primary="G3_minus_G0.wins",
                init_sha256=INIT_SHA256, vocab_sha256=vocab, code_sha256=code,
                engine_sha256=digest(args.upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                torch_version=str(torch.__version__), training_reward="whole-run win", evaluation="greedy")
    args.out.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + args.max_hours * 3600 if args.max_hours else None
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("The suite manifest changed; resume the original config or use a new output directory")
        if not manifest.exists():
            write_json(manifest, plan)
        with ThreadPoolExecutor(max_workers=args.parallel_jobs) as pool:
            futures = {arm: pool.submit(train_arm, args, arm, deadline) for arm in ARMS}
            trained = {arm: future.result() for arm, future in futures.items()}
        result = dict(status="incomplete", primary_metric="whole_run_wins", primary_comparison="G3_minus_G0",
                      trained=trained)
        if any(v["state"] == "failed" for v in trained.values()):
            result["status"] = "failed"
        elif all(v["state"] == "complete" for v in trained.values()):
            result["evaluation"] = holdout(args, vocab, trained, deadline)
            if result["evaluation"]["attempted"] == args.eval_count:
                result["status"] = "complete"
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        if result["status"] == "failed":
            raise RuntimeError("One or more training arms failed; inspect worker logs before resuming")


if __name__ == "__main__":
    main()
