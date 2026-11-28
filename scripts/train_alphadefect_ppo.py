"""Train the v2 student online in the AlphaDefect v0.114.0 headless game."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sts2_rl.online_ppo import ActorCritic, Decision, policy_batch, update
from sts2_rl.student import COMBAT_SCHEMA, Position, encode, load_policy, vocabulary_hash


@dataclass
class Game:
    seed: str = ""
    position: Position | None = None
    decisions: int = 0
    act: int = 0
    floor: int = 0


def request(seed: str) -> dict:
    return dict(op="reset", mode="run", character="IRONCLAD", ascension=0, seed=seed,
                obs_format=28, privileged=False, oracle=False, future_content=False, route_summary=True)


class Engines:
    def __init__(self, args, name: str, count: int):
        from sts2env.env import EngineError, Sts2Env
        from sts2env.protocol import TokenKind, parse
        from sts2rl.replay import describe

        self.engine_type = Sts2Env
        self.errors = (EngineError, OSError)
        self.parse = parse
        self.describe = describe
        self.hidden_types = (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE)
        self.dir = args.out / "engines" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.timeout = args.engine_timeout
        self.envs = [None] * count
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.pool = self.stack.enter_context(ThreadPoolExecutor(len(self.envs)))
            self.logs = [self.stack.enter_context((self.dir / f"{i}.log").open("ab", buffering=0))
                         for i in range(len(self.envs))]
            for i in range(len(self.envs)):
                self.replace(i)
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *exc):
        try:
            for env in self.envs:
                if env is not None:
                    env.close()
        finally:
            self.stack.close()

    def replace(self, i: int) -> None:
        old = self.envs[i]
        if old is not None:
            old.close()
        os.environ["ALPHADEFECT_USER_DIR"] = str((self.dir / f"user-{i}").resolve())
        self.envs[i] = self.engine_type(engine="csharp", log=self.logs[i])

    def receive(self, env, command: dict):
        proc = env._proc
        proc.send(command)
        return self.parse(proc.recv())

    def call(self, commands: dict[int, dict]) -> dict:
        futures = {i: self.pool.submit(self.receive, self.envs[i], command) for i, command in commands.items()}
        _, pending = wait(futures.values(), timeout=self.timeout)
        results = {}
        for i, future in futures.items():
            if future in pending:
                process = self.envs[i]._proc.p
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                results[i] = (None, "engine request timeout")
                continue
            try:
                results[i] = (future.result(), None)
            except self.errors as error:
                results[i] = (None, str(error))
        return results

    def project(self, obs, power_ids):
        if obs.header[0] != 28 or obs.num_actions <= 0:
            raise RuntimeError("Expected a live format-28 observation with legal candidates")
        if np.any(obs.tok_priv) or np.isin(obs.tok_ints[:, 0], self.hidden_types).any():
            raise RuntimeError("Unexpected privileged observation")
        row = self.describe(obs, 0, np.zeros(obs.num_actions))
        if len(row["c"]) != obs.num_actions:
            raise RuntimeError("Candidate list does not match the engine")
        return encode(row, power_ids)


def outcome(obs, error: str | None, decisions: int, limit: int) -> tuple[str | None, str | None]:
    if error is not None or obs.stuck:
        return "engine_failed", error or "engine stuck"
    if obs.done:
        if obs.victory:
            return "won", None
        if obs.hp == 0:
            return "lost", None
        return "engine_failed", "unrecognized terminal frame"
    if decisions >= limit:
        return "truncated", "episode decision limit"
    return None, None


def episode(game: Game, result: str, reason: str | None) -> dict:
    return dict(seed=game.seed, outcome=result, reason=reason, decisions=game.decisions, act=game.act, floor=game.floor)


def set_frame(game: Game, obs) -> None:
    if obs is not None:
        game.act, game.floor = obs.act, obs.floor


def reset_games(engines: Engines, seeds: dict[int, str], power_ids, games: list[Game]) -> None:
    for i, (obs, error) in engines.call({i: request(seed) for i, seed in seeds.items()}).items():
        if error is not None or obs.done or obs.stuck:
            raise RuntimeError(f"Engine {i} could not reset at seed {seeds[i]}: {error or 'invalid initial observation'}")
        games[i] = Game(seeds[i], engines.project(obs, power_ids), act=obs.act, floor=obs.floor)


@torch.inference_mode()
def collect(engines, games, model, args, device, counters):
    parts = [[] for _ in games]
    finished, endings = [], []
    model.eval()
    for _ in range(args.rollout_steps // len(games)):
        positions = [game.position for game in games]
        logits, values = model(*policy_batch(positions, device))
        dist = Categorical(logits=logits)
        sampled = dist.sample()
        actions, logps, estimates = sampled.tolist(), dist.log_prob(sampled).tolist(), values.tolist()
        responses = engines.call({i: dict(op="step", action=action) for i, action in enumerate(actions)})
        resets = {}
        for i, (obs, error) in responses.items():
            game = games[i]
            counters["interactions"] += 1
            game.decisions += 1
            status, reason = outcome(obs, error, game.decisions, args.episode_limit)
            set_frame(game, obs)
            if status == "engine_failed":
                # An invalid transition contributes neither a policy sample nor an invented terminal return.
                finished.append((parts[i], positions[i]))
                engines.replace(i)
            else:
                parts[i].append(Decision(positions[i], actions[i], logps[i], estimates[i], float(status == "won")))
                if status in ("won", "lost"):
                    finished.append((parts[i], None))
                else:
                    game.position = engines.project(obs, model.policy.power_ids)
                    if status == "truncated":
                        finished.append((parts[i], game.position))
            if status is not None:
                endings.append(episode(game, status, reason))
                counters[status] += 1
                if status == "won":
                    counters.setdefault("first_win_interaction", counters["interactions"])
                parts[i] = []
                resets[i] = next_seed(args, counters)
        if resets:
            reset_games(engines, resets, model.policy.power_ids, games)
    finished.extend((part, game.position) for part, game in zip(parts, games, strict=True))
    live_endpoints = [pos for part, pos in finished if part and pos is not None]
    bootstraps = []
    for start in range(0, len(live_endpoints), args.minibatch):
        _, predictions = model(*policy_batch(live_endpoints[start:start + args.minibatch], device))
        bootstraps.extend(predictions.tolist())
    values = iter(bootstraps)
    segments = [(part, 0.0 if endpoint is None else next(values)) for part, endpoint in finished if part]
    return segments, endings, len(bootstraps)


def next_seed(args, counters) -> str:
    i = counters["next_seed"]
    if i >= 0x100000:
        raise RuntimeError("Training seed range exhausted")
    counters["next_seed"] += 1
    return f"P{args.seed:04X}{i:05X}"


@torch.inference_mode()
def evaluate(policy, args, device, seeds, name) -> dict:
    policy.eval()
    with Engines(args, "eval", 1) as engines:
        runs = []
        for seed in seeds:
            (obs, error) = engines.call({0: request(seed)})[0]
            game = Game(seed)
            status, reason = outcome(obs, error, 0, args.episode_limit)
            if status is not None:
                status, reason = "engine_failed", reason or "invalid initial observation"
            while status is None:
                position = engines.project(obs, policy.power_ids)
                action = policy(*policy_batch([position], device)).argmax(dim=-1).item()
                obs, error = engines.call({0: dict(op="step", action=action)})[0]
                game.decisions += 1
                status, reason = outcome(obs, error, game.decisions, args.episode_limit)
                set_frame(game, obs)
            if status == "engine_failed":
                engines.replace(0)
            runs.append(episode(game, status, reason))
    stats = Counter(row["outcome"] for row in runs)
    complete = [row for row in runs if row["outcome"] in ("won", "lost")]
    return dict(policy=name, planned=len(seeds), outcomes=dict(stats),
                reached_act2=sum(row["act"] >= 1 for row in runs),
                reached_act3=sum(row["act"] >= 2 for row in runs),
                mean_end_floor=sum(row["floor"] for row in complete) / len(complete) if complete else None, runs=runs)


def atomic_write(path: Path, writer) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    writer(pending)
    pending.replace(path)


def write_json(path: Path, content: dict) -> None:
    atomic_write(path, lambda p: p.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def save_state(args, model, optimizer, manifest, counters, record, device):
    checkpoint = dict(manifest=manifest, model=model.state_dict(), optimizer=optimizer.state_dict(),
                      counters=dict(counters), record=record, torch_rng=torch.get_rng_state())
    if device.type == "cuda":
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state(device)
    atomic_write(args.out / "latest.pt", lambda p: torch.save(checkpoint, p))


def export_policy(path, model, vocab, updates):
    blob = dict(schema=COMBAT_SCHEMA, vocab_sha256=vocab, power_ids=model.policy.power_ids,
                state={k: v.detach().cpu() for k, v in model.policy.state_dict().items()}, ppo_updates=updates)
    atomic_write(path, lambda p: torch.save(blob, p))


def evaluate_update(model, args, device, seeds, vocab, n):
    report = args.out / "updates" / f"eval-{n:08d}.json"
    policies = args.out / "policies"
    policies.mkdir(exist_ok=True)
    snapshot = policies / f"student-{n:08d}.pt"
    if not snapshot.exists():
        export_policy(snapshot, model, vocab, n)
    if not report.exists():
        write_json(report, evaluate(model.policy, args, device, seeds, f"ppo_{n}"))


@contextmanager
def run_lock(out: Path):
    with (out / ".training.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "init", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=114)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rollout-steps", type=int, default=4096)
    parser.add_argument("--updates", type=int, default=10, help="Total completed updates, including resumed work")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--episode-limit", type=int, default=3000)
    parser.add_argument("--engine-timeout", type=float, default=45)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--max-hours", type=float, default=0, help="Wall clock for this invocation; 0 means no time cap")
    parser.add_argument("--eval-runs", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()
    ints = (args.envs, args.threads, args.rollout_steps, args.updates, args.epochs, args.minibatch,
            args.episode_limit, args.eval_runs, args.eval_every)
    floats = (args.engine_timeout, args.learning_rate, args.clip, args.gae_lambda, args.entropy_weight, args.max_hours)
    if (min(ints) < 1 or args.rollout_steps < 2 or args.rollout_steps % args.envs or not 0 <= args.seed <= 0xffff
        or args.eval_runs > 0x100000 or not all(math.isfinite(v) for v in floats)
        or min(args.engine_timeout, args.learning_rate) <= 0 or not 0 < args.clip < 1
        or not 0 <= args.gae_lambda <= 1 or min(args.entropy_weight, args.max_hours) < 0):
        parser.error("Invalid training budget, seed range or PPO hyperparameters")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot find a CUDA or ROCm device")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        train(args)


def train(args) -> None:
    upstream = args.upstream.resolve(strict=True)
    version = (upstream / "engine/game_version.txt").read_text(encoding="utf-8").strip()
    if version != "v0.114.0":
        raise ValueError(f"Expected v0.114.0, found {version}")
    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path[:0] = [str(upstream / "python")]
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    vocab = vocabulary_hash(upstream / "engine/catalog/vocab.txt")
    engine = upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("init_sha256", args.init), ("engine_sha256", engine))}
    eval_seeds = [f"E{args.seed:04X}{i:05X}" for i in range(args.eval_runs)]
    initial = torch.load(args.init, weights_only=True, map_location="cpu")
    reserved = set(initial.get("train_seeds", ())) | set(initial.get("validation_seeds", ()))
    if reserved.intersection(eval_seeds) or any(seed.startswith(f"P{args.seed:04X}") for seed in reserved):
        raise ValueError("Generated seed ranges overlap the initialization data")
    model = ActorCritic(load_policy(args.init, vocab)).to(device)
    if not model.policy.power_ids:
        raise ValueError("PPO requires a v2 combat-feature checkpoint")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k not in {"resume", "max_hours", "updates"}}
    manifest = dict(schema="alphadefect-ppo-v1", version=version, vocab_sha256=vocab, observation_format=28,
                    eval_seeds=eval_seeds, **hashes, config=config)
    latest, history, run_manifest = args.out / "latest.pt", args.out / "updates", args.out / "manifest.json"
    history.mkdir(exist_ok=True)
    counters = Counter()
    if args.resume:
        saved = torch.load(latest, weights_only=True, map_location="cpu")
        if saved["manifest"] != manifest:
            raise ValueError("Resume configuration or input hashes changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        counters.update(saved["counters"])
        counters["abandoned_on_resume"] += counters["active_episodes"]
        if saved["record"]:
            write_json(history / f"{counters['updates']:08d}.json", saved["record"])
    elif latest.exists() or run_manifest.exists():
        raise ValueError("Output already contains a run; use --resume or a new directory")
    else:
        save_state(args, model, optimizer, manifest, counters, None, device)
    if not run_manifest.exists():
        write_json(run_manifest, manifest)

    baseline_path = args.out / "baseline.json"
    if not baseline_path.exists():
        frozen = load_policy(args.init, vocab).to(device)
        write_json(baseline_path, evaluate(frozen, args, device, eval_seeds, "frozen_v2"))
    started = monotonic()
    if counters["updates"] < args.updates:
        games = [Game() for _ in range(args.envs)]
        with Engines(args, "train", args.envs) as engines:
            reset_games(engines, {i: next_seed(args, counters) for i in range(args.envs)}, model.policy.power_ids, games)
            counters["active_episodes"] = args.envs
            while counters["updates"] < args.updates:
                batch_start = monotonic()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                segments, endings, bootstrapped = collect(engines, games, model, args, device, counters)
                collected = monotonic()
                decisions = sum(len(part) for part, _ in segments)
                if decisions < 2:
                    raise RuntimeError("Too few valid environment interactions for a PPO update")
                metrics = update(model, optimizer, segments, device=device, gae_lambda=args.gae_lambda,
                                 epochs=args.epochs, minibatch=args.minibatch, clip=args.clip,
                                 entropy_weight=args.entropy_weight)
                counters["updates"] += 1
                counters["trained_decisions"] += decisions
                n = counters["updates"]
                seconds = dict(collection=collected - batch_start, update=monotonic() - collected)
                record = dict(policy_version=n - 1, update=n, samples=decisions, bootstrapped_segments=bootstrapped,
                              seconds=seconds, counters=dict(counters), endings=endings, **metrics)
                if device.type == "cuda":
                    record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                    record["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                save_state(args, model, optimizer, manifest, counters, record, device)
                write_json(history / f"{n:08d}.json", record)
                print(json.dumps({k: v for k, v in record.items() if k != "endings"}, allow_nan=False), flush=True)
                time_limit = args.max_hours and monotonic() - started >= args.max_hours * 3600
                if n % args.eval_every == 0 or n == args.updates or time_limit:
                    evaluate_update(model, args, device, eval_seeds, vocab, n)
                if time_limit:
                    break
    if counters["updates"]:
        evaluate_update(model, args, device, eval_seeds, vocab, counters["updates"])
    export_policy(args.out / "student.pt", model, vocab, counters["updates"])


if __name__ == "__main__":
    main()
