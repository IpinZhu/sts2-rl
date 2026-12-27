"""Train the v2 student online in the AlphaDefect v0.114.0 headless game."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, sleep

import numpy as np
import torch
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sts2_rl.online_ppo import ActorCritic, Decision, policy_batch, update
from sts2_rl.student import COMBAT_SCHEMA, DEFAULT_WIDTHS, Position, encode, load_policy, vocabulary_hash


@dataclass
class Game:
    seed: str = ""
    position: Position | None = None
    decisions: int = 0
    act: int = 0
    floor: int = 0
    source_seed: str | None = None
    in_combat: bool = False


@dataclass(frozen=True)
class Start:
    seed: str
    source: dict | None = None

    def request(self) -> dict:
        command = request(self.seed)
        if self.source is not None:
            command["act_start"] = self.source["act_start"]
        return command

    def initial_game(self, obs) -> Game:
        act = self.source["act_start"]["Act"] if self.source is not None else 0
        if obs.act != act:
            raise RuntimeError(f"Expected Act {act + 1} for seed {self.seed}, received Act {obs.act + 1}")
        return Game(self.seed, act=obs.act, floor=obs.floor,
                    source_seed=self.source["source_seed"] if self.source is not None else None,
                    in_combat=bool(obs.in_combat))


def load_starts(path: Path | None, vocab: str, split: str) -> tuple[list[dict], str | None]:
    if path is None:
        return [], None
    raw = path.read_bytes()
    data = json.loads(raw)
    expected = dict(schema="alphadefect-act-start-v1", version="v0.114.0", character="IRONCLAD",
                    ascension=0, vocab_sha256=vocab, split=split)
    if not isinstance(data, dict) or any(data.get(k) != val for k, val in expected.items()):
        raise ValueError(f"Incompatible act-start file: {path}")
    records = data.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"No act starts in {path}")
    seeds = set()
    for record in records:
        seed = record.get("source_seed") if isinstance(record, dict) else None
        if not isinstance(seed, str) or not seed or seed in seeds:
            raise ValueError(f"Missing or duplicate act-start source seed in {path}")
        snapshot = record.get("act_start")
        if (not isinstance(snapshot, dict) or snapshot.get("Act") not in (1, 2)
            or not all(isinstance(snapshot.get(k), str) and snapshot[k] for k in ("Player", "History", "Events"))):
            raise ValueError(f"Invalid act-start snapshot for {seed} in {path}")
        seeds.add(seed)
    return records, hashlib.sha256(raw).hexdigest()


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
    return dict(seed=game.seed, outcome=result, reason=reason, decisions=game.decisions, act=game.act, floor=game.floor,
                start_source_seed=game.source_seed)


def set_frame(game: Game, obs) -> None:
    if obs is not None:
        game.act, game.floor = obs.act, obs.floor
        game.in_combat = bool(obs.in_combat)


def reset_games(engines: Engines, starts: dict[int, Start], power_ids, games: list[Game]) -> None:
    for i, (obs, error) in engines.call({i: start.request() for i, start in starts.items()}).items():
        start = starts[i]
        if error is not None or obs.done or obs.stuck:
            raise RuntimeError(f"Engine {i} could not reset at seed {start.seed}: {error or 'invalid initial observation'}")
        games[i] = start.initial_game(obs)
        games[i].position = engines.project(obs, power_ids)


@torch.inference_mode()
def collect(engines, games, model, args, device, counters, starts):
    parts = [[] for _ in games]
    finished, endings = [], []
    model.eval()
    for _ in range(args.rollout_steps // len(games)):
        positions = [game.position for game in games]
        logits, values = model(*policy_batch(positions, device))
        dist = Categorical(logits=logits / args.sampling_temperature)
        sampled = dist.sample()
        actions, logps, estimates = sampled.tolist(), dist.log_prob(sampled).tolist(), values.tolist()
        responses = engines.call({i: dict(op="step", action=action) for i, action in enumerate(actions)})
        resets = {}
        for i, (obs, error) in responses.items():
            game = games[i]
            in_combat = game.in_combat  # label the decision before its action, not the resulting frame
            counters["interactions"] += 1
            game.decisions += 1
            status, reason = outcome(obs, error, game.decisions, args.episode_limit)
            set_frame(game, obs)
            if status == "engine_failed":
                # An invalid transition contributes neither a policy sample nor an invented terminal return.
                finished.append((parts[i], positions[i]))
                engines.replace(i)
            else:
                parts[i].append(Decision(positions[i], actions[i], logps[i], estimates[i], float(status == "won"), in_combat))
                if getattr(args, "train_act_start_every", None) and game.source_seed is not None:
                    counters["trained_act_start_decisions"] += 1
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
                resets[i] = next_start(args, counters, starts)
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


def next_start(args, counters, starts: list[dict]) -> Start:
    i = counters["next_seed"]
    if i >= 0x100000:
        raise RuntimeError("Training seed range exhausted")
    counters["next_seed"] += 1
    every = getattr(args, "train_act_start_every", None) or 1
    count = getattr(args, "train_act_start_count", None) or 1
    group, offset = divmod(i, every)
    first_snapshot = every - count
    source = None
    if starts and offset >= first_snapshot:
        source = starts[(group * count + offset - first_snapshot) % len(starts)]
    return Start(f"P{args.seed:04X}{i:05X}", source)


@torch.inference_mode()
def evaluate(policy, args, device, starts: list[Start], name, *, early_policy=None) -> dict:
    policy.eval()
    if early_policy is not None:
        early_policy.eval()
    with Engines(args, "eval", 1) as engines:
        runs = []
        for start in starts:
            (obs, error) = engines.call({0: start.request()})[0]
            status, reason = outcome(obs, error, 0, args.episode_limit)
            if status is not None:
                status, reason = "engine_failed", reason or "invalid initial observation"
                game = Game(start.seed, source_seed=start.source["source_seed"] if start.source else None)
            else:
                game = start.initial_game(obs)
            while status is None:
                active_policy = early_policy if early_policy is not None and obs.act < 2 else policy
                position = engines.project(obs, active_policy.power_ids)
                action = active_policy(*policy_batch([position], device)).argmax(dim=-1).item()
                obs, error = engines.call({0: dict(op="step", action=action)})[0]
                game.decisions += 1
                status, reason = outcome(obs, error, game.decisions, args.episode_limit)
                set_frame(game, obs)
            if status == "engine_failed":
                engines.replace(0)
            runs.append(episode(game, status, reason))
    stats = Counter(row["outcome"] for row in runs)
    complete = [row for row in runs if row["outcome"] in ("won", "lost")]
    return dict(policy=name, planned=len(starts), outcomes=dict(stats),
                reached_act2=sum(row["act"] >= 1 for row in runs),
                reached_act3=sum(row["act"] >= 2 for row in runs),
                mean_end_floor=sum(row["floor"] for row in complete) / len(complete) if complete else None, runs=runs)


def atomic_write(path: Path, writer) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    writer(pending)
    # Windows readers without FILE_SHARE_DELETE can briefly block replacement.
    # Keep the previous snapshot intact and never repeat the serialization.
    for attempt in range(8):
        try:
            pending.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            sleep(0.01 * 2**attempt)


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
                widths=model.policy.widths,
                state={k: v.detach().cpu() for k, v in model.policy.state_dict().items()}, ppo_updates=updates)
    atomic_write(path, lambda p: torch.save(blob, p))


def evaluate_update(model, args, device, eval_groups, vocab, n, *, early_policy=None):
    policies = args.out / "policies"
    policies.mkdir(exist_ok=True)
    snapshot = policies / f"student-{n:08d}.pt"
    if not snapshot.exists():
        export_policy(snapshot, model, vocab, n)
    for suffix, starts in eval_groups.items():
        report = args.out / "updates" / f"eval{suffix}-{n:08d}.json"
        if not report.exists():
            write_json(report, evaluate(model.policy, args, device, starts, f"ppo_{n}",
                                        early_policy=early_policy))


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
    parser.add_argument("--value-init", type=Path, help="Optional pretrained value head for the initial policy")
    parser.add_argument("--train-act-starts", type=Path, help="Optional act-start snapshot pool for training")
    parser.add_argument("--train-act-start-every", type=int,
                        help="Start every Nth training episode from the pool (default with a pool: every episode)")
    parser.add_argument("--train-act-start-count", type=int,
                        help="Use this many snapshots at the end of each N-episode group (default: 1)")
    parser.add_argument("--eval-act-starts", type=Path, help="Independent act-start snapshot pool for additional evaluation")
    parser.add_argument("--act3-specialist", action="store_true",
                        help="Train from Act 3 starts and use the frozen initial policy in Acts 1 and 2 during evaluation")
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
    parser.add_argument("--strategic-gae-lambda", type=float,
                        help="Compute noncombat GAE on the compressed strategic timeline; omitted keeps ordinary GAE")
    parser.add_argument("--separate-advantage-normalization", action="store_true",
                        help="Normalize combat and noncombat advantages separately")
    parser.add_argument("--teacher-replay", type=Path, help="Completed public teacher-guidance training corpus")
    parser.add_argument("--teacher-weight", type=float, help="Auxiliary teacher replay cross-entropy weight")
    parser.add_argument("--teacher-weight-end", type=float, help="Final weight after linear decay")
    parser.add_argument("--teacher-decay-updates", type=int, help="Fixed decay horizon (independent of resume target)")
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--sampling-temperature", type=float, default=1.0,
                        help="Temperature for sampling, the stored log-probs and the PPO ratio; 1.0 keeps the original behavior")
    parser.add_argument("--advantage-min-std", type=float, default=0.0,
                        help="Floor for the advantage standard deviation before normalization; 0 disables the floor")
    parser.add_argument("--reference-kl-weight", type=float,
                        help="Weight for KL from the frozen initial policy; 0 only logs the divergence")
    parser.add_argument("--max-hours", type=float, default=0, help="Wall clock for this invocation; 0 means no time cap")
    parser.add_argument("--eval-runs", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()
    if args.train_act_start_every is not None and (args.train_act_starts is None or args.train_act_start_every < 1):
        parser.error("--train-act-start-every requires a snapshot pool and a positive interval")
    if args.train_act_start_count is not None and (args.train_act_start_every is None
        or not 1 <= args.train_act_start_count <= args.train_act_start_every):
        parser.error("--train-act-start-count must be between 1 and --train-act-start-every")
    if args.reference_kl_weight is not None and (not math.isfinite(args.reference_kl_weight) or args.reference_kl_weight < 0):
        parser.error("--reference-kl-weight must be finite and nonnegative")
    ints = (args.envs, args.threads, args.rollout_steps, args.updates, args.epochs, args.minibatch,
            args.episode_limit, args.eval_runs, args.eval_every)
    floats = (args.engine_timeout, args.learning_rate, args.clip, args.gae_lambda, args.entropy_weight, args.max_hours)
    if (min(ints) < 1 or args.rollout_steps < 2 or args.rollout_steps % args.envs or not 0 <= args.seed <= 0xffff
        or args.eval_runs > 0x100000 or not all(math.isfinite(v) for v in floats)
        or min(args.engine_timeout, args.learning_rate) <= 0 or not 0 < args.clip < 1
        or not 0 <= args.gae_lambda <= 1 or min(args.entropy_weight, args.max_hours) < 0):
        parser.error("Invalid training budget, seed range or PPO hyperparameters")
    if not math.isfinite(args.sampling_temperature) or args.sampling_temperature <= 0:
        parser.error("--sampling-temperature must be finite and positive")
    if not math.isfinite(args.advantage_min_std) or args.advantage_min_std < 0:
        parser.error("--advantage-min-std must be finite and nonnegative")
    if args.strategic_gae_lambda is not None and not 0 <= args.strategic_gae_lambda <= 1:
        parser.error("--strategic-gae-lambda must be between 0 and 1")
    if (args.teacher_replay is None) != (args.teacher_weight is None):
        parser.error("--teacher-replay and --teacher-weight must be supplied together")
    if (args.teacher_weight_end is None) != (args.teacher_decay_updates is None):
        parser.error("Supply both --teacher-weight-end and --teacher-decay-updates")
    if args.teacher_weight is not None and (not math.isfinite(args.teacher_weight) or args.teacher_weight < 0):
        parser.error("--teacher-weight must be finite and nonnegative")
    if args.teacher_weight_end is not None and (args.teacher_weight is None or not math.isfinite(args.teacher_weight_end)
        or not 0 <= args.teacher_weight_end <= args.teacher_weight or args.teacher_decay_updates < 2):
        parser.error("Use a nonincreasing teacher weight and decay horizon of at least two updates")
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
    policy = load_policy(args.init, vocab)
    if not policy.power_ids:
        raise ValueError("PPO requires a v2 combat-feature checkpoint")
    engine = upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("init_sha256", args.init), ("engine_sha256", engine))}
    eval_seeds = [f"E{args.seed:04X}{i:05X}" for i in range(args.eval_runs)]
    train_starts, train_pool_hash = load_starts(args.train_act_starts, vocab, "train")
    eval_starts, eval_pool_hash = load_starts(args.eval_act_starts, vocab, "eval")
    if args.act3_specialist and (
        not train_starts or not eval_starts
        or (args.train_act_start_count or 1) != (args.train_act_start_every or 1)
        or any(row["act_start"]["Act"] != 2 for row in train_starts + eval_starts)
    ):
        raise ValueError("--act3-specialist requires Act 3 snapshots for every training start and the act-start evaluation")
    full_eval = [Start(seed) for seed in eval_seeds]
    eval_groups = {"": full_eval}
    if eval_starts:
        eval_groups["-act-start"] = [Start(f"L{args.seed:04X}{i:05X}", eval_starts[i % len(eval_starts)])
                                     for i in range(args.eval_runs)]
    initial = torch.load(args.init, weights_only=True, map_location="cpu")
    reserved = set(initial.get("train_seeds", ())) | set(initial.get("validation_seeds", ()))
    teacher_replay = None
    if args.teacher_replay is not None:
        from sts2_rl.teacher_replay import load_teacher_replay

        teacher_replay, replay_hash, replay_seeds = load_teacher_replay(
            args.teacher_replay.resolve(strict=True), vocab, hashes["engine_sha256"], policy.power_ids)
        hashes["teacher_replay_sha256"] = replay_hash
        reserved.update(replay_seeds)
    train_sources = {row["source_seed"] for row in train_starts}
    eval_sources = {row["source_seed"] for row in eval_starts}
    if eval_sources & (reserved | train_sources):
        raise ValueError("Evaluation snapshot sources overlap the training or initialization data")
    evaluation_seeds = {start.seed for starts in eval_groups.values() for start in starts}
    used_sources = reserved | train_sources | eval_sources
    if used_sources & evaluation_seeds or any(seed.startswith(f"P{args.seed:04X}") for seed in used_sources):
        raise ValueError("Generated seed ranges overlap the initialization data")
    model = ActorCritic(policy).to(device)
    reference = None
    frozen = None
    if args.reference_kl_weight is not None or args.act3_specialist:
        frozen = load_policy(args.init, vocab).to(device).requires_grad_(False)
        if args.reference_kl_weight is not None:
            reference = frozen
    early_policy = frozen if args.act3_specialist else None
    if args.value_init is not None:
        raw = args.value_init.read_bytes()
        value_init = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (value_init.get("schema") != "alphadefect-value-init-v1"
            or value_init.get("policy_sha256") != hashes["init_sha256"]
            or value_init.get("vocab_sha256") != vocab):
            raise ValueError("Value initialization does not match the policy checkpoint or vocabulary")
        model.value.load_state_dict(value_init["state"])
        if any(not torch.isfinite(param).all() for param in model.value.parameters()):
            raise ValueError("Value initialization contains non-finite parameters")
        hashes["value_init_sha256"] = hashlib.sha256(raw).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    ephemeral = {"resume", "max_hours", "updates", "train_act_starts", "eval_act_starts"}
    if args.value_init is None:
        ephemeral.add("value_init")
    if args.train_act_start_every is None:
        ephemeral.add("train_act_start_every")
    if args.train_act_start_count is None:
        ephemeral.add("train_act_start_count")
    if args.reference_kl_weight is None:
        ephemeral.add("reference_kl_weight")
    if not args.act3_specialist:
        ephemeral.add("act3_specialist")
    if args.strategic_gae_lambda is None:
        ephemeral.add("strategic_gae_lambda")
    if not args.separate_advantage_normalization:
        ephemeral.add("separate_advantage_normalization")
    for name in ("teacher_replay", "teacher_weight", "teacher_weight_end", "teacher_decay_updates"):
        if getattr(args, name) is None:
            ephemeral.add(name)
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k not in ephemeral}
    manifest = dict(schema="alphadefect-ppo-v1", version=version, vocab_sha256=vocab, observation_format=28,
                    eval_seeds=eval_seeds, **hashes, config=config)
    if policy.widths != DEFAULT_WIDTHS:
        manifest["policy_widths"] = list(policy.widths)
        manifest["policy_parameter_count"] = sum(p.numel() for p in policy.parameters())
    if train_pool_hash or eval_pool_hash:
        manifest["act_starts"] = dict(train_sha256=train_pool_hash, eval_sha256=eval_pool_hash,
                                     train_sources=sorted(train_sources), eval_sources=sorted(eval_sources),
                                     eval_seeds=[start.seed for start in eval_groups.get("-act-start", [])])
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

    for suffix, starts in eval_groups.items():
        baseline_path = args.out / f"baseline{suffix}.json"
        if not baseline_path.exists():
            if frozen is None:
                frozen = load_policy(args.init, vocab).to(device)
            name = "frozen_v2" if frozen.widths == DEFAULT_WIDTHS else "frozen_init"
            write_json(baseline_path, evaluate(frozen, args, device, starts, name))
    started = monotonic()
    if counters["updates"] < args.updates:
        games = [Game() for _ in range(args.envs)]
        with Engines(args, "train", args.envs) as engines:
            reset_games(engines, {i: next_start(args, counters, train_starts) for i in range(args.envs)}, model.policy.power_ids, games)
            counters["active_episodes"] = args.envs
            while counters["updates"] < args.updates:
                batch_start = monotonic()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                segments, endings, bootstrapped = collect(engines, games, model, args, device, counters, train_starts)
                collected = monotonic()
                decisions = sum(len(part) for part, _ in segments)
                if decisions < 2:
                    raise RuntimeError("Too few valid environment interactions for a PPO update")
                teacher_weight = args.teacher_weight or 0.0
                if args.teacher_weight_end is not None:
                    progress = min(1.0, counters["updates"] / (args.teacher_decay_updates - 1))
                    teacher_weight += progress * (args.teacher_weight_end - teacher_weight)
                metrics = update(model, optimizer, segments, device=device, gae_lambda=args.gae_lambda,
                                 epochs=args.epochs, minibatch=args.minibatch, clip=args.clip,
                                 entropy_weight=args.entropy_weight, reference=reference,
                                 reference_kl_weight=args.reference_kl_weight or 0.0,
                                 sampling_temperature=args.sampling_temperature,
                                 advantage_min_std=args.advantage_min_std,
                                 strategic_gae_lambda=args.strategic_gae_lambda,
                                 separate_advantage_normalization=args.separate_advantage_normalization,
                                 teacher_replay=teacher_replay, teacher_weight=teacher_weight)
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
                    evaluate_update(model, args, device, eval_groups, vocab, n, early_policy=early_policy)
                if time_limit:
                    break
    if counters["updates"]:
        evaluate_update(model, args, device, eval_groups, vocab, counters["updates"], early_policy=early_policy)
    export_policy(args.out / "student.pt", model, vocab, counters["updates"])


if __name__ == "__main__":
    main()
