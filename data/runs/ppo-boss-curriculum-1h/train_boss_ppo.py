"""Train only on fresh student actions at reproducible teacher-sourced Boss entries."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.distributions import Categorical

from scripts.train_alphadefect_ppo import Engines, Start, export_policy, outcome, write_json
from sts2_rl.online_ppo import ActorCritic, Decision, policy_batch, update
from sts2_rl.student import load_policy


TEMPERATURE = 0.7
STEP_LIMIT = 3000


def boss_frame(obs):
    return obs.act == 2 and obs.floor == 48 and obs.in_combat


def public_hash(obs):
    header = obs.header.copy()
    header[12] = header[14] = 0
    digest = sha256()
    for values in (header, obs.tok_ints, obs.tok_feats, obs.cand_ints, obs.cand_feats):
        raw = values.tobytes()
        digest.update(len(raw).to_bytes(4, "little"))
        digest.update(raw)
    return digest.hexdigest()


@torch.no_grad()
def rollout(engines, cases, model, reference, device, deadline, *, training):
    """Each lane completes one episode without changing the behavior policy."""
    replies = engines.call({i: Start(case["seed"]).request() for i, case in enumerate(cases)})
    steps = [0] * len(cases)
    segments = [[] for _ in cases]
    verdicts = [None] * len(cases)
    while replies:
        if deadline is not None and monotonic() >= deadline:
            return None
        commands = {}
        live_boss = {}
        post_boss = {}
        for i, (obs, error) in replies.items():
            case = cases[i]
            status, reason = outcome(obs, error, steps[i], STEP_LIMIT)
            if status is not None:
                if status not in {"won", "lost"} or not segments[i]:
                    raise RuntimeError(f"{case['seed']} decision {steps[i]}: {status}, {reason}")
                verdicts[i] = dict(seed=case["seed"], outcome=status, boss_decisions=len(segments[i]))
                segments[i][-1].reward = float(status == "won")
                continue
            step = steps[i]
            prefix = case["prefix"]
            if step < len(prefix):
                if boss_frame(obs):
                    raise RuntimeError(f"{case['seed']}: reached the Boss before the recorded entry")
                action, globals_, candidates = prefix[step]
                public = engines.describe(obs, 0, np.zeros(obs.num_actions))
                if (public["g"][:9] != globals_ or json.dumps(public["c"], separators=(",", ":")) != candidates
                        or not 0 <= action < obs.num_actions):
                    raise RuntimeError(f"{case['seed']}: recorded teacher prefix differs at decision {step}")
                commands[i] = dict(op="step", action=action)
            else:
                if step == len(prefix) and (not boss_frame(obs) or public_hash(obs) != case["entry_sha256"]):
                    raise RuntimeError(f"{case['seed']}: Boss entry observation differs at decision {step}")
                position = engines.project(obs, model.policy.power_ids)
                if boss_frame(obs):
                    live_boss[i] = position
                else:
                    post_boss[i] = position
            steps[i] += 1
        if live_boss:
            logits, values = model(*policy_batch(list(live_boss.values()), device))
            dist = Categorical(logits=logits / TEMPERATURE)
            actions = dist.sample() if training else logits.argmax(dim=-1)
            log_probs = dist.log_prob(actions)
            for j, (i, position) in enumerate(live_boss.items()):
                action = int(actions[j])
                commands[i] = dict(op="step", action=action)
                segments[i].append(Decision(position, action, float(log_probs[j]), float(values[j]), 0.0))
        if post_boss:
            actions = reference(*policy_batch(list(post_boss.values()), device)).argmax(dim=-1).tolist()
            commands.update((i, dict(op="step", action=action)) for i, action in zip(post_boss, actions, strict=True))
        replies = engines.call(commands)
    return segments, verdicts


def evaluate(engines, cases, model, reference, device, capacity):
    model.eval()
    return [verdict for offset in range(0, len(cases), capacity)
            for verdict in rollout(engines, cases[offset:offset + capacity], model, reference, device, None, training=False)[1]]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "out", "entries", "init"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    if args.envs < 1 or args.seconds < 0 or (args.updates is not None and args.updates < 1) or not (args.seconds or args.updates):
        parser.error("Use positive limits and at least one duration or update cap")
    if args.out.exists():
        parser.error("Output directory already exists; use a fresh path")

    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    sys.path.insert(0, str(args.upstream.resolve(strict=True) / "python"))
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Expected the v0.114.0 engine")
    vocab = sha256((args.upstream / "engine/catalog/vocab.txt").read_bytes()).hexdigest()
    config = json.loads(args.entries.read_text(encoding="utf-8"))
    if config["vocab_sha256"] != vocab or config["init_sha256"] != sha256(args.init.read_bytes()).hexdigest():
        raise ValueError("Vocabulary or initial checkpoint differs from the sampled setup")
    train_cases, eval_cases = config["train"], config["eval"]
    if not train_cases or not eval_cases or len({c["seed"] for c in train_cases + eval_cases}) != len(train_cases + eval_cases):
        raise ValueError("Expected nonempty and disjoint training and evaluation entries")

    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(64241)
    model = ActorCritic(load_policy(args.init, vocab)).to(device).eval()
    reference = load_policy(args.init, vocab).to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    args.out.mkdir(parents=True)
    write_json(args.out / "manifest.json", dict(device=str(device), seconds=args.seconds, updates=args.updates,
              train=[c["seed"] for c in train_cases], eval=[c["seed"] for c in eval_cases],
              temperature=TEMPERATURE, init_sha256=config["init_sha256"], vocab_sha256=vocab,
              entries_sha256=sha256(args.entries.read_bytes()).hexdigest()))
    with Engines(Namespace(out=args.out, engine_timeout=45), "boss", args.envs) as engines:
        baseline = evaluate(engines, eval_cases, model, reference, device, args.envs)
        write_json(args.out / "baseline.json", dict(rows=baseline))
        print("BASELINE", dict(Counter(r["outcome"] for r in baseline)), flush=True)
        start = monotonic()
        deadline = start + args.seconds if args.seconds else None
        completed = 0
        total = Counter()
        while args.updates is None or completed < args.updates:
            if deadline is not None and monotonic() >= deadline:
                break
            model.eval()
            episodes, results = [], []
            for offset in range(0, len(train_cases), args.envs):
                batch = rollout(engines, train_cases[offset:offset + args.envs], model, reference, device, deadline, training=True)
                if batch is None:
                    break
                episodes.extend(batch[0])
                results.extend(batch[1])
            if not episodes or (deadline is not None and monotonic() >= deadline):
                break
            metrics = update(model, optimizer, [(episode, 0.0) for episode in episodes], device=device,
                             gae_lambda=0.95, epochs=3, minibatch=64, clip=0.2, entropy_weight=0.01,
                             reference=reference, reference_kl_weight=0.1, sampling_temperature=TEMPERATURE)
            completed += 1
            counts = Counter(r["outcome"] for r in results)
            total.update(counts)
            if metrics["terminal_rewards"] != counts["won"]:
                raise RuntimeError("Boss wins and positive terminal rewards disagree")
            export_policy(args.out / "student.pt", model, vocab, completed)
            record = dict(update=completed, outcomes=dict(counts), decisions=sum(map(len, episodes)),
                          elapsed_seconds=round(monotonic() - start, 2), **metrics)
            write_json(args.out / f"update-{completed:05d}.json", record)
            print("UPDATE", json.dumps(record), flush=True)
        train_seconds = round(monotonic() - start, 2)
        if not completed:
            raise RuntimeError("No PPO update finished within the allotted duration")
        final = evaluate(engines, eval_cases, model, reference, device, args.envs)
        pairs = [dict(seed=a["seed"], baseline=a["outcome"], trained=b["outcome"])
                 for a, b in zip(baseline, final, strict=True)]
        report = dict(updates=completed, training_seconds=train_seconds, training_outcomes=dict(total),
                      baseline_wins=sum(p["baseline"] == "won" for p in pairs),
                      trained_wins=sum(p["trained"] == "won" for p in pairs),
                      gained=sum(p["baseline"] == "lost" and p["trained"] == "won" for p in pairs),
                      lost=sum(p["baseline"] == "won" and p["trained"] == "lost" for p in pairs),
                      evaluation_pairs=pairs, evaluation_scope="small_teacher_entry_development_split")
        write_json(args.out / "summary.json", report)
        print("SUMMARY", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
