"""Six-hour NoSL experiment for the Acts 1–2 card-reward picker."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import count, islice
import json
from math import comb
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
from train_boss_ppo import TEMPERATURE, boss_frame, public_hash


CHECKPOINTS = {
    "frozen": ("student-00000016.pt", "eab242cf635c5aa18cab8276b67aae9b33153da7f35e625b1019fee2a620598a"),
    "act3": ("student-00001536.pt", "cac90850797de69f0d89e5d460e0c6e6db49d75f41ccc79109de31e2fc6c2242"),
    "teacher_warm": ("reward-teacher-warm.pt", "c36bc2f2bc166293411c8b718c4a3ab11a5be9834ebe16e6fad5b3774dd5360a"),
}
ARMS = ("baseline", "teacher_warm", "ppo")
VARIANTS = {
    "reference": (0.05, 0.2),
    "no-adv-floor": (0.0, 0.2),
    "lower-kl": (0.05, 0.1),
}
NORMAL = {"won", "lost"}
VERSION = "v0.114.0"


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def card_choice(row, labels):
    from sts2env.protocol import ActionKind

    return len(row["c"]) > 1 and all(
        c[0] == ActionKind.PICK_CARD_REWARD or (c[0] == ActionKind.CARD_REWARD_ALT and labels[c[3]] == "ALT:SKIP")
        for c in row["c"]
    )


@torch.no_grad()
def rollout(engines, seeds, frozen, specialist, reward, labels, device, deadline, step_limit, *,
            training=False, replay_action=None, act2_reward=None, act2_rule=None, combat_expert=None):
    from sts2env.protocol import ActionKind, DecisionKind

    if act2_rule is not None:
        if act2_reward is not None:
            raise ValueError("Supply one Act 2 override")
        act2_reward = act2_rule
    if training and (replay_action is not None or act2_reward is not None or combat_expert is not None):
        raise ValueError("Action or policy overrides are only supported during replay")
    replies = engines.call({i: Start(seed).request() for i, seed in enumerate(seeds)})
    steps = [0] * len(seeds)
    opened = [False] * len(seeds)
    entries = [None] * len(seeds)
    decisions = [[] for _ in seeds]
    reward_decisions = [0] * len(seeds)
    results = [None] * len(seeds)
    while replies:
        if deadline is not None and monotonic() >= deadline:
            return None
        commands = {}
        by_policy = defaultdict(list)
        reward_rows = {}
        picker_rows = {}
        for i, (obs, error) in replies.items():
            status, reason = outcome(obs, error, steps[i], step_limit)
            route = combat_expert.observe(engines, i, obs, status, steps[i]) if combat_expert is not None else None
            if status is not None:
                if status in NORMAL and decisions[i]:
                    decisions[i][-1].reward = float(status == "won")
                if status not in NORMAL:
                    decisions[i].clear()
                results[i] = dict(seed=seeds[i], outcome=status, reason=reason,
                                  act=obs.act if obs is not None else None,
                                  floor=obs.floor if obs is not None else None,
                                  boss_entry=entries[i], reward_decisions=reward_decisions[i],
                                  total_decisions=steps[i])
                if status == "engine_failed":
                    engines.replace(i)
                continue
            if route == "stop":
                continue
            position = engines.project(obs, frozen.power_ids)
            if route == "expert":
                policy = combat_expert
            elif boss_frame(obs):
                if entries[i] is None:
                    public = engines.describe(obs, 0, np.zeros(obs.num_actions))
                    entries[i] = dict(hp=obs.hp, max_hp=obs.max_hp, potions=len(public["pot"]), sha256=public_hash(obs))
                policy = specialist
            elif obs.act < 2:
                policy = frozen
                picker = act2_reward if obs.act == 1 and act2_reward is not None else reward
                if obs.decision == DecisionKind.REWARDS:
                    reward_rows[i] = engines.describe(obs, 0, np.zeros(obs.num_actions))
                if picker is not None and opened[i] and obs.decision == DecisionKind.CARD_REWARD:
                    row = engines.describe(obs, 0, np.zeros(obs.num_actions))
                    if card_choice(row, labels):
                        policy = picker
                        reward_decisions[i] += 1
                        if policy is act2_rule:
                            picker_rows[i] = row
            else:
                policy = specialist
            opened[i] = False
            by_policy[policy].append((i, position))
            steps[i] += 1
        for policy, lanes in by_policy.items():
            batch = policy_batch([p for _, p in lanes], device)
            if training and policy is reward:
                logits, values = reward(*batch)
                distribution = Categorical(logits=logits / TEMPERATURE)
                actions = distribution.sample()
                for (i, pos), action, logp, value in zip(lanes, actions.tolist(), distribution.log_prob(actions).tolist(),
                                                         values.tolist(), strict=True):
                    decisions[i].append(Decision(pos, action, logp, value, 0.))
            elif policy is combat_expert:
                actions = combat_expert.choose(batch, lanes)
            elif policy is act2_rule:
                indices = [i for i, _ in lanes]
                scores = act2_rule(batch, indices, [picker_rows[i] for i in indices])
                actions = scores.argmax(dim=-1)
            else:
                logits = policy(*batch)
                actions = logits.argmax(dim=-1)
            for (i, _), action in zip(lanes, actions.tolist(), strict=True):
                if replay_action is not None:
                    action = replay_action(i, steps[i] - 1, replies[i][0], action,
                                           policy is reward or policy is act2_reward)
                commands[i] = dict(op="step", action=action)
                if i in reward_rows:
                    kind, target = reward_rows[i]["c"][action][:2]
                    opened[i] = (kind == ActionKind.TAKE_REWARD and target is not None
                                 and labels[target[1]] == "REWARD:CardReward")
        replies = engines.call(commands)
    return decisions, results


def train(args, engines, models, labels, vocab, start):
    frozen, specialist, reference = models
    device = args.device
    model = ActorCritic(load_policy(args.package / CHECKPOINTS["teacher_warm"][0], vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    advantage_floor, reference_kl = VARIANTS[args.variant]
    deadline = start + args.train_seconds if args.train_seconds else None
    seeds = (f"L2F7{i:05X}" for i in count())
    total = Counter()
    completed = 0
    dest = args.out / "picker.pt"
    with (args.out / "updates.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        while args.updates is None or completed < args.updates:
            model.eval()
            segments, rows = [], []
            for _ in range(2):
                group = list(islice(seeds, args.envs))
                batch = rollout(engines, group, frozen, specialist, model, labels,
                                device, deadline, args.step_limit, training=True)
                if batch is None:
                    break
                segments.extend((decisions, 0.) for decisions in batch[0] if decisions)
                rows.extend(batch[1])
            if deadline is not None and monotonic() >= deadline:
                break
            total.update(row["outcome"] for row in rows)
            if not segments:
                raise RuntimeError(f"No usable on-policy picker trajectories: {rows}")
            metrics = update(model, optimizer, segments, device=device, gae_lambda=1.,
                             epochs=3, minibatch=64, clip=0.2, entropy_weight=0.01,
                             reference=reference, reference_kl_weight=reference_kl,
                             sampling_temperature=TEMPERATURE, advantage_min_std=advantage_floor)
            if metrics["terminal_rewards"] != sum(
                row["outcome"] == "won" and row["reward_decisions"] > 0 for row in rows
            ):
                raise RuntimeError("Positive rewards do not match the eligible on-policy wins")
            completed += 1
            record = dict(update=completed, elapsed_seconds=round(monotonic() - start, 2),
                          outcomes=dict(total), **metrics)
            record["incomplete"] = [row for row in rows if row["outcome"] not in NORMAL]
            print(json.dumps(record, allow_nan=False), file=log)
            if completed == 1 or completed % 25 == 0:
                export_policy(dest, model, vocab, completed)
                print("UPDATE", json.dumps(record), flush=True)
    if not completed:
        raise RuntimeError("No completed PPO updates")
    export_policy(dest, model, vocab, completed)
    write_json(args.out / "train-summary.json", dict(
        updates=completed, outcomes=dict(total), elapsed_seconds=round(monotonic() - start, 2),
        checkpoint_sha256=checksum(dest),
    ))
    return model.policy.eval()


def paired(rows, metric, planned):
    gained = lost = complete = 0
    for left, right in rows:
        if left["seed"] != right["seed"]:
            raise RuntimeError("Mismatched paired seed")
        if left["outcome"] not in NORMAL or right["outcome"] not in NORMAL:
            continue
        complete += 1
        a, b = metric(left), metric(right)
        gained += b and not a
        lost += a and not b
    discordant = gained + lost
    unknown = planned - complete
    p = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(gained, lost) + 1)) / (1 << discordant))
    delta = gained - lost
    return dict(
        complete_pairs=complete, unknown_pairs=unknown, gained=gained, lost=lost,
        delta_pp=100 * delta / complete if complete else None,
        planned_delta_bounds_pp=[100 * (delta - unknown) / planned, 100 * (delta + unknown) / planned],
        exact_p_two_sided=p if complete else None,
    )


def evaluate(args, engines, models, ppo, labels, start):
    frozen, specialist, warm = models
    deadline = start + args.total_seconds if args.total_seconds else None
    seeds = [f"X2F7{i:05X}" for i in range(args.eval_count)]
    paths = args.out / "batches"
    paths.mkdir()
    policies = dict(zip(ARMS, (None, warm, ppo), strict=True))
    if args.variant != "reference":
        policies = {"ppo": ppo}
    rows = {arm: [] for arm in policies}
    attempted = 0
    for offset in range(0, len(seeds), args.envs):
        group = seeds[offset:offset + args.envs]
        batch = {}
        for arm, picker in policies.items():
            result = rollout(engines, group, frozen, specialist, picker, labels,
                             args.device, deadline, args.step_limit)
            if result is None:
                break
            batch[arm] = result[1]
        if len(batch) != len(policies):
            break
        write_json(paths / f"{offset:04d}.json", batch)
        for arm, results in batch.items():
            rows[arm].extend(results)
        attempted += len(group)
        if attempted % 64 == 0:
            print(f"EVAL {attempted}/{len(seeds)} seeds ({args.variant})", flush=True)

    comparisons = {}
    if args.variant == "reference":
        for a, b in (("teacher_warm", "ppo"), ("baseline", "teacher_warm"), ("baseline", "ppo")):
            comparisons[f"{b}_minus_{a}"] = compare_pairs(zip(rows[a], rows[b], strict=True), len(seeds))
    arms = {
        arm: dict(outcomes=dict(Counter(row["outcome"] for row in results)),
                  boss_entries=sum(row["boss_entry"] is not None for row in results))
        for arm, results in rows.items()
    }
    primary = "ppo_minus_teacher_warm.wins" if args.variant == "reference" else "ppo_minus_reference.wins"
    summary = dict(planned=len(seeds), attempted=attempted, variant=args.variant,
                   evaluation_finished=attempted == len(seeds),
                   primary=primary, arms=arms, comparisons=comparisons,
                   elapsed_seconds=round(monotonic() - start, 2))
    write_json(args.out / "summary.json", summary)
    print("SUMMARY", json.dumps(summary), flush=True)


def compare_pairs(rows, planned):
    rows = list(rows)
    return {
        "wins": paired(rows, lambda row: row["outcome"] == "won", planned),
        "boss_entries": paired(rows, lambda row: row["boss_entry"] is not None, planned),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--train-seconds", type=int, default=16200)
    parser.add_argument("--total-seconds", type=int, default=21600)
    parser.add_argument("--eval-count", type=int, default=1024)
    parser.add_argument("--step-limit", type=int, default=6000)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--variant", choices=VARIANTS, default="reference")
    args = parser.parse_args()
    if (
        min(args.envs, args.eval_count, args.step_limit) < 1
        or not (args.train_seconds or args.updates)
        or min(args.train_seconds, args.total_seconds) < 0
        or (args.total_seconds and args.train_seconds >= args.total_seconds)
        or (args.updates is not None and args.updates < 1)
    ):
        parser.error("Invalid run budget")
    start = monotonic()
    args.package = Path(__file__).resolve().parent
    engine_root = args.upstream.resolve(strict=True)
    if (engine_root / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != VERSION:
        raise ValueError(f"Expected {VERSION}")
    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    sys.path.insert(0, str(engine_root / "python"))
    vocab_path = engine_root / "engine/catalog/vocab.txt"
    vocab = checksum(vocab_path)
    labels = list(dict.fromkeys(line for line in vocab_path.read_text(encoding="utf-8-sig").splitlines() if line))
    torch.set_num_threads(1)
    torch.manual_seed(261129)
    args.device = torch.device(args.device)
    models = []
    for name, (filename, expected) in CHECKPOINTS.items():
        path = args.package / filename
        if checksum(path) != expected:
            raise ValueError(f"Frozen checkpoint differs: {name}")
        models.append(load_policy(path, vocab).to(args.device).eval())
    if any(model.power_ids != models[0].power_ids for model in models):
        raise ValueError("Checkpoint power vocabularies differ")
    args.out.mkdir(parents=True)
    advantage_floor, reference_kl = VARIANTS[args.variant]
    write_json(args.out / "manifest.json", dict(
        game_version=VERSION, checkpoints={name: digest for name, (_, digest) in CHECKPOINTS.items()},
        vocab_sha256=vocab, device=str(args.device), torch_version=str(torch.__version__),
        engine_sha256=checksum(engine_root / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
        envs=args.envs, decision_limit=args.step_limit, eval_prefix="X2F7", train_prefix="L2F7",
        train_seconds=args.train_seconds, total_seconds=args.total_seconds, eval_count=args.eval_count,
        updates=args.updates, variant=args.variant, sampling_temperature=TEMPERATURE,
        advantage_floor=advantage_floor, learning_rate=1e-5, reference_kl_weight=reference_kl,
        evaluation="greedy", training_reward="whole-run win",
    ))
    print("TRAIN", flush=True)
    args.engine_timeout = 45
    with Engines(args, "train", args.envs) as engines:
        ppo = train(args, engines, models, labels, vocab, start)
    print("EVALUATE", flush=True)
    with Engines(args, "eval", args.envs) as engines:
        evaluate(args, engines, models, ppo, labels, start)


if __name__ == "__main__":
    main()


