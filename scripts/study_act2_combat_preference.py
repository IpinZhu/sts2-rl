"""Learn Act 2 combat action preferences from paired single-action replays."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy, softplus

from picker import CHECKPOINTS, Engines, NORMAL, checksum, compare_pairs, load_policy, paired, public_hash, rollout
from preference_picker import append_decision, bare_observation, check_hash, prepare_engine, read
from scripts.train_alphadefect_ppo import atomic_write, run_lock, write_json
from sts2_rl.online_ppo import policy_batch, reference_kl
from sts2_rl.student import encode


TRAIN_PREFIX, EVAL_PREFIX = "CW1T", "CW1E"
FIRST_FLOOR, LAST_FLOOR = 18, 25
HP_MARGIN = 4
LR, KL_WEIGHT, UPDATES = 1e-4, 1.0, 64
VARIANTS = {
    "pairwise": {},
    "strong-kl": {"kl_weight": 3.0},
    "short-fit": {"updates": 16},
    "large-hp-margin": {"hp_margin": 8},
    "full-network": {"train_backbone": True},
    "preferred-bc": {"objective": "bc"},
}
CONFIRM_ARMS = ("full-network", "large-hp-margin", "strong-kl")


def alternative_card(row, action, play_card):
    """Use displayed intent and card stats to choose one alternative to replay."""
    intent = [e["it"][:2] for e in row["en"] if e["al"]]
    if not any(damage > 0 and hits >= 2 for damage, hits in intent):
        return None
    if sum(damage * hits for damage, hits in intent) <= row["pl"]["b"]:
        return None
    hand = {(card[0], card[1]): card for card in row["hand"]}
    cards = {}
    for i, (kind, item, *_) in enumerate(row["c"]):
        if kind == play_card and item is not None:
            card = hand.get((item[1], item[3]))
            if card is not None:
                cards[i] = card
    if not cards:
        return None
    defend = max(cards, key=lambda i: cards[i][5])
    if cards[defend][5] <= 0:
        return None
    if action not in cards or cards[action][5] < cards[defend][5]:
        return defend
    attack = max(cards, key=lambda i: cards[i][4])
    return attack if attack != action and cards[attack][4] > 0 else None


class FightProbe:
    def __init__(self, seeds):
        self.targets = dict.fromkeys(range(len(seeds)))
        self.results = {}

    def observe(self, engines, lane, obs, status, _step):
        target = self.targets[lane]
        if target is None or lane in self.results:
            return None
        floor = target["floor"]
        if status is not None:
            outcome = "lost" if status == "lost" and (obs.act, obs.floor) == (1, floor) else "unknown"
            self.results[lane] = dict(outcome=outcome)
        elif (obs.act, obs.floor, bool(obs.in_combat)) != (1, floor, True):
            if (obs.act, obs.floor) == (1, floor):
                row = bare_observation(engines, obs)
                self.results[lane] = dict(outcome="won", hp=int(obs.hp), max_hp=int(obs.max_hp), gold=int(obs.gold),
                                          potions=sorted(p[0] for p in row["pot"]), relics=sorted(row["rel"]))
            else:
                self.results[lane] = dict(outcome="unknown")
        return None


def preference(sample, base, other, hp_margin=HP_MARGIN):
    if base["outcome"] not in NORMAL or other["outcome"] not in NORMAL:
        return None
    if base["outcome"] != other["outcome"]:
        better, endpoint = base["outcome"] == "won", "fight_win"
    elif (base["outcome"] == "won" and abs(base["hp"] - other["hp"]) >= hp_margin
          and all(base[k] == other[k] for k in ("max_hp", "gold", "potions", "relics"))):
        better, endpoint = base["hp"] > other["hp"], "remaining_hp"
    else:
        return None
    actions = sample["reference_action"], sample["alternative_action"]
    preferred, rejected = actions if better else actions[::-1]
    return dict(endpoint=endpoint, preferred=preferred, rejected=rejected)


def compare_batch(engines, args, seeds, models, labels, candidate=None):
    from sts2env.protocol import ActionKind

    common = (engines, seeds, *models, labels, args.device, None, args.step_limit)
    baseline = FightProbe(seeds)
    digests = [sha256() for _ in seeds]

    def select(lane, step, obs, action, _is_picker):
        if baseline.targets[lane] is not None or obs.act > 1 or obs.floor > LAST_FLOOR:
            return action
        frame_hash = public_hash(obs)
        if obs.act == 1 and obs.floor >= FIRST_FLOOR and obs.in_combat and obs.num_actions > 1:
            row = bare_observation(engines, obs)
            alternative = alternative_card(row, action, ActionKind.PLAY_CARD)
            if alternative is not None:
                baseline.targets[lane] = dict(floor=int(obs.floor), step=step, frame_hash=frame_hash,
                                              prefix=digests[lane].hexdigest(), observation=row,
                                              reference_action=action, alternative_action=alternative)
                return action
        append_decision(digests[lane], frame_hash, action)
        return action

    _, base = rollout(*common, combat_expert=baseline, replay_action=select)
    replay = FightProbe(seeds)
    digests = [sha256() for _ in seeds]
    changed = Counter()

    def intervene(lane, step, obs, action, _is_picker):
        sample = baseline.targets[lane]
        if sample is None:
            return action
        target_step = sample["step"]
        if step < target_step:
            append_decision(digests[lane], public_hash(obs), action)
            return action
        if step == target_step:
            if (public_hash(obs), digests[lane].hexdigest(), action) != (sample["frame_hash"], sample["prefix"],
                                                                         sample["reference_action"]):
                return action
            replay.targets[lane] = sample
            if candidate is None:
                return sample["alternative_action"]
        if candidate is None or replay.targets[lane] is None:
            return action
        if obs.act == 1 and FIRST_FLOOR <= obs.floor <= LAST_FLOOR and obs.in_combat and obs.num_actions > 1:
            row = bare_observation(engines, obs)
            if alternative_card(row, action, ActionKind.PLAY_CARD) is not None:
                pos = engines.project(obs, candidate.power_ids)
                replacement = int(candidate(*policy_batch([pos], args.device)).argmax().item())
                changed[lane] += replacement != action
                return replacement
        return action

    other = base
    if any(baseline.targets.values()):
        _, other = rollout(*common, combat_expert=replay, replay_action=intervene)
    rows = []
    for lane, seed in enumerate(seeds):
        target = baseline.targets[lane]
        matched = replay.targets[lane] is not None
        left, right = baseline.results.get(lane, {"outcome": "unknown"}), replay.results.get(lane, {"outcome": "unknown"})
        valid = matched and left["outcome"] in NORMAL and right["outcome"] in NORMAL
        identical_actions = target is None or (candidate is not None and matched and changed[lane] == 0)
        if identical_actions and base[lane] != other[lane] and all(run["outcome"] in NORMAL for run in (base[lane], other[lane])):
            raise RuntimeError(f"Untouched rollout changed for {seed}")
        # Unknown comparison prefixes or terminals are excluded from paired metrics.
        alternate_run = other[lane]
        if target is not None and not matched:
            alternate_run = dict(alternate_run, outcome="prefix_mismatch")
        rows.append(dict(seed=seed, sample=target, matched=matched, reference=dict(run=base[lane], fight=left),
                         alternate=dict(run=alternate_run, fight=right), changed=changed[lane] if candidate is not None else int(matched),
                         label=preference(target, left, right) if candidate is None and valid else None))
    return rows


def fit(reference, rows, controls, device, config):
    from random import Random

    candidate = deepcopy(reference).train()
    if not config["train_backbone"]:
        candidate.requires_grad_(False)
        candidate.score.requires_grad_(True)
    trainable = [parameter for parameter in candidate.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=LR)
    samples = [(encode(row["sample"]["observation"], reference.power_ids), row["label"]) for row in rows]
    anchor = [encode(row["sample"]["observation"], reference.power_ids) for row in controls]
    random = Random(20261201)

    def metrics(part):
        pos, labels = zip(*part, strict=True)
        logits = candidate(*policy_batch(pos, device))
        index = torch.arange(len(part), device=device)
        preferred = torch.tensor([label["preferred"] for label in labels], device=device)
        rejected = torch.tensor([label["rejected"] for label in labels], device=device)
        delta = logits[index, preferred] - logits[index, rejected]
        pair_loss = softplus(-delta).mean()
        loss = cross_entropy(logits, preferred) if config["objective"] == "bc" else pair_loss
        return loss, pair_loss, delta.gt(0).float().mean()

    with torch.no_grad():
        before = metrics(samples)
    for _ in range(config["updates"]):
        part = random.sample(samples, min(len(samples), 32))
        batch = policy_batch(random.sample(anchor, min(len(anchor), 32)), device)
        with torch.no_grad():
            old = reference(*batch)
        loss, _, _ = metrics(part)
        kl = reference_kl(old, candidate(*batch), batch[-1]).mean()
        optimizer.zero_grad(set_to_none=True)
        (loss + config["kl_weight"] * kl).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 0.5, error_if_nonfinite=True)
        optimizer.step()
    candidate.eval()
    with torch.no_grad():
        after = metrics(samples)
        batch = policy_batch(anchor, device)
        final_kl = reference_kl(reference(*batch), candidate(*batch), batch[-1]).mean().item()
    training = {stage: dict(objective=loss.item(), pair_loss=pair_loss.item(), pair_accuracy=accuracy.item())
                for stage, (loss, pair_loss, accuracy) in (("before", before), ("after", after))}
    return candidate, dict(training, anchor_kl=final_kl)


def summarize(rows):
    selected = [row for row in rows if row["sample"] is not None]
    fights = [(dict(row["reference"]["fight"], seed=row["seed"]), dict(row["alternate"]["fight"], seed=row["seed"]))
              for row in selected]
    both = [(a, b) for a, b in fights if a["outcome"] == b["outcome"] == "won"]
    hp = [b["hp"] - a["hp"] for a, b in both]
    potions = [len(b["potions"]) - len(a["potions"]) for a, b in both]
    run_pairs = [(r["reference"]["run"], r["alternate"]["run"]) for r in rows]
    return dict(seeds=len(rows), selected_fights=len(selected), matched_prefixes=sum(r["matched"] for r in selected),
                changed_runs=sum(r["changed"] > 0 for r in rows), changed_actions=sum(r["changed"] for r in rows),
                labels=dict(Counter(r["label"]["endpoint"] for r in rows if r["label"])),
                preferred_alternative_labels=sum(r["label"]["preferred"] == r["sample"]["alternative_action"]
                                                 for r in rows if r["label"]),
                fight_outcomes={arm: dict(Counter(row[arm]["fight"]["outcome"] for row in selected))
                                for arm in ("reference", "alternate")},
                fight_wins=paired(fights, lambda fight: fight["outcome"] == "won", len(fights)) if fights else None,
                both_clear=dict(n=len(both), hp_diff_mean=mean(hp) if hp else None, hp_diff_median=median(hp) if hp else None,
                                hp_gain_pairs=sum(d > 0 for d in hp), hp_loss_pairs=sum(d < 0 for d in hp),
                                potion_count_diff_mean=mean(potions) if potions else None),
                whole_run=compare_pairs(run_pairs, len(rows)),
                reached_act3=paired(run_pairs, lambda run: run["act"] >= 2, len(rows)),
                run_outcomes={arm: dict(Counter(row[arm]["run"]["outcome"] for row in rows))
                              for arm in ("reference", "alternate")})


def run_cohort(args, models, labels, name, prefix, count, candidate=None):
    folder = args.out / name
    folder.mkdir(exist_ok=True)
    rows = []
    with Engines(Namespace(out=args.out, engine_timeout=45), name, args.envs) as engines:
        for offset in range(0, count, args.envs):
            seeds = [f"{prefix}{i:06X}" for i in range(offset, min(offset + args.envs, count))]
            path = folder / f"{offset:06d}.json"
            if path.is_file():
                batch = read(path)["rows"]
                if [row["seed"] for row in batch] != seeds:
                    raise ValueError(f"Saved seeds differ at {path}")
            else:
                batch = compare_batch(engines, args, seeds, models, labels, candidate)
                write_json(path, dict(rows=batch))
            rows.extend(batch)
            if len(rows) % 32 == 0 or len(rows) == count:
                print(f"{name} {len(rows)}/{count}", flush=True)
    return rows


def load_collection(folder, source):
    plan = read(folder / "manifest.json")
    if any(plan[key] != source[key] for key in ("code_sha256", "models", "environment", "train_count", "train_prefix", "floors")):
        raise ValueError("Shared collection has a different training configuration")
    total = source["train_count"]
    rows = []
    for offset in range(0, total, plan["envs"]):
        batch = read(folder / "collection" / f"{offset:06d}.json")["rows"]
        seeds = [f"{plan['train_prefix']}{i:06X}" for i in range(offset, min(offset + plan["envs"], total))]
        if [row["seed"] for row in batch] != seeds:
            raise ValueError(f"Shared collection seeds differ at offset {offset}")
        rows.extend(batch)
    return rows


def run_suite(args):
    if "__file__" in globals():
        program = [sys.executable, "-u", str(Path(__file__).resolve())]
    else:
        c = sys.orig_argv.index("-c")
        program = [sys.executable, "-u", *sys.orig_argv[c:c + 3]]
    for name in ("ref", "package", "upstream", "game_bin", "dotnet", "train_count", "eval_count", "min_labels",
                 "train_prefix", "eval_prefix", "envs"):
        value = getattr(args, name)
        if value is not None:
            program.extend((f"--{name.replace('_', '-')}", str(value)))
    shared = args.out / "shared"
    confirming = args.confirm_from is not None
    variants = CONFIRM_ARMS if confirming else tuple(VARIANTS)
    if confirming:
        source = read(args.confirm_from / "summary.json")
        if any(source["variants"][name]["status"] != "complete" for name in variants):
            raise ValueError("Independent confirmation requires completed source experiments")

    def run_phase(folder, *flags):
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "worker.log").open("ab") as log:
            job = subprocess.run([*program, "--out", str(folder), *flags], stdout=log, stderr=subprocess.STDOUT)
        return job.returncode

    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        suite_plan = dict(train_count=args.train_count, eval_count=args.eval_count, min_labels=args.min_labels,
                          train_prefix=args.train_prefix, eval_prefix=args.eval_prefix, envs=args.envs,
                          variants=list(variants))
        if confirming:
            suite_plan["confirm_from"] = str(args.confirm_from.resolve())
        plan_path = args.out / "manifest.json"
        if plan_path.is_file() and read(plan_path) != suite_plan:
            raise ValueError("Existing suite has a different evaluation budget or environment count")
        if not plan_path.is_file():
            write_json(plan_path, suite_plan)
        if not confirming:
            if run_phase(shared, "--collect-only") != 0:
                raise RuntimeError(f"Shared collection failed. See {shared / 'worker.log'}")
            print("Shared collection complete.", flush=True)
        print(f"Starting {len(variants)} variants.", flush=True)
        results = {}
        with ThreadPoolExecutor(args.suite) as pool:
            def run_variant(name):
                folder = args.out / name
                source_args = ("--frozen-from", str(args.confirm_from / name)) if confirming else ("--collection-from", str(shared))
                code = run_phase(folder, *source_args, "--variant", name)
                if code:
                    return dict(status="failed", exit_code=code)
                summary = read(folder / "summary.json")
                return {key: summary[key] for key in ("status", "training_labels", "training", "checkpoint_sha256", "evaluation")
                        if key in summary}

            for name, result in zip(variants, pool.map(run_variant, variants), strict=True):
                results[name] = result
                print(f"{name} {result['status']}", flush=True)
        status = "complete" if all(r["status"] == "complete" for r in results.values()) else "incomplete"
        summary = dict(status=status, variants=results)
        if confirming:
            summary.update(primary_variant=variants[0], primary_metric="whole_run_wins", eval_prefix=args.eval_prefix,
                           planned_seeds=args.eval_count, source_suite=str(args.confirm_from.resolve()))
        else:
            summary["collection"] = read(shared / "summary.json")["collection"]
        write_json(args.out / "summary.json", summary)
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def confirmation_checkpoint(args, models, manifest):
    source = read(args.frozen_from / "manifest.json")
    keys = ("environment", "models", "variant", "floors", "config")
    if any(source[key] != manifest[key] for key in keys):
        raise ValueError("Saved variant has a different environment, policy, or training configuration")
    if args.eval_prefix in (source["train_prefix"], source["eval_prefix"]):
        raise ValueError("Confirmation seeds overlap the previous suite")
    source_report = read(args.frozen_from / "summary.json")
    training = read(args.frozen_from / "train-summary.json")
    if source_report["status"] != "complete" or source_report["checkpoint_sha256"] != training["checkpoint_sha256"]:
        raise ValueError("The checkpoint does not match a completed experiment")
    checkpoint = check_hash(args.frozen_from / "policy-state.pt", training["checkpoint_sha256"])
    manifest.update(frozen_checkpoint_sha256=training["checkpoint_sha256"], frozen_source=str(args.frozen_from.resolve()),
                    source_train_prefix=source["train_prefix"], source_eval_prefix=source["eval_prefix"])
    candidate = deepcopy(models[0]).eval()
    candidate.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return candidate, training["checkpoint_sha256"]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--eval-count", type=int, default=256)
    parser.add_argument("--min-labels", type=int, default=12)
    parser.add_argument("--train-prefix", default=TRAIN_PREFIX)
    parser.add_argument("--eval-prefix", default=EVAL_PREFIX)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--variant", choices=VARIANTS, default="pairwise")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--collect-only", action="store_true")
    source.add_argument("--collection-from", type=Path)
    source.add_argument("--frozen-from", type=Path)
    source.add_argument("--suite", type=int, metavar="PARALLEL_JOBS")
    parser.add_argument("--confirm-from", type=Path, help="Point --suite to a completed suite to evaluate its frozen policies")
    args = parser.parse_args()
    if args.eval_count < 1 or not 1 <= args.min_labels <= args.train_count:
        parser.error("Use a positive evaluation budget and a feasible minimum label count")
    if (args.suite is not None and not 1 <= args.suite <= len(VARIANTS)) or (args.envs is not None and args.envs < 1):
        parser.error("Use 1–6 jobs and at least one environment per job")
    if args.train_prefix == args.eval_prefix:
        parser.error("Training and evaluation require distinct seed prefixes")
    if args.confirm_from is not None and args.suite is None:
        parser.error("--confirm-from requires --suite")
    if args.suite is not None:
        run_suite(args)
        return
    ref = read(args.ref / "manifest.json")
    if {args.train_prefix, args.eval_prefix} & {ref["train_prefix"], ref["eval_prefix"]}:
        raise ValueError("Pilot seeds overlap the reference cohorts")
    envs = args.envs
    vocab, labels = prepare_engine(args, ref)
    args.envs = envs if envs is not None else args.envs
    paths = [check_hash(args.package / CHECKPOINTS[name][0], ref["checkpoints"][name]) for name in ("frozen", "act3")]
    paths.append(check_hash(args.ref / "picker.pt", read(args.ref / "train-summary.json")["checkpoint_sha256"]))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    source_hash = globals().get("RUNNER_SOURCE_SHA256") or checksum(Path(__file__))
    config = dict(hp_margin=HP_MARGIN, kl_weight=KL_WEIGHT, updates=UPDATES, train_backbone=False, objective="pairwise")
    config.update(VARIANTS[args.variant])
    manifest = dict(code_sha256=source_hash,
                    models=[checksum(path) for path in paths], environment=ref, train_count=args.train_count,
                    eval_count=args.eval_count, min_labels=args.min_labels, train_prefix=args.train_prefix, eval_prefix=args.eval_prefix,
                    envs=args.envs, floors=[FIRST_FLOOR, LAST_FLOOR], lr=LR, variant=args.variant, config=config,
                    collection_from=str(args.collection_from.resolve()) if args.collection_from is not None else None)
    if args.frozen_from is not None:
        candidate, checkpoint_hash = confirmation_checkpoint(args, models, manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        plan = args.out / "manifest.json"
        if plan.is_file() and read(plan) != manifest:
            raise ValueError("Existing run has a different experiment manifest")
        if not plan.is_file():
            write_json(plan, manifest)
        if args.frozen_from is not None:
            evaluation = summarize(run_cohort(args, models, labels, "evaluation", args.eval_prefix, args.eval_count, candidate))
            summary = dict(status="complete", checkpoint_sha256=checkpoint_hash, evaluation=evaluation)
            write_json(args.out / "summary.json", summary)
            print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
            return
        if args.collection_from is not None:
            rows = load_collection(args.collection_from, manifest)
        else:
            rows = run_cohort(args, models, labels, "collection", args.train_prefix, args.train_count)
        summary = dict(status="insufficient_labels", collection=summarize(rows))
        eligible = [row for row in rows if row["matched"]]
        training = []
        for row in eligible:
            label = preference(row["sample"], row["reference"]["fight"], row["alternate"]["fight"], config["hp_margin"])
            if label is not None:
                training.append(dict(row, label=label))
        summary["training_labels"] = dict(Counter(row["label"]["endpoint"] for row in training))
        if args.collect_only:
            summary["status"] = "collection_complete"
        elif len(training) >= args.min_labels:
            path = args.out / "policy-state.pt"
            train_summary = args.out / "train-summary.json"
            if train_summary.is_file():
                learned = read(train_summary)
                check_hash(path, learned["checkpoint_sha256"])
                candidate = deepcopy(models[0]).eval()
                candidate.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            else:
                if (args.out / "evaluation").exists():
                    raise ValueError("Saved evaluation has no training summary")
                candidate, metrics = fit(models[0], training, eligible, args.device, config)
                atomic_write(path, lambda target: torch.save(candidate.state_dict(), target))
                learned = dict(training=metrics, checkpoint_sha256=checksum(path))
                write_json(train_summary, learned)
            summary.update(status="complete", **learned,
                           evaluation=summarize(run_cohort(args, models, labels, "evaluation", args.eval_prefix,
                                                           args.eval_count, candidate)))
        write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
