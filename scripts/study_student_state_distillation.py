"""Compare combat-only and balanced student-state distillation on fresh normal runs."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from statistics import mean
import json
import os
import sys

import numpy as np
import torch
from torch.nn.functional import log_softmax
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "data/runs/ppo-picker-6h-20261129"
sys.path[:0] = [str(ROOT), str(EXPERIMENT), str(ROOT / "data/runs/ppo-boss-curriculum-1h")]

from picker import CHECKPOINTS, Engines, NORMAL, checksum, compare_pairs, load_policy, paired, rollout
from preference_picker import bare_observation, check_hash, prepare_engine, read
from scripts.train_alphadefect_ppo import atomic_write, run_lock, write_json
from sts2_rl.online_ppo import policy_batch, reference_kl
from sts2_rl.student import encode


TEACHER_HASH = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"
TRAIN_PREFIX, EVAL_PREFIX = "DS1T", "DS1E"
ARMS = ("combat", "balanced")
GROUPS = ("combat", "noncombat")
LR, KL_WEIGHT, BATCH_SIZE = 1e-4, 1.0, 64


def decision_group(obs, is_picker):
    if obs.act < 2 and not is_picker and obs.num_actions > 1:
        return "combat" if obs.in_combat else "noncombat"
    return None


def load_teacher(args):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(args.upstream / "tools"))
    from ability_test import load_net
    from sts2rl.actor import MODE_RUN
    from sts2rl.features import Ragged, collate_ragged

    teacher, _ = load_net(str(check_hash(args.teacher, TEACHER_HASH)))
    teacher.to(args.teacher_device).eval()

    @torch.no_grad()
    def probabilities(observations):
        batch = collate_ragged(Ragged.from_obs(observations, np.full(len(observations), MODE_RUN)))
        logits, _ = teacher(batch.to(args.teacher_device))
        values = logits.float().softmax(dim=-1).cpu().numpy()
        rows = []
        for obs, probability in zip(observations, values, strict=True):
            legal = probability[:obs.num_actions]
            if not np.isfinite(legal).all() or not np.isclose(legal.sum(), 1, atol=1e-6):
                raise RuntimeError("Invalid teacher distribution over the visible legal actions")
            rows.append(legal.tolist())
        return rows

    return probabilities


def collect_batch(engines, args, models, labels, seeds, teacher):
    observations = [[] for _ in seeds]
    opportunities = [0] * len(seeds)

    def capture(lane, step, obs, action, is_picker):
        group = decision_group(obs, is_picker)
        if group is None:
            return action
        if group == "combat":
            opportunities[lane] += 1
            if (opportunities[lane] - 1) % args.combat_stride:
                return action
        # rollout projects every live frame before this hook, including its privilege checks.
        observations[lane].append((obs, dict(group=group, step=step, reference_action=action,
                                            decision=obs.decision.name, observation=bare_observation(engines, obs))))
        return action

    _, runs = rollout(engines, seeds, *models, labels, args.device, None, args.step_limit, replay_action=capture)
    items = [pair for i, pairs in enumerate(observations) if runs[i]["outcome"] in NORMAL for pair in pairs]
    for offset in range(0, len(items), args.teacher_batch):
        group = items[offset:offset + args.teacher_batch]
        probabilities = teacher([obs for obs, _ in group])
        for (_, row), prob in zip(group, probabilities, strict=True):
            row["teacher_probs"] = prob
    return [dict(seed=seed, result=run, samples=[row for _, row in pairs] if run["outcome"] in NORMAL else [])
            for seed, run, pairs in zip(seeds, runs, observations, strict=True)]


def cohort_rows(args, phase, prefix, count, run_batch):
    folder = args.out / phase
    folder.mkdir(exist_ok=True)
    rows = []
    with Engines(Namespace(out=args.out, engine_timeout=45), phase, args.envs) as engines:
        for offset in range(0, count, args.envs):
            seeds = [f"{prefix}{i:06X}" for i in range(offset, min(count, offset + args.envs))]
            path = folder / f"{offset:06d}.json"
            if path.is_file():
                batch = read(path)["rows"]
            else:
                batch = run_batch(engines, seeds)
                write_json(path, dict(rows=batch))
            if [row["seed"] for row in batch] != seeds:
                raise ValueError(f"Saved seeds differ at {path}")
            rows.extend(batch)
            if len(rows) % 16 == 0 or len(rows) == count:
                print(f"{phase} {len(rows)}/{count}", flush=True)
    return rows


def collect_summary(rows):
    samples = [sample for row in rows for sample in row["samples"]]
    labels = Counter(sample["group"] for sample in samples)
    disagreements = Counter(sample["group"] for sample in samples
                            if int(np.argmax(sample["teacher_probs"])) != sample["reference_action"])
    return dict(seeds=len(rows), outcomes=dict(Counter(row["result"]["outcome"] for row in rows)),
                labels=dict(labels), disagreements=dict(disagreements),
                decisions=dict(Counter(sample["decision"] for sample in samples)))


def fit(reference, rows, args, arm):
    data = {group: [] for group in GROUPS}
    for row in rows:
        for sample in row["samples"]:
            position = encode(sample["observation"], reference.power_ids)
            data[sample["group"]].append((position, torch.tensor(sample["teacher_probs"])))
    if any(not values for values in data.values()):
        raise ValueError("Both decision categories need teacher labels")
    candidate = deepcopy(reference).train()
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=LR)
    random = Random(20261203)
    controls = Random(20261204)

    def batch_metrics(samples):
        positions, targets = zip(*samples, strict=True)
        batch = policy_batch(positions, args.device)
        target = pad_sequence(targets, batch_first=True).to(args.device)
        logits = candidate(*batch)
        loss = -(target * log_softmax(logits, dim=-1).masked_fill(~batch[-1], 0)).sum(-1)
        correct = logits.argmax(-1) == target.argmax(-1)
        return loss.mean(), correct.float().mean()

    def measure():
        metrics = {}
        with torch.no_grad():
            for group, values in data.items():
                totals = np.zeros(2)
                for offset in range(0, len(values), BATCH_SIZE):
                    part = values[offset:offset + BATCH_SIZE]
                    totals += np.array([value.item() for value in batch_metrics(part)]) * len(part)
                metrics[group] = dict(zip(("cross_entropy", "top1"), (totals / len(values)).tolist()))
        return metrics

    before = measure()
    for _ in range(args.updates):
        if arm == "combat":
            part = random.choices(data["combat"], k=BATCH_SIZE)
        else:
            part = [sample for group in GROUPS for sample in random.choices(data[group], k=BATCH_SIZE // 2)]
        anchor = [sample[0] for group in GROUPS for sample in controls.choices(data[group], k=BATCH_SIZE // 2)]
        batch = policy_batch(anchor, args.device)
        with torch.no_grad():
            old = reference(*batch)
        loss, _ = batch_metrics(part)
        kl = reference_kl(old, candidate(*batch), batch[-1]).mean()
        optimizer.zero_grad(set_to_none=True)
        (loss + KL_WEIGHT * kl).backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    return candidate.eval(), dict(before=before, after=measure(), updates=args.updates)


def evaluate_batch(engines, args, models, labels, seeds, candidates):
    results = [dict(seed=seed, arms={}) for seed in seeds]
    common = (engines, seeds, *models, labels, args.device, None, args.step_limit)
    _, baseline = rollout(*common)
    for row, run in zip(results, baseline, strict=True):
        row["arms"]["reference"] = dict(run=run, changes={})
    for arm, candidate in candidates.items():
        changed = [Counter() for _ in seeds]

        def choose(lane, _step, obs, action, is_picker):
            group = decision_group(obs, is_picker)
            if group is not None and (arm == "balanced" or group == "combat"):
                position = engines.project(obs, candidate.power_ids)
                selected = int(candidate(*policy_batch([position], args.device)).argmax().item())
                if selected != action:
                    changed[lane][group] += 1
                return selected
            return action

        _, adapted = rollout(*common, replay_action=choose)
        for row, left, right, changes in zip(results, baseline, adapted, changed, strict=True):
            if not changes and left["outcome"] in NORMAL and right["outcome"] in NORMAL and left != right:
                raise RuntimeError(f"Identical actions produced different normal results for {row['seed']}")
            row["arms"][arm] = dict(run=right, changes=dict(changes))
    return results


def evaluation_summary(rows):
    result = {}
    for arm in ("reference", *ARMS):
        runs = [row["arms"][arm]["run"] for row in rows]
        complete = [run for run in runs if run["outcome"] in NORMAL]
        result[arm] = dict(outcomes=dict(Counter(run["outcome"] for run in runs)),
                           act2=sum(run["act"] >= 1 for run in complete), act3=sum(run["act"] >= 2 for run in complete),
                           mean_end_floor=mean(run["floor"] for run in complete) if complete else None,
                           changed_runs=sum(bool(row["arms"][arm]["changes"]) for row in rows))
        if arm != "reference":
            pairs = [(row["arms"]["reference"]["run"], run) for row, run in zip(rows, runs, strict=True)]
            result[arm].update(whole_run=compare_pairs(pairs, len(pairs)),
                               reached_act2=paired(pairs, lambda run: run["act"] >= 1, len(pairs)),
                               reached_act3=paired(pairs, lambda run: run["act"] >= 2, len(pairs)))
    return result


def load_confirmed_policies(args, reference, plan):
    source = read(args.confirm_from / "manifest.json")
    summary = read(args.confirm_from / "summary.json")
    if summary["status"] != "complete" or any(source[key] != plan[key] for key in ("environment", "models", "teacher_sha256")):
        raise ValueError("Confirmation requires the completed source experiment and its original reference policies")
    if args.eval_prefix in (source["train_prefix"], source["eval_prefix"], *[source["environment"][key] for key in ("train_prefix", "eval_prefix")]):
        raise ValueError("Confirmation overlaps a previous seed cohort")
    candidates, hashes = {}, {}
    for arm in ARMS:
        report = read(args.confirm_from / f"{arm}-training.json")
        if report != summary["training"][arm]:
            raise ValueError(f"Source training report differs for {arm}")
        hashes[arm] = report["checkpoint_sha256"]
        path = check_hash(args.confirm_from / f"{arm}.pt", hashes[arm])
        candidate = deepcopy(reference).eval()
        candidate.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        candidates[arm] = candidate
    plan.update(confirm_from=str(args.confirm_from.resolve()), checkpoint_sha256=hashes,
                source_train_prefix=source["train_prefix"], source_eval_prefix=source["eval_prefix"])
    return candidates


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--confirm-from", type=Path, help="Evaluate the unchanged policies from a completed experiment")
    parser.add_argument("--eval-prefix", default=EVAL_PREFIX)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=128)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--combat-stride", type=int, default=3)
    parser.add_argument("--teacher-batch", type=int, default=16)
    parser.add_argument("--teacher-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.train_count, args.eval_count, args.updates, args.envs, args.combat_stride, args.teacher_batch) < 1:
        parser.error("All experiment budgets must be positive")
    if args.confirm_from is None and args.teacher is None:
        parser.error("Teacher checkpoint required for training")
    if not args.eval_prefix.isalnum() or not args.eval_prefix.isupper() or args.eval_prefix == TRAIN_PREFIX:
        parser.error("Use a distinct uppercase alphanumeric evaluation seed prefix")
    ref = read(args.ref / "manifest.json")
    if args.eval_prefix in (ref["train_prefix"], ref["eval_prefix"]):
        parser.error("Evaluation would reuse a reference seed cohort")
    envs = args.envs
    vocab, labels = prepare_engine(args, ref)
    args.envs = envs
    paths = [check_hash(args.package / CHECKPOINTS[name][0], ref["checkpoints"][name]) for name in ("frozen", "act3")]
    paths.append(check_hash(args.ref / "picker.pt", read(args.ref / "train-summary.json")["checkpoint_sha256"]))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    if args.confirm_from is None:
        check_hash(args.teacher, TEACHER_HASH)
    plan = dict(code_sha256=checksum(Path(__file__)), environment=ref, models=[checksum(path) for path in paths],
                teacher_sha256=TEACHER_HASH, teacher_device=args.teacher_device, teacher_batch=args.teacher_batch,
                train_count=args.train_count, eval_count=args.eval_count, train_prefix=TRAIN_PREFIX, eval_prefix=args.eval_prefix,
                envs=args.envs, combat_stride=args.combat_stride, updates=args.updates, lr=LR, kl_weight=KL_WEIGHT)
    if args.confirm_from is not None:
        candidates = load_confirmed_policies(args, models[0], plan)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.is_file() and read(manifest) != plan:
            raise ValueError("Saved experiment has a different manifest")
        if not manifest.is_file():
            write_json(manifest, plan)
        if args.confirm_from is not None:
            evaluation = cohort_rows(args, "evaluation", args.eval_prefix, args.eval_count,
                                     lambda engines, seeds: evaluate_batch(engines, args, models, labels, seeds, candidates))
            result = dict(status="complete", primary_metric="whole_run_wins", eval_prefix=args.eval_prefix,
                          checkpoint_sha256=plan["checkpoint_sha256"], evaluation=evaluation_summary(evaluation))
            write_json(args.out / "summary.json", result)
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
            return
        teacher = load_teacher(args)
        rows = cohort_rows(args, "collection", TRAIN_PREFIX, args.train_count,
                           lambda engines, seeds: collect_batch(engines, args, models, labels, seeds, teacher))
        del teacher
        collection = collect_summary(rows)
        write_json(args.out / "collection-summary.json", collection)
        candidates, training = {}, {}
        for arm in ARMS:
            path = args.out / f"{arm}.pt"
            report = args.out / f"{arm}-training.json"
            if report.is_file():
                training[arm] = read(report)
                check_hash(path, training[arm]["checkpoint_sha256"])
                candidate = deepcopy(models[0]).eval()
                candidate.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            else:
                if (args.out / "evaluation").exists():
                    raise RuntimeError("Saved evaluation has no matching checkpoint record")
                candidate, metrics = fit(models[0], rows, args, arm)
                atomic_write(path, lambda dest: torch.save(candidate.state_dict(), dest))
                training[arm] = dict(metrics, checkpoint_sha256=checksum(path))
                write_json(report, training[arm])
            candidates[arm] = candidate
            print(arm, json.dumps(training[arm]), flush=True)
        evaluation = cohort_rows(args, "evaluation", args.eval_prefix, args.eval_count,
                                 lambda engines, seeds: evaluate_batch(engines, args, models, labels, seeds, candidates))
        result = dict(status="complete", collection=collection, training=training, evaluation=evaluation_summary(evaluation))
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
