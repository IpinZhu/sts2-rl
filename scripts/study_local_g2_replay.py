"""Matched continuation of frozen G2 with old vs G2-labelled replay on v0.115.0."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_architecture as arch
from scripts import study_entity_ar7 as ar7
from scripts import study_entity_ar9 as ar9
from scripts import study_entity_ar11 as ar11
from scripts import study_entity_ar13 as ar13
from scripts import train_local_g2 as pilot
from scripts.study_entity_followup import canonical_hash, load_entity, summarize
from scripts.study_teacher_guidance import check_budget
from sts2_rl import online_ppo
from sts2_rl.student import vocabulary_power_ids


ARMS = ("Control", "Mixed")
SEED = 20261226
CFG = dict(ar11.CFG, homogeneous_outcome_rule="stop_before_actor_update")
QUOTAS = {"Control": [32, 32, 0], "Mixed": [32, 16, 16]}
TRAIN = source.seeds("T", source.ONLINE)
HOLDOUT = source.seeds("E", source.EVAL)


class Replay:
    """Use the exact same first 48 examples at a given optimizer step."""

    def __init__(self, teacher, student, fresh, arm):
        self.groups = (teacher, student, fresh)
        self.counts = QUOTAS[arm]
        if sum(self.counts) != ar11.REPLAY_BATCH or any(
                n and not pool for pool, n in zip(self.groups, self.counts, strict=True)):
            raise ValueError("Invalid replay pools")

    def batch(self, step):
        rng = np.random.default_rng(SEED + step)
        return [group[i] for group, n in zip(self.groups, self.counts, strict=True) if n
                for i in rng.integers(len(group), size=n)]


def read_source(plan):
    if arch.read(source.DATA / "manifest.json") != plan:
        raise ValueError("Collection and training runtime differ")
    audit = arch.read(source.DATA / "audit.json")
    data = arch.read(source.DATA / "dataset.json")
    if (audit["status"] != "passed" or data["audit_sha256"] != arch.digest(source.DATA / "audit.json")
            or len(audit["checks"]) != plan["audit_count"] * 2 or not all(r["passed"] for r in audit["checks"])
            or data["seeds"] != source.seeds("C", source.COLLECT)):
        raise ValueError("Unverified G2 replay source")
    return data


def load_fresh(args, fresh):
    paths = sorted((source.DATA / "train-g2").glob("*.pt"))
    powers = vocabulary_power_ids(args.upstream / "engine/catalog/vocab.txt")
    data, hashes, counts, seeds = arch.load_corpus({"g2": paths}, powers)
    if hashes != fresh["hashes"] or dict(counts) != fresh["labels"] or sorted(seeds) != fresh["seeds"]:
        raise ValueError("G2 replay differs from collection receipt")
    return data


def experiment(plan, fresh):
    if CFG["updates"] * CFG["runs_per_update"] != len(TRAIN) or CFG["runs_per_update"] != source.ENVS:
        raise ValueError("Expected one online batch per update")
    return dict(schema="g2-local-replay-v1", source=plan, fresh=canonical_hash(fresh), config=CFG,
                driver=arch.digest(Path(__file__)), seed=SEED, train_prefix=source.PREFIX+"T",
                quotas=QUOTAS, teacher_weight=ar11.TEACHER_WEIGHT, project=True,
                primary="Mixed_minus_Control.wins", baseline="G2", selection="last",
                code={m.__name__: arch.digest(Path(m.__file__)) for m in (pilot, ar7, ar9, ar11, ar13, online_ppo)})


def round_seeds(n):
    size = CFG["runs_per_update"]
    return TRAIN[n*size:(n+1)*size]


def train_round(args, model, reference, opt, engines, replay, n):
    torch.manual_seed(SEED + n)
    seeds = round_seeds(n)
    rows, samples = ar7.collect_episodes(engines, seeds, model, args, CFG)
    counts = Counter(r["outcome"] for r in rows)
    if [r["seed"] for r in rows] != seeds or counts["won"] + counts["lost"] < CFG["minimum_complete_runs"]:
        raise RuntimeError(f"Insufficient verified online episodes: {counts}")
    kind = ar9.update_kind(n, counts, CFG)
    if kind == "skipped-homogeneous":
        raise RuntimeError("Matched actor update needs both wins and losses")
    selected, unique = ar9.sample_budget(samples, CFG["samples_per_update"], n)
    torch.manual_seed(SEED + 400 + n)
    metrics, gradients = ar13.joint_update(
        ar7, ar11, arch, model, reference, opt, selected, CFG, n, replay, project=True,
        warmup=kind == "critic-only", budget=lambda: check_budget(args))
    return dict(update=n+1, runs=rows, outcomes=dict(counts), kind=kind, available=len(samples),
                unique=unique, metrics=metrics, gradients=gradients)


def verify_history(history):
    if len(history) > CFG["updates"]:
        raise ValueError("Excess training rounds")
    for n, row in enumerate(history):
        counts = Counter(r["outcome"] for r in row["runs"])
        warmup = n < CFG["critic_warmup_updates"]
        steps = CFG["samples_per_update"] // CFG["minibatch"] * CFG["epochs"]
        if (row["update"] != n+1 or row["outcomes"] != dict(counts)
                or counts["won"] + counts["lost"] < CFG["minimum_complete_runs"]
                or [r["seed"] for r in row["runs"]] != round_seeds(n)
                or row["kind"] != ("critic-only" if warmup else "actor-critic")
                or row["metrics"]["optimizer_steps"] != steps
                or len(row["gradients"]) != (0 if warmup else steps)
                or row["metrics"]["teacher_samples"] != len(row["gradients"]) * ar11.REPLAY_BATCH):
            raise ValueError("Mismatched training history")


def fit(args, arm, initial, plan, get_replay, train_seeds, validation):
    torch.manual_seed(SEED)
    reference = initial.to(args.student_device).eval().requires_grad_(False)
    model = ar7.EntityActorCritic(deepcopy(reference).requires_grad_(True)).to(args.student_device)
    opt = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=CFG["learning_rate"]),
                             dict(params=model.value.parameters(), lr=CFG["value_learning_rate"])])
    latest = args.out / "latest.pt"
    history = []
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["plan"] != plan:
            raise ValueError("Checkpoint from different arm or settings")
        history = state["history"]
        verify_history(history)
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
    if len(history) < CFG["updates"]:
        arch.progress(args, "load-replay", 0, 1)
        replay = get_replay(arm)
        with arch.Engines(args, "ppo", args.envs) as engines:
            for n in range(len(history), CFG["updates"]):
                check_budget(args)
                arch.progress(args, "ppo", n, CFG["updates"])
                start = monotonic()
                record = train_round(args, model, reference, opt, engines, replay, n)
                record["elapsed_sec"] = monotonic() - start
                history.append(record)
                verify_history(history)
                pilot.save(latest, dict(plan=plan, model=model.state_dict(), optimizer=opt.state_dict(), history=history))
                arch.write_json(args.out / "history.json", {"updates": history})
                arch.progress(args, "ppo", n+1, CFG["updates"])
                print(f"{arm} {n+1}/{CFG['updates']} {record['kind']} {record['outcomes']} "
                      f"{record['elapsed_sec']:.1f}s", flush=True)
    path, receipt = args.out / f"{arm}.pt", args.out / "fit.json"
    if not receipt.exists():
        if not any(not torch.equal(a, b) for a, b in zip(reference.parameters(), model.policy.parameters(), strict=True)):
            raise ValueError("Actor was not updated")
        pilot.save(path, dict(schema=arch.RAW_SCHEMA, architecture="attention", width=64, layers=2,
                              arm=arm, vocab_sha256=plan["source"]["vocab_sha256"], init_sha256=base.G2_SHA,
                              plan_sha256=canonical_hash(plan), train_seeds=train_seeds, validation_seeds=validation,
                              updates=len(history), state={k: v.cpu() for k, v in model.policy.state_dict().items()}))
        arch.write_json(receipt, dict(checkpoint_sha256=arch.digest(path), init_sha256=base.G2_SHA,
                                     outcomes=dict(sum((Counter(r["outcomes"]) for r in history), Counter())),
                                     interactions=sum(x["decisions"] for r in history for x in r["runs"]),
                                     actor_steps=sum(len(r["gradients"]) for r in history),
                                     teacher_samples=sum(r["metrics"]["teacher_samples"] for r in history)))
    report = arch.read(receipt)
    policy, ck = load_entity(path, arm, plan["source"]["vocab_sha256"], report["checkpoint_sha256"])
    if (ck["plan_sha256"] != canonical_hash(plan) or ck["train_seeds"] != train_seeds
            or ck["validation_seeds"] != validation or ck["init_sha256"] != base.G2_SHA
            or any(not torch.equal(v.cpu(), ck["state"][k]) for k, v in model.policy.state_dict().items())):
        raise ValueError("Policy and final checkpoint differ")
    return policy, report


def paired_results(plan):
    results, reports = {}, {}
    for arm in ("G2", *ARMS):
        out = source.DATA if arm == "G2" else source.ROOT / arm
        summary = arch.read(out / "summary.json")
        expected = plan["source"] if arm == "G2" else dict(plan, arm=arm)
        if arch.read(out / "manifest.json") != expected or summary["status"] != "complete":
            raise ValueError("Evaluation plan differs")
        if arm == "G2":
            if summary["dataset"] != arch.digest(source.DATA / "dataset.json"):
                raise ValueError("G2 dataset changed")
        else:
            reports[arm] = arch.read(out / "fit.json")
            if arch.digest(out / f"{arm}.pt") != reports[arm]["checkpoint_sha256"]:
                raise ValueError("Evaluated policy changed")
        results[arm] = [r for i in range(0, len(HOLDOUT), source.ENVS)
                        for r in arch.read(out / f"eval-{arm}" / f"{i:06d}.json")["runs"]]
        stats, _ = summarize({arm: results[arm]}, HOLDOUT, [])
        if stats != summary["evaluation"]:
            raise ValueError("Archived outcomes differ")
    stats, comparisons = summarize(results, HOLDOUT, [ARMS, ("G2", "Control"), ("G2", "Mixed")])
    return dict(status="complete", plan=plan, training=reports, evaluation=stats, comparisons=comparisons)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--max-hours", type=float, default=3)
    parser.add_argument("--train-only", action="store_true")
    opt = parser.parse_args()
    if not math.isfinite(opt.max_hours) or opt.max_hours <= 0:
        parser.error("Use a finite positive budget")
    args, initial, ck, original, info = source.setup(source.ROOT)
    fresh = read_source(info)
    plan = experiment(info, fresh)
    args.deadline = monotonic() + 3600 * opt.max_hours
    shared = None

    def replay(arm):
        nonlocal shared
        if shared is None:
            shared = pilot.load_replay(args, original).groups
        return Replay(*shared, load_fresh(args, fresh) if arm == "Mixed" else [], arm)

    for arm in ([opt.arm] if opt.arm else ARMS):
        args.out = source.ROOT / arm
        branch = dict(plan, arm=arm)
        train = set(ck["train_seeds"] + original["train_seeds"] + TRAIN)
        if arm == "Mixed":
            train.update(fresh["seeds"])
        valid = set(ck["validation_seeds"] + original["validation_seeds"])
        source.assert_disjoint(train, valid, HOLDOUT)
        with source.running(args.out):
            base.bind(args.out, branch)
            if (args.out / "summary.json").exists():
                continue
            policy, report = fit(args, arm, initial, branch, replay, sorted(train), sorted(valid))
            if opt.train_only:
                arch.write_json(args.out / "progress.json", dict(status="trained"))
                continue
            rows = arch.evaluate_cohort(args, arm, None, policy.to(args.student_device).eval())
            stats, _ = summarize({arm: rows}, HOLDOUT, [])
            arch.write_json(args.out / "summary.json", dict(status="complete", training=report, evaluation=stats))
            arch.write_json(args.out / "progress.json", dict(status="complete"))
            print(stats, flush=True)
    if not opt.train_only and all((d / "summary.json").exists() for d in
                                  (source.DATA, source.ROOT / "Control", source.ROOT / "Mixed")):
        with arch.run_lock(source.ROOT):
            result = paired_results(plan)
            arch.write_json(source.ROOT / "summary.json", result)
            print(result["comparisons"]["Mixed_minus_Control"]["wins"])


if __name__ == "__main__":
    try:
        main()
    except arch.BudgetElapsed:
        print("Paused at the time budget. Repeat the same command to resume.")
