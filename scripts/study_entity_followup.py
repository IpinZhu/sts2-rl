"""AR2 frozen-weight confirmation and AR3 controlled on-policy distillation."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import monotonic
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from scripts.study_entity_architecture import (
    INIT_SHA, RAW_SCHEMA, EntityStudent, collect_cohort, evaluate_cohort,
    label_metrics, labeled_batch, load_corpus, microbatches, save_pt,
)
from scripts.study_dual_clock_ppo import paired
from scripts.study_teacher_guidance import (
    NORMAL, TEACHER_SHA, BudgetElapsed, Teacher, audit, check_budget, digest,
    progress, read,
)
from scripts.train_alphadefect_ppo import run_lock, write_json
from sts2_rl.student import load_policy, vocabulary_hash


FROZEN = {
    "A2": "19f80f0f4822b9afba039860782a4688696033bc69e198516b5f1e787f3393f5",
    "A3": "03961374d6188a6de4775fde26c591cb46f05d8a4ae86e8459f05078ca25d414",
}
CONTINUATION = {"B0": (2, 2, 0), "B1": (2, 1, 1)}
SOURCES = ("teacher", "student", "a3")
LR = 1e-4


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def exact_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def assert_disjoint(*groups):
    seen = set()
    for group in groups:
        group = set(group)
        if seen & group:
            raise ValueError("Data and evaluation seeds overlap")
        seen |= group


def evaluation_seeds(args):
    return [f"{args.prefix}E{i:06X}" for i in range(args.eval_count)]


def load_entity(path, arm, vocab, expected=None):
    if expected is not None:
        exact_file(path, expected)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    architecture = "pool" if arm == "A2" else "attention"
    if (ck["schema"] != RAW_SCHEMA or ck["arm"] != arm
            or ck["vocab_sha256"] != vocab or ck["architecture"] != architecture
            or ck["width"] != 64 or ck["layers"] != 2):
        raise ValueError(f"Incompatible entity checkpoint: {path}")
    model = EntityStudent(architecture, width=64, layers=2)
    model.load_state_dict(ck["state"], strict=True)
    model.eval()
    return model, ck


def verify_source(args, vocab):
    """Only evaluate the exact reported AR1 weights with their original code."""
    source = args.source
    manifest = read(source / "manifest.json")
    summary = read(source / "summary.json")
    audit_report = read(source / "audit.json")
    checks = audit_report["checks"]
    if (manifest["schema"] != "entity-architecture-study-v1"
            or manifest["config"]["prefix"] != "AR1"
            or manifest["config"]["eval_count"] != 256
            or manifest["teacher_sha256"] != TEACHER_SHA
            or manifest["init_sha256"] != INIT_SHA
            or summary["status"] != "complete" or summary["audit"] != "passed"
            or audit_report["status"] != "passed" or len(checks) != 8
            or not all(c["passed"] for c in checks)
            or manifest["vocab_sha256"] != vocab):
        raise ValueError("Source is not the completed, audited AR1 run")
    exact_file(args.upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll",
               manifest["engine_sha256"])
    for name, expected in manifest["code_hashes"].items():
        exact_file(args.payload / name, expected)
    for name, expected in manifest["teacher_code_sha256"].items():
        exact_file(args.upstream / name, expected)
    exact_file(args.teacher, TEACHER_SHA)
    exact_file(args.init, INIT_SHA)
    models, frozen_ck = {}, {}
    for arm, expected in FROZEN.items():
        if summary["training"][arm]["checkpoint_sha256"] != expected:
            raise ValueError("Source summary checkpoint differs from reported result")
        model, ck = load_entity(source / f"{arm}.pt", arm, vocab, expected)
        if ck["updates"] != 4096:
            raise ValueError("Unexpected AR1 training budget")
        models[arm], frozen_ck[arm] = model, ck
    dataset = read(source / "dataset.json")
    train, val = set(dataset["train_seeds"]), set(dataset["validation_seeds"])
    for ck in frozen_ck.values():
        if train != set(ck["train_seeds"]) or val != set(ck["validation_seeds"]):
            raise ValueError("Source corpus and frozen checkpoint seed metadata differ")
    assert_disjoint(train, val, [f"AR1E{i:06X}" for i in range(256)], evaluation_seeds(args))
    return manifest, dataset, models


def summarize(evaluated, seeds, contrasts):
    joined = []
    for name, runs in evaluated.items():
        if [r["seed"] for r in runs] != seeds:
            raise ValueError(f"Evaluation seed mismatch: {name}")
    for i, seed in enumerate(seeds):
        joined.append(dict(seed=seed, arms={name: rows[i] for name, rows in evaluated.items()}))
    arms, comparisons = {}, {}
    for name, rows in evaluated.items():
        normal = [r for r in rows if r["outcome"] in NORMAL]
        wins = sum(r["outcome"] == "won" for r in normal)
        unknown = len(seeds) - len(normal)
        arms[name] = dict(outcomes=dict(Counter(r["outcome"] for r in rows)),
                          complete=len(normal), unknown=unknown,
                          act2=sum(r["act"] >= 1 for r in normal),
                          act3=sum(r["act"] >= 2 for r in normal),
                          win_rate_pp=100 * wins / len(normal) if normal else None,
                          planned_win_rate_bounds_pp=[100 * wins / len(seeds),
                                                       100 * (wins + unknown) / len(seeds)],
                          mean_end_floor=sum(r["floor"] for r in normal) / len(normal) if normal else None)
    for a, b in contrasts:
        comparisons[f"{b}_minus_{a}"] = dict(
            wins=paired(joined, a, b, lambda r: r["outcome"] == "won", len(seeds)),
            act2=paired(joined, a, b, lambda r: r["act"] >= 1, len(seeds)),
            act3=paired(joined, a, b, lambda r: r["act"] >= 2, len(seeds)))
    return arms, comparisons


def evaluate(args, models, contrasts):
    evaluated = {}
    for name, model in models.items():
        model.to(args.student_device).eval()
        # No teacher instantiated or queried: these are independent greedy policies.
        evaluated[name] = evaluate_cohort(args, name, None, model)
        model.cpu()
    return summarize(evaluated, evaluation_seeds(args), contrasts)


def source_paths(args, dataset, kind):
    key = "train_hashes" if kind == "train" else "val_hashes"
    phase = "train" if kind == "train" else "validate"
    hashes = dataset[key]
    paths = {source: [] for source in SOURCES[:2]}
    for rel, expected in sorted(hashes.items()):
        path = Path(rel)
        if len(path.parts) != 2 or path.suffix != ".pt":
            raise ValueError(f"Unexpected source shard path: {rel}")
        source = next((s for s in paths if path.parent.name == f"{phase}-{s}"), None)
        if source is None:
            raise ValueError(f"Unexpected source shard group: {rel}")
        full = args.source / path
        exact_file(full, expected)
        paths[source].append(full)
    if not all(paths.values()):
        raise ValueError("Missing AR1 source shards")
    return paths


def sample_indices(pools, arm, batch_size, update):
    """Match the teacher half and first old-student quarter across both arms."""
    rng = np.random.default_rng(20261206 + update)
    quarter = batch_size // 4
    counts = CONTINUATION[arm]
    teacher = rng.choice(pools["teacher"], 2 * quarter, replace=True)
    old = rng.choice(pools["student"], 2 * quarter, replace=True)
    selected = [teacher, old[:counts[1] * quarter]]
    if counts[2]:
        selected.append(rng.choice(pools["a3"], counts[2] * quarter, replace=True))
    return np.concatenate(selected)


def fit_continuation(args, arm, init, data, validation, vocab, dataset):
    torch.manual_seed(20261206)
    model = EntityStudent("attention")
    model.load_state_dict(init.state_dict())
    device = torch.device(args.student_device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    path, report = args.out / f"{arm}.pt", args.out / f"{arm}-fit.json"
    latest = args.out / f"{arm}-latest.pt"
    data_hash = canonical_hash(dataset)
    n = 0
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=True)
        if (ck["data_sha256"] != data_hash or ck["arm"] != arm
                or ck["init_sha256"] != FROZEN["A3"] or not 0 <= ck["updates"] <= args.fit_updates):
            raise ValueError("Continuation checkpoint provenance mismatch")
        model.load_state_dict(ck["state"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        n = ck["updates"]
    if path.exists() and report.exists():
        result = read(report)
        if n != args.fit_updates or result["updates"] != n:
            raise ValueError("Continuation export has incorrect update count")
        finished, _ = load_entity(path, arm, vocab, result["checkpoint_sha256"])
        return finished, result
    pools = {source: [i for i, example in enumerate(data) if example.source == source] for source in SOURCES}
    if not all(pools.values()):
        raise ValueError("Empty continuation source")
    model.train()
    progress(args, "fit-" + arm, n, args.fit_updates)
    while n < args.fit_updates:
        check_budget(args)
        examples = [data[int(i)] for i in sample_indices(pools, arm, args.batch_size, n)]
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for part in microbatches(examples, model):
            batch, target = labeled_batch(part, model, device)
            logits = model(*batch)
            loss = -(target * F.log_softmax(logits, -1).masked_fill(~batch[-1], 0)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite continuation loss")
            weight = len(part) / len(examples)
            (weight * loss).backward()
            loss_total += weight * loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        n += 1
        expired = args.deadline is not None and monotonic() >= args.deadline
        if n % 128 == 0 or n == args.fit_updates or expired:
            save_pt(latest, dict(arm=arm, init_sha256=FROZEN["A3"], data_sha256=data_hash,
                                 updates=n, state=model.state_dict(), optimizer=optimizer.state_dict()))
            progress(args, "fit-" + arm, n, args.fit_updates)
            print(f"fit {arm}: {n}/{args.fit_updates} CE={loss_total:.4f}", flush=True)
        if expired:
            raise BudgetElapsed
    check_budget(args)
    valid = label_metrics(validation, model, device, args.batch_size)
    train_seeds = dataset["old_train_seeds"] + (dataset["new_train_seeds"] if arm == "B1" else [])
    save_pt(path, dict(schema=RAW_SCHEMA, arm=arm, vocab_sha256=vocab,
                       architecture="attention", width=64, layers=2, updates=n,
                       state={k: v.cpu() for k, v in model.state_dict().items()},
                       train_seeds=sorted(train_seeds), validation_seeds=dataset["validation_seeds"],
                       init_sha256=FROZEN["A3"], data_sha256=data_hash))
    result = dict(updates=n, parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_sha256=digest(path), validation=valid)
    write_json(report, result)
    return model.cpu().eval(), result


def dagger(args, vocab, original, initial):
    teacher = Teacher(args)
    audit_path = args.out / "audit.json"
    if audit_path.exists():
        verified = read(audit_path)
    else:
        cpu = Teacher(args, "cpu") if args.teacher_device == "cuda" else teacher
        verified = audit(args, cpu, teacher if args.teacher_device == "cuda" else None)
        write_json(audit_path, verified)
        del cpu
    if verified["status"] != "passed" or not verified["checks"] or not all(c["passed"] for c in verified["checks"]):
        raise RuntimeError("Teacher audit did not pass")
    # Reuse exact original data; do not infer source identity from filenames alone.
    latest = torch.load(args.source / "A3-latest.pt", map_location="cpu", weights_only=True)
    if latest["data_sha256"] != canonical_hash(original) or latest["updates"] != 4096:
        raise ValueError("AR1 corpus does not match its training checkpoint")
    del latest
    train_paths = source_paths(args, original, "train")
    val_paths = source_paths(args, original, "val")
    powers = load_policy(args.init, vocab).power_ids
    initial.to(args.student_device).eval()
    train_paths["a3"] = collect_cohort(args, "train-a3", args.prefix + "S", args.collect_count, teacher, initial)
    val_paths["a3"] = collect_cohort(args, "validate-a3", args.prefix + "VS", args.validation_count, teacher, initial)
    initial.cpu()
    del teacher
    if args.student_device == "cuda":
        torch.cuda.empty_cache()
    train, th, tg, ts = load_corpus(train_paths, powers)
    validation, vh, vg, vs = load_corpus(val_paths, powers)
    old_ts, old_vs = set(original["train_seeds"]), set(original["validation_seeds"])
    new_ts = {f"{args.prefix}S{i:06X}" for i in range(args.collect_count)}
    new_vs = {f"{args.prefix}VS{i:06X}" for i in range(args.validation_count)}
    assert_disjoint(old_ts, old_vs, new_ts, new_vs, evaluation_seeds(args),
                    [f"AR2E{i:06X}" for i in range(2048)], [f"AR1E{i:06X}" for i in range(256)])
    if ts != old_ts | new_ts or vs != old_vs | new_vs:
        raise ValueError("Unexpected continuation corpus seeds")
    dataset = dict(train_hashes=th, val_hashes=vh, train_labels=dict(tg), validation_labels=dict(vg),
                   old_train_seeds=sorted(old_ts), new_train_seeds=sorted(new_ts), validation_seeds=sorted(vs))
    path = args.out / "dataset.json"
    if path.exists() and read(path) != dataset:
        raise ValueError("Continuation corpus changed on resume")
    write_json(path, dataset)
    training, models = {}, {"A3": initial}
    for arm in CONTINUATION:
        models[arm], training[arm] = fit_continuation(args, arm, initial, train, validation, vocab, dataset)
    del train, validation
    evaluation, comparisons = evaluate(args, models, (("B0", "B1"), ("A3", "B0"), ("A3", "B1")))
    return dict(audit=verified["status"], dataset=dict(train_labels=dict(tg), validation_labels=dict(vg)),
                training=training, evaluation=evaluation, comparisons=comparisons,
                primary_comparison="B1_minus_B0")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("confirm", "dagger"), required=True)
    for name in ("source", "payload", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--student-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--eval-count", type=int)
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--collect-count", type=int, default=128)
    parser.add_argument("--validation-count", type=int, default=32)
    parser.add_argument("--fit-updates", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.prefix = "AR2" if args.mode == "confirm" else "AR3"
    if args.eval_count is None:
        args.eval_count = 2048 if args.mode == "confirm" else 512
    if (min(args.envs, args.eval_count, args.collect_count, args.validation_count, args.fit_updates,
            args.batch_size) < 1 or args.batch_size % 4 or not isfinite(args.max_hours) or args.max_hours < 0):
        parser.error("Invalid follow-up budget")
    for name in ("source", "payload", "upstream", "game_bin", "dotnet"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    if args.out == args.source or args.source in args.out.parents:
        parser.error("Follow-up output must not modify AR1")
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    args.teacher_device = args.student_device
    args.audit_count, args.combat_stride, args.engine_timeout = 4, 3, 45
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools")]
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    source_manifest, dataset, models = verify_source(args, vocab)
    plan = dict(schema="entity-followup-v1", mode=args.mode, source_manifest_sha256=canonical_hash(source_manifest),
                source_dataset_sha256=canonical_hash(dataset), frozen_checkpoints=FROZEN,
                source_audit_sha256=digest(args.source / "audit.json"), driver_sha256=digest(Path(__file__)),
                vocabulary_sha256=vocab, evaluation="greedy", fit_lr=LR, sample_quarters=CONTINUATION,
                config={k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "max_hours"})
    # Tuples round-trip through JSON as lists.
    plan = json.loads(json.dumps(plan))
    args.out.mkdir(parents=True, exist_ok=True)
    args.deadline = monotonic() + 3600 * args.max_hours if args.max_hours else None
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("Follow-up manifest changed; use the same budget/code")
        if not manifest.exists():
            write_json(manifest, plan)
        try:
            if args.mode == "confirm":
                evaluation, comparisons = evaluate(args, models, (("A2", "A3"),))
                result = dict(evaluation=evaluation, comparisons=comparisons,
                              audit="source_passed_not_new_mutation_test", primary_comparison="A3_minus_A2")
            else:
                result = dagger(args, vocab, dataset, models["A3"])
            result.update(status="complete", primary_metric="whole_run_wins", eval_prefix=args.prefix + "E",
                          planned_seeds=args.eval_count, plan=plan)
            write_json(args.out / "summary.json", result)
            write_json(args.out / "progress.json", dict(status="complete"))
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            p = args.out / "progress.json"
            write_json(p, dict(read(p) if p.exists() else {}, status="paused"))
            print("Time budget reached; resume same manifest.", flush=True)
        except BaseException:
            p = args.out / "progress.json"
            write_json(p, dict(read(p) if p.exists() else {}, status="failed"))
            raise


if __name__ == "__main__":
    main()
