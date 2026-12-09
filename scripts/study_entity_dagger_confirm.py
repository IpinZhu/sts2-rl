"""AR4 independent frozen-weight confirmation of the AR3 DAgger result."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import torch

from scripts.study_teacher_guidance import BudgetElapsed, digest, read
from scripts.train_alphadefect_ppo import run_lock, write_json
from sts2_rl.student import vocabulary_hash


AR3_DRIVER_SHA = "d5256cabfa857c6fb436a2bf202c5ffaaffd14c349d7e49f9439fb2e38efd1d5"
FROZEN_AR4 = {
    "A3": "03961374d6188a6de4775fde26c591cb46f05d8a4ae86e8459f05078ca25d414",
    "B0": "390beb9c7911f40aa5b896ea33c2732de28f8d8128ff2d04835e4a53ea49b9ed",
    "B1": "c059020d11032ee3e929c11c2c7a22513ef675495feb6a86e55ae4da9ebc2514",
}
ORIGINAL_ENGINE_SHA = "09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5"
AUDIT_ENGINE_SHA = "b5acf53db717ff244741ee1b45e9fd49033ecf9ed1e65cb178607d4ca69da5e5"
SOURCE_AR1 = {
    "source_manifest_sha256": "5d106e1786446deaf2923c6985c7a425395654768cadea45bbf1df50ac7c575d",
    "source_dataset_sha256": "118affcd79fbacddcf90e65c6893b185fce4f6a2c0b1eae63c0405830619a554",
    "source_audit_sha256": "ef589fb6c18ee8cf5dfcb5ea4e021a09542c9e878caa6a6d6ba106577d452bc8",
}


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_driver(source):
    path = source.parent / f"driver-{AR3_DRIVER_SHA}.py"
    if digest(path) != AR3_DRIVER_SHA:
        raise ValueError("AR3 training driver differs from the frozen result")
    spec = importlib.util.spec_from_file_location("_frozen_ar3_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_ar3_report(plan, report, audit):
    cfg = plan["config"]
    expected = dict(mode="dagger", prefix="AR3", eval_count=512, collect_count=128,
                    validation_count=32, fit_updates=4096, batch_size=64, audit_count=4,
                    qualification_seeds=8, combat_stride=3)
    if (plan["schema"] != "entity-followup-v1" or plan["driver_sha256"] != AR3_DRIVER_SHA
            or report["plan"] != plan or any(cfg.get(k) != v for k, v in expected.items())
            or report["status"] != "complete" or report["audit"] != "passed"
            or report["audit_protocol"] != "isolated-inplace-audit-v1"
            or report["audit_engine_info"] != cfg["audit_engine_info"]
            or cfg["audit_engine_info"]["training_engine_sha256"] != ORIGINAL_ENGINE_SHA
            or cfg["audit_engine_info"]["audit_engine_sha256"] != AUDIT_ENGINE_SHA
            or any(plan[k] != v for k, v in SOURCE_AR1.items())
            or report["eval_prefix"] != "AR3E" or report["planned_seeds"] != 512
            or report["primary_comparison"] != "B1_minus_B0"
            or report["primary_metric"] != "whole_run_wins" or plan["evaluation"] != "greedy"
            or plan["fit_lr"] != 1e-4 or plan["sample_quarters"] != {"B0": [2, 2, 0], "B1": [2, 1, 1]}
            or audit["status"] != "passed" or len(audit["checks"]) != 8 or not all(c["passed"] for c in audit["checks"])):
        raise ValueError("Source is not the completed qualified AR3 experiment")
    for arm in ("B0", "B1"):
        row = report["training"][arm]
        if row["updates"] != 4096 or row["parameters"] != 387521 or row["checkpoint_sha256"] != FROZEN_AR4[arm]:
            raise ValueError(f"AR3 checkpoint differs: {arm}")
    for arm, wins in (("A3", 111), ("B0", 131), ("B1", 182)):
        row = report["evaluation"][arm]
        if row["complete"] != 512 or row["unknown"] != 0 or row["outcomes"]["won"] != wins:
            raise ValueError(f"AR3 reported result differs: {arm}")


def verify_seeds(ar1, ar3, eval_count):
    old_train, old_val = set(ar1["train_seeds"]), set(ar1["validation_seeds"])
    new_train = {f"AR3S{i:06X}" for i in range(128)}
    new_val = {f"AR3VS{i:06X}" for i in range(32)}
    if (set(ar3["old_train_seeds"]) != old_train or set(ar3["new_train_seeds"]) != new_train
            or set(ar3["validation_seeds"]) != old_val | new_val):
        raise ValueError("AR3 corpus seeds differ from the planned data")
    groups = [old_train, old_val, new_train, new_val,
              {f"AR1E{i:06X}" for i in range(256)}, {f"AR2E{i:06X}" for i in range(2048)},
              {f"AR3E{i:06X}" for i in range(512)}, {f"AR3Q{i:06X}" for i in range(8)},
              {f"AR3A{i:06X}" for i in range(4)}, {f"AR4E{i:06X}" for i in range(eval_count)}]
    seen = set()
    for group in groups:
        if seen & group:
            raise ValueError("AR4 seed collision")
        seen |= group
    return old_train, new_train, old_val | new_val


def load_sources(args, vocab, driver):
    ar1_manifest, ar1, models = driver.verify_source(args, vocab)
    source = args.dagger_source
    plan, report, audited = (read(source / name) for name in ("manifest.json", "summary.json", "audit.json"))
    verify_ar3_report(plan, report, audited)
    if (ar1_manifest["engine_sha256"] != ORIGINAL_ENGINE_SHA
            or plan["source_manifest_sha256"] != canonical_hash(ar1_manifest)
            or plan["source_dataset_sha256"] != canonical_hash(ar1)
            or plan["source_audit_sha256"] != digest(args.source / "audit.json")
            or plan["vocabulary_sha256"] != vocab or plan["frozen_checkpoints"] != driver.FROZEN):
        raise ValueError("AR3 source provenance differs from AR1")
    info = plan["config"]["audit_engine_info"]
    driver.validate_qualified_report(SimpleNamespace(out=source, audit_engine_info=info,
                                                      qualification_seeds=8, audit_count=4), audited)
    dataset = read(source / "dataset.json")
    old_train, new_train, validation = verify_seeds(ar1, dataset, args.eval_count)
    data_hash = canonical_hash(dataset)
    policies = {"A3": models["A3"]}
    for arm in ("B0", "B1"):
        model, ck = driver.load_entity(source / f"{arm}.pt", arm, vocab, FROZEN_AR4[arm])
        expected_train = old_train | new_train if arm == "B1" else old_train
        if (ck["updates"] != 4096 or ck["init_sha256"] != FROZEN_AR4["A3"]
                or ck["data_sha256"] != data_hash or set(ck["train_seeds"]) != expected_train
                or set(ck["validation_seeds"]) != validation):
            raise ValueError(f"Checkpoint training metadata differs: {arm}")
        policies[arm] = model
    provenance = dict(ar1_manifest_sha256=canonical_hash(ar1_manifest),
                      ar3_manifest_sha256=canonical_hash(plan),
                      ar3_summary_sha256=digest(source / "summary.json"),
                      ar3_dataset_sha256=data_hash, ar3_driver_sha256=AR3_DRIVER_SHA,
                      ar3_audit_sha256=digest(source / "audit.json"),
                      ar3_qualification_sha256=digest(source / "engine-qualification.json"))
    return policies, provenance


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "dagger-source", "payload", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--student-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--eval-count", type=int, default=2048)
    parser.add_argument("--max-hours", type=float, default=6)
    args = parser.parse_args()
    if min(args.envs, args.eval_count) < 1 or not isfinite(args.max_hours) or args.max_hours < 0:
        parser.error("Invalid evaluation budget")
    for name in ("source", "dagger_source", "payload", "upstream", "game_bin", "dotnet"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    if any(args.out == p or p in args.out.parents for p in (args.source, args.dagger_source)):
        parser.error("AR4 output must not modify source experiments")
    args.prefix, args.engine_timeout, args.combat_stride = "AR4", 45, 3
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools")]
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    driver = frozen_driver(args.dagger_source)
    models, provenance = load_sources(args, vocab, driver)
    plan = dict(schema="entity-dagger-replication-v1", checkpoints=FROZEN_AR4,
                engine_sha256=ORIGINAL_ENGINE_SHA, vocabulary_sha256=vocab,
                provenance=provenance, driver_sha256=digest(Path(__file__)),
                evaluation="greedy", eval_prefix="AR4E", planned_seeds=args.eval_count,
                envs=args.envs, student_device=args.student_device, engine_timeout=args.engine_timeout,
                primary_comparison="B1_minus_B0", primary_metric="whole_run_wins")
    args.out.mkdir(parents=True, exist_ok=True)
    args.deadline = monotonic() + 3600 * args.max_hours if args.max_hours else None
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("AR4 manifest changed; use the same code and parameters")
        if not manifest.exists():
            write_json(manifest, plan)
        try:
            evaluation, comparisons = driver.evaluate(args, models, (("B0", "B1"), ("A3", "B1"), ("A3", "B0")))
            result = dict(status="complete", audit="source_qualified_not_new_mutation_test",
                          evaluation=evaluation, comparisons=comparisons, plan=plan,
                          primary_comparison=plan["primary_comparison"], primary_metric=plan["primary_metric"],
                          eval_prefix=plan["eval_prefix"], planned_seeds=args.eval_count)
            write_json(args.out / "summary.json", result)
            write_json(args.out / "progress.json", dict(status="complete"))
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            path = args.out / "progress.json"
            write_json(path, dict(read(path) if path.exists() else {}, status="paused"))
            print("Time budget reached; resume same manifest.", flush=True)
        except BaseException:
            path = args.out / "progress.json"
            write_json(path, dict(read(path) if path.exists() else {}, status="failed"))
            raise


if __name__ == "__main__":
    main()
