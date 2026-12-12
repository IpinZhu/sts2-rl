"""AR14: frozen confirmation of the AR13 gradient ablation on new seeds."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import copy
from hashlib import sha256
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic


AR13_SHA = "389dc644c6a27630cd8a6a2e7630a2789c2cbf5290a26228313654929c175cc8"
FROZEN = {
    "J1": "4b5fb01547a3b5202b8e6c9e968de1042a7daa99bca276e1877a10b1fc5fd133",
    "F2": "3ed7a039ade5c6562383eeadeaf4fdbaacf914d5654966548e6543d32932edce",
    "G2": "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce",
}
COUNT = 4096
CONTRASTS = (("F2", "G2"), ("J1", "G2"), ("J1", "F2"))
PRIOR = ("source", "dagger-source", "replication-source", "ar5-source", "ar6-source",
         "ar7-dagger", "ar7-ppo", "ar8-confirm", "ar8-diagnose", "low-source", "high-source",
         "ar9-compare", "ar10-source", "corpus-source", "ppo-source", "replay-source",
         "hybrid-source", "ar11-compare", "ar12-source", "fixed-source", "project-source",
         "ar13-compare")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_ar13(path):
    if digest(path) != AR13_SHA:
        raise ValueError("AR13 driver differs")
    spec = importlib.util.spec_from_file_location("_frozen_ar13", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_report(report):
    """Pin reported evidence; a second check reconstructs the entire report."""
    expected = dict(status="complete", schema="entity-ar13-gradient-comparison-v1",
                    primary_comparison="G2_minus_F2", primary_metric="whole_run_wins",
                    eval_prefix="AR13E", planned_seeds=1024, baseline_source="fixed",
                    baseline_repeated_known_disagreements=0)
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("AR13 comparison header differs")
    for arm, w, a2, a3 in (("J1", 502, 826, 631), ("F2", 495, 822, 617), ("G2", 513, 853, 638)):
        row = report["evaluation"][arm]
        if (row["complete"], row["unknown"], row["outcomes"], row["act2"], row["act3"]) != (
                1024, 0, {"won": w, "lost": 1024-w}, a2, a3):
            raise ValueError(f"AR13 outcome differs: {arm}")
    for arm, w, n, conflict, projected in (("F2", 164, 196925, 647, 0), ("G2", 179, 200700, 623, 623)):
        row = report["training"][arm]
        exp = dict(checkpoint_sha256=FROZEN[arm], parameters=387521, updates=12, actor_updates=10,
                   actor_optimizer_steps=1280, interactions=n, optimization_samples=98304,
                   teacher_samples=81920, outcomes={"won": w, "lost": 384-w})
        if any(row.get(k) != v for k, v in exp.items()):
            raise ValueError(f"AR13 training differs: {arm}")
        g = row["gradient"]
        if (g["steps"], g["defined_cosines"], g["conflicts"], g["projected_steps"],
                g["global_clipped_steps"]) != (1280, 1280, conflict, projected, 1280):
            raise ValueError(f"AR13 gradient receipt differs: {arm}")
    pairs = {
        "G2_minus_F2": ((159, 141), (92, 61), (152, 131)),
        "G2_minus_J1": ((152, 141), (85, 58), (131, 124)),
        "F2_minus_J1": ((144, 151), (78, 82), (124, 138)),
    }
    for name, metrics in pairs.items():
        for metric, (g, l) in zip(("wins", "act2", "act3"), metrics, strict=True):
            r = report["comparisons"][name][metric]
            if tuple(r[k] for k in ("complete_pairs", "unknown_pairs", "gained", "lost")) != (1024, 0, g, l):
                raise ValueError(f"AR13 paired outcome differs: {name}/{metric}")


def verify_seed_isolation(dataset, prior_dagger_seeds):
    new = {f"AR14E{i:06X}" for i in range(COUNT)}
    prior = set(dataset["old_train_seeds"] + dataset["new_train_seeds"] + dataset["validation_seeds"])
    prior.update(prior_dagger_seeds)
    prior.update(f"AR13PT{i:06X}" for i in range(384))
    prior.update(f"AR13E{i:06X}" for i in range(1024))
    if new & prior:
        raise ValueError("AR14 holdout seed collision")


def verify_archived_comparison(args, ar13, driver, ar9, ar11, ar12, vocab, provenance, cfg, dataset):
    """Run the frozen AR13 compare in a temporary, new AR14 directory.

    AR13 compare checks both manifests, final states, exports, history,
    per-arm evaluations and repeated baseline. Never writes to source runs.
    """
    path = args.ar13_compare / "summary.json"
    report = read(path)
    verify_report(report)
    with TemporaryDirectory(prefix="verify-ar13-", dir=args.out) as temp:
        audit_args = copy(args)
        audit_args.out = Path(temp)
        with redirect_stdout(io.StringIO()):
            ar13.compare(audit_args, driver, ar9, ar11, ar12, vocab, provenance, cfg, dataset)
        if read(audit_args.out / "summary.json") != report:
            raise ValueError("AR13 saved comparison differs from reconstructed runs")
    return report


def load_sources(args, vocab):
    ar13 = frozen_ar13(args.fixed_source.parent / f"driver-{AR13_SHA}.py")
    for root in (args.project_source, args.ar13_compare):
        if digest(root.parent / f"driver-{AR13_SHA}.py") != AR13_SHA:
            raise ValueError("AR13 source driver differs")
    driver, _, ar9, ar11, ar12, initial, dataset, replay, cfg, provenance = ar13.load_sources(
        args, vocab, False)
    if replay is not None:
        raise ValueError("Unexpected training data in frozen confirmation")
    args.out.mkdir(parents=True, exist_ok=True)
    report = verify_archived_comparison(args, ar13, driver, ar9, ar11, ar12, vocab,
                                        provenance, cfg, dataset)
    verify_seed_isolation(dataset, read(args.dagger_source / "dataset.json")["new_train_seeds"])
    if ar13.J1_SHA != FROZEN["J1"] or ar12.FROZEN["J1"] != FROZEN["J1"]:
        raise ValueError("J1 checkpoint provenance differs")
    models = {"J1": initial}
    sources = {}
    for mode, arm in (("fixed", "F2"), ("project", "G2")):
        root = getattr(args, mode + "_source")
        ckpath = root / f"{arm}.pt"
        if digest(ckpath) != FROZEN[arm]:
            raise ValueError(f"AR13 checkpoint differs: {arm}")
        model, ck = driver.load_entity(ckpath, arm, vocab, FROZEN[arm])
        plan = read(root / "manifest.json")
        if (ck["init_sha256"] != FROZEN["J1"] or ck["updates"] != 12
                or ck["training_plan_sha256"] != canonical(plan)):
            raise ValueError(f"AR13 checkpoint metadata differs: {arm}")
        models[arm] = model
        sources[mode] = dict(manifest_sha256=canonical(plan),
                             summary_sha256=digest(root / "summary.json"),
                             history_sha256=digest(root / "training-history.json"),
                             fit_sha256=digest(root / f"{arm}-fit.json"))
    return driver, ar11, ar12, models, dict(
        provenance, ar13_driver_sha256=AR13_SHA, ar13=sources,
        ar13_comparison_sha256=digest(args.ar13_compare / "summary.json")), report


def main():
    p = ArgumentParser(description=__doc__)
    for k in (*PRIOR, "payload", "upstream", "game-bin", "dotnet", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--max-hours", type=float, default=6.)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours < 0:
        p.error("Invalid time budget")
    for k in (*PRIOR, "payload", "upstream", "game-bin", "dotnet"):
        name = k.replace("-", "_")
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    protected = [getattr(args, k.replace("-", "_")) for k in PRIOR]
    if any(args.out == r.parent or r.parent in args.out.parents or args.out in r.parents for r in protected):
        p.error("AR14 cannot overwrite source experiments")
    args.prefix, args.eval_count = "AR4", 2048
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = 4, 45, 3
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream/"python"), str(args.upstream/"tools"), str(args.payload)]
    import torch
    from sts2_rl.student import vocabulary_hash
    from scripts.study_teacher_guidance import BudgetElapsed
    from scripts.train_alphadefect_ppo import run_lock, write_json
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        progress = args.out/"progress.json"
        try:
            driver, ar11, ar12, models, provenance, report = load_sources(args, vocab)
            torch.zeros(1, device="cuda")
            torch.cuda.synchronize()
            print("AR14 source, archive, seed and CUDA verification passed.", flush=True)
            if args.preflight:
                return
            plan = dict(schema="entity-ar14-frozen-gradient-confirm-v1", driver_sha256=digest(Path(__file__)),
                        source_provenance=provenance, checkpoints=FROZEN, vocabulary_sha256=vocab,
                        audit="source_qualified_not_new_mutation_test", evaluation="greedy",
                        eval_prefix="AR14E", planned_seeds=COUNT, envs=4, engine_timeout=45,
                        primary_comparison="G2_minus_F2", primary_metric="whole_run_wins")
            ar11.checked_write(args.out/"manifest.json", plan, write_json)
            args.prefix, args.eval_count = "AR14", COUNT
            args.deadline = monotonic() + 3600*args.max_hours if args.max_hours else None
            e, c = driver.evaluate(args, models, CONTRASTS)
            result = dict(status="complete", plan=plan, evaluation=e, comparisons=c,
                          approx_complete_pair_95ci_pp=ar12.paired_ci(c),
                          primary_comparison=plan["primary_comparison"], primary_metric=plan["primary_metric"],
                          eval_prefix="AR14E", planned_seeds=COUNT,
                          ar13_gradient={a:report["training"][a]["gradient"] for a in ("F2","G2")})
            write_json(args.out/"summary.json", result)
            write_json(progress, dict(status="complete"))
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            write_json(progress, dict(read(progress) if progress.exists() else {}, status="paused"))
            print("Budget reached; resume the same manifest.", flush=True)
        except BaseException:
            if not args.preflight:
                write_json(progress, dict(read(progress) if progress.exists() else {}, status="failed"))
            raise


if __name__ == "__main__":
    main()
