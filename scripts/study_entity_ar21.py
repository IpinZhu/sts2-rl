"""Replay AR20 with G2 outside Act 2 and frozen Old/Fresh inside Act 2."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic


ARMS = ("G2", "Old_act2", "Fresh_act2")
FULL = ("G2", "Old", "Fresh")
BATCH = 4
SEEDS = [f"AR20E{i:06X}" for i in range(512)]
REPORTED = {"G2": (284, 432, 355), "Old": (291, 445, 360), "Fresh": (262, 426, 342)}
CHECKPOINTS = {
    "Old": "d32b142ab8a484b56170e7c9c6c7a4dac5c0e3adbe353675353a6ea3d1ba19bf",
    "Fresh": "50c916ea33a35f14845991bcdb8ba388015a6e55d0042b6193186c3984b74864",
}
PRIMARY = "Fresh_act2_minus_Old_act2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def archived_ar20(root):
    report, plan = read(root / "summary.json"), read(root / "manifest.json")
    expected = dict(schema="entity-ar20-act2-distill-v1", eval_seeds=SEEDS, envs=BATCH, steps=2048,
                    primary_comparison="Fresh_minus_Old", primary_metric="whole_run_wins")
    if (report["status"] != "complete" or report["plan"] != plan
            or any(plan.get(key) != value for key, value in expected.items())):
        raise ValueError("Expected the completed AR20 512-seed comparison")
    for arm, expected_hash in CHECKPOINTS.items():
        if report["trained_checkpoints"][arm]["checkpoint_sha256"] != expected_hash:
            raise ValueError(f"Expected the reported AR20 weights for {arm}")
    sha = plan["driver_sha256"]
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid AR20 driver digest")
    path = root.parent / f"driver-{sha}.py"
    if digest(path) != sha:
        raise ValueError("AR20 driver differs from archived manifest")
    spec = importlib.util.spec_from_file_location("_frozen_ar20", path)
    ar20 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ar20
    spec.loader.exec_module(ar20)
    return ar20, plan, report


def read_archive(root, driver, ar20, plan, report):
    archive = {}
    for arm in FULL:
        rows = []
        sha = plan["init_sha256"] if arm == "G2" else CHECKPOINTS[arm]
        for offset in range(0, len(SEEDS), BATCH):
            batch = read(root / f"eval-{arm}" / f"{offset:06d}.json")
            if batch["checkpoint"] != sha or [r["seed"] for r in batch["runs"]] != SEEDS[offset:offset+BATCH]:
                raise ValueError(f"Wrong AR20 archive batch: {arm}/{offset}")
            rows.extend(batch["runs"])
        archive[arm] = rows
    evaluation, pairs = driver.summarize(archive, SEEDS, ar20.CONTRASTS)
    if evaluation != report["evaluation"]:
        raise ValueError("AR20 archive does not reproduce its reported evaluation")
    for arm, (wins, act2, act3) in REPORTED.items():
        if (evaluation[arm]["outcomes"], evaluation[arm]["act2"], evaluation[arm]["act3"]) != (
                {"won": wins, "lost": len(SEEDS) - wins}, act2, act3):
            raise ValueError(f"Expected the reported AR20 outcomes for {arm}")
    for name, metrics in pairs.items():
        for metric, counts in metrics.items():
            original = report["comparisons"][name][metric]
            if any(original[k] != v for k, v in counts.items()):
                raise ValueError(f"AR20 pairing differs: {name}/{metric}")
    return {arm: {r["seed"]: r for r in rows} for arm, rows in archive.items()}


class Act2Policy:
    """Adapt a frozen student to the AR19 masked candidate score interface."""

    def __init__(self, model):
        self.model = model

    def probabilities(self, obs):
        import torch
        from sts2_rl.entity_student import collate_public, public_position

        if any(int(o.act) != 1 for o in obs):
            raise ValueError("Frozen alternate requested outside Act 2")
        with torch.inference_mode():
            features = collate_public([public_position(o) for o in obs])
            device = next(self.model.parameters()).device
            logits = self.model(*(x.to(device) for x in features)).float().cpu()
        # Raw logits preserve ordering and tie handling. Only legal candidates enter AR19.
        return [row[:int(o.num_actions)].tolist() for o, row in zip(obs, logits, strict=True)]


def compare(ar19, arms, archive):
    seeds = list(archive["G2"])
    excluded = {arm: {} for arm in ARMS}
    coverage = {}
    for arm in ARMS:
        for seed in seeds:
            reason = ar19.qualification(arms["G2"][seed], arms[arm][seed], archive["G2"][seed])
            if reason:
                excluded[arm][seed] = reason
        traces = [r["trace"] for s, r in arms[arm].items() if s not in excluded[arm]]
        coverage[arm] = dict(
            excluded=dict(Counter(excluded[arm].values())),
            excluded_examples=dict(list(excluded[arm].items())[:5]),
            seeds_with_changes=sum(t["first_override"] is not None for t in traces),
            changes={k: sum(t["changes"][k] for t in traces) for k in ("combat", "strategy")})
    comparisons = {}
    entrants = [s for s in seeds if archive["G2"][s]["act"] >= 1]
    for before, after in (
            ("Old_act2", "Fresh_act2"), ("G2", "Fresh_act2"), ("G2", "Old_act2"),
            ("Fresh", "Fresh_act2"), ("Old", "Old_act2")):
        valid = [s for s in seeds if all(s not in excluded.get(x, {}) for x in (before, after))]
        ref = {s: arms[before][s]["row"] for s in valid} if before in arms else archive[before]
        alt = {s: arms[after][s]["row"] for s in valid}
        effects = {}
        for metric in ("wins", "act3"):
            if metric == "wins":
                value = lambda r: int(r["outcome"] == "won")
            else:
                value = lambda r: int(r["act"] >= 2)
            diffs = {s: value(alt[s]) - value(ref[s]) for s in valid}
            effects[metric] = ar19.effect(list(diffs.values()), len(seeds))
            if before in arms:
                # A common subset defined by the frozen, pre-intervention policy.
                effects[f"{metric}_among_act2_entrants"] = ar19.effect(
                    [diffs[s] for s in entrants if s in diffs], len(entrants))
        comparisons[f"{after}_minus_{before}"] = effects
    return dict(control_archive_exact=len(seeds) - len(excluded["G2"]),
                planned_act2_entries=len(entrants), coverage=coverage, comparisons=comparisons)


def run_batches(args, ar19, ar20, driver, archive, run_batch, plan):
    from scripts.study_teacher_guidance import check_budget

    root = args.out
    tag = ar19.fingerprint(plan)
    manifest = root / "manifest.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("AR21 plan differs. Resume with the original launcher.")
    if not manifest.exists():
        ar19.save(manifest, plan)
    arms = {arm: {} for arm in ARMS}
    checked = False
    for offset in range(0, len(SEEDS), BATCH):
        seeds = SEEDS[offset:offset + BATCH]
        for arm in ARMS:
            ar20.progress(args, f"eval-{arm}", offset, len(SEEDS))
            check_budget(args)
            folder = root / f"eval-{arm}"
            folder.mkdir(exist_ok=True)
            path = folder / f"{offset:06d}.json"
            if path.exists():
                cache = read(path)
                if (cache["plan"] != tag or cache["arm"] != arm or cache["offset"] != offset
                        or cache["checksum"] != ar19.fingerprint(cache["records"])):
                    raise ValueError(f"Invalid AR21 cache: {path}")
                records = cache["records"]
            else:
                records = run_batch(arm, offset, seeds)
            for seed, record in zip(seeds, records, strict=True):
                ar19.validate_record(record, ar19.G if arm == "G2" else ar19.J, seed)
            if not path.exists():
                ar19.save(path, dict(plan=tag, arm=arm, offset=offset, records=records,
                                     checksum=ar19.fingerprint(records)))
            arms[arm].update(zip(seeds, records, strict=True))
        done = offset + len(seeds)
        if not checked:
            for arm in ARMS:
                for seed, record in arms[arm].items():
                    reason = ar19.qualification(arms["G2"][seed], record, archive["G2"][seed])
                    if reason:
                        raise RuntimeError(f"AR21 pilot mismatch: {arm}/{seed}: {reason}")
            checked = all(
                any(sum(r["trace"]["queries"].values()) for r in arms[arm].values()) for arm in ARMS[1:]
            )
            if checked:
                ar19.save(root / f"ready-{args.attempt}.json", dict(attempt=args.attempt, pilot_seeds=done))
            elif done == 16:
                raise RuntimeError("Pilot did not exercise Act 2")
        if done % 32 == 0:
            print(f"Verified evaluation batches through {done}/{len(SEEDS)} seeds", flush=True)
    rows = {arm: [record["row"] for record in results.values()] for arm, results in arms.items()}
    evaluation, _ = driver.summarize(rows, SEEDS, ())
    return dict(status="complete", plan=plan, evaluation=evaluation, **compare(ar19, arms, archive))


def experiment(args, ar19, ar20, parent, stable, stable_manifest, source_plan, source_report):
    import torch
    from scripts.study_teacher_guidance import check_visible
    from sts2_rl.student import vocabulary_hash

    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    if (vocab != source_plan["vocab_sha256"] or vocab != stable_manifest["vocabulary_sha256"]
            or source_plan["init_sha256"] != ar19.G2_SHA
            or digest(args.ar19_source / "summary.json") != source_plan["source_ar19_sha256"]
            or digest(args.holdout_source / "summary.json") != parent["ar18_summary_sha256"]):
        raise ValueError("AR21 sources differ from those used for AR20")
    exact = stable.load_exact(args.exact_source)
    ar16 = exact.load_ar16(args.ar16_source)
    driver, frozen, _, old = exact.load_evaluation(args, ar16, vocab)
    probe = stable.select_probe(args.exact_source, ar16.SEEDS, old)
    dll, qualification = stable.qualified_trial_dll(args.trial_source, probe)
    if qualification != stable_manifest["qualification_sha256"] or digest(dll) != source_plan["engine_sha256"]:
        raise ValueError("Qualified engine differs from AR20")

    archive = read_archive(args.ar20_source, driver, ar20, source_plan, source_report)
    g2 = frozen["G2"].to(args.student_device).eval().requires_grad_(False)
    del frozen, old
    evaluator = driver.evaluate.__globals__["evaluate_cohort"]
    rollout = evaluator.__globals__["rollout"]
    engines = evaluator.__globals__["Engines"]
    alternatives = {}
    for name, sha in CHECKPOINTS.items():
        model, _ = driver.load_entity(args.ar20_source / f"{name}.pt", name, vocab, sha)
        model.to(args.student_device).eval().requires_grad_(False)
        alternatives[f"{name}_act2"] = Act2Policy(model)
    plan = dict(schema="entity-ar21-frozen-act2-v1", driver_sha256=digest(Path(__file__)),
                ar20_summary_sha256=digest(args.ar20_source / "summary.json"),
                archive_sha256=ar19.fingerprint(archive), checkpoints=dict(G2=ar19.G2_SHA, **CHECKPOINTS),
                engine_sha256=source_plan["engine_sha256"], vocabulary_sha256=vocab, seed_prefix="AR20E",
                planned_seeds=len(SEEDS), envs=BATCH, arms=list(ARMS), evaluation="greedy",
                primary_comparison=PRIMARY, primary_metric="whole_run_wins")

    def run_batch(arm, offset, seeds):
        captured = {}
        trace_arm = ar19.G if arm == "G2" else ar19.J
        watched = ar19.instrument_rollout(rollout, trace_arm, alternatives.get(arm), check_visible,
                                         ar16.public_digest, captured)
        rows = stable.fresh_engine_batch(args, arm, offset, seeds, g2, watched, engines, dll)
        return [dict(row=r, trace=captured[r["seed"]]) for r in rows]

    result = run_batches(args, ar19, ar20, driver, archive, run_batch, plan)
    return dict(result, primary_comparison=PRIMARY, primary_metric="whole_run_wins",
                original_full_run_evaluation=source_report["evaluation"])


def main():
    early = ArgumentParser(add_help=False)
    for key in ("ar20-source", "ar19-source", "holdout-source"):
        early.add_argument("--" + key, type=Path, required=True)
    query, _ = early.parse_known_args()
    ar20, source_plan, source_report = archived_ar20(query.ar20_source.resolve(strict=True))
    ar19, parent = ar20.archived_ar19(query.ar19_source.resolve(strict=True))
    stable, stable_manifest, _ = ar19.load_stable_driver(query.holdout_source.resolve(strict=True))
    sources = tuple(dict.fromkeys((*stable.PRIOR, "exact-source", "trial-source", "holdout-source",
                                  "ar19-source", "ar20-source")))
    parser = ArgumentParser(description=__doc__)
    paths = (*sources, "payload", "upstream", "game-bin", "dotnet")
    for key in (*paths, "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--max-hours", type=float, default=6.)
    args = parser.parse_args()
    if not args.attempt.isalnum() or not math.isfinite(args.max_hours) or args.max_hours <= 0:
        parser.error("Invalid attempt ID or time budget")
    args.out = args.out.resolve()
    for name in paths:
        atr = name.replace("-", "_")
        value = getattr(args, atr).resolve(strict=True)
        setattr(args, atr, value)
        protected = value.parent if name in sources else value
        if args.out == protected or protected in args.out.parents or args.out in protected.parents:
            parser.error(f"AR21 output overlaps {name}")
    args.prefix, args.eval_count = "AR4", 2048
    args.teacher_device = args.student_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = BATCH, 45, 3
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools"), str(args.payload)]
    from scripts.study_teacher_guidance import BudgetElapsed
    from scripts.train_alphadefect_ppo import run_lock

    args.out.mkdir(parents=True, exist_ok=True)
    status = args.out / "progress.json"
    with run_lock(args.out):
        ar20.progress(args, "verify-sources", 0, 1)
        try:
            args.deadline = monotonic() + args.max_hours * 3600
            result = experiment(args, ar19, ar20, parent, stable, stable_manifest, source_plan, source_report)
            ar19.save(args.out / "summary.json", result)
            ar19.save(status, dict(status="complete", attempt=args.attempt))
        except BudgetElapsed:
            ar19.save(status, dict(read(status), status="paused"))
            print("AR21 paused. Relaunch with the same plan.", flush=True)
        except BaseException:
            ar19.save(status, dict(read(status), status="failed"))
            raise


if __name__ == "__main__":
    main()
