"""Replay AR16 samples through the frozen AR15 evaluator and original seed batches."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from copy import copy
from hashlib import sha256
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch


AR16_SHA = "f2da667ab2251cb01c4d7de65ff1d3a773010a672fd28555fdac20cf706b8da8"
BATCH_SIZE = 4
TERMINAL_FIELDS = ("seed", "outcome", "act", "floor")
PRIOR = (
    "source", "dagger-source", "replication-source", "ar5-source", "ar6-source",
    "ar7-dagger", "ar7-ppo", "ar8-confirm", "ar8-diagnose", "low-source",
    "high-source", "ar9-compare", "ar10-source", "corpus-source", "ppo-source",
    "replay-source", "hybrid-source", "ar11-compare", "ar12-source", "fixed-source",
    "project-source", "ar13-compare", "ar14-source", "fixed15-source",
    "balance15-source", "ar15-compare", "ar16-source",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_ar16(root):
    path = root.parent / f"driver-{AR16_SHA}.py"
    if digest(path) != AR16_SHA:
        raise ValueError("Original AR16 driver differs")
    spec = importlib.util.spec_from_file_location("_frozen_ar16", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_evaluation(args, ar16, vocab):
    ar15 = ar16.frozen_ar15(args.ar15_compare.parent / f"driver-{ar16.AR15_SHA}.py")
    for root in (args.fixed15_source, args.balance15_source):
        if digest(root.parent / f"driver-{ar16.AR15_SHA}.py") != ar16.AR15_SHA:
            raise ValueError("AR15 source driver differs")
    driver, _, ar9, ar11, ar12, ar13, g2, dataset, _, cfg, provenance = ar15.load_sources(args, vocab, False)
    compare_path = args.ar15_compare / "summary.json"
    report = read(compare_path)
    ar16.pin_report(report)
    with TemporaryDirectory(prefix="verify-ar15-", dir=args.out) as folder:
        audit = copy(args)
        audit.out = Path(folder)
        with redirect_stdout(io.StringIO()):
            ar15.compare(audit, driver, ar9, ar11, ar12, ar13, vocab, provenance, cfg, dataset)
        if read(audit.out / "summary.json") != report:
            raise ValueError("AR15 archive differs from recomputed comparison")
    if ar15.INIT_SHA != ar16.CHECKPOINTS["G2"]:
        raise ValueError("G2 checkpoint differs")
    sources = {"G2": args.fixed15_source, "F3": args.fixed15_source, "N3": args.balance15_source}
    models = {"G2": g2}
    for arm in ("F3", "N3"):
        model, _ = driver.load_entity(sources[arm] / f"{arm}.pt", arm, vocab, ar16.CHECKPOINTS[arm])
        models[arm] = model
    records = {arm: ar9.eval_rows(sources[arm], arm, ar16.SEEDS) for arm in ar16.ARMS}
    joined = {seed: {arm: records[arm][i] for arm in ar16.ARMS} for i, seed in enumerate(ar16.SEEDS)}
    return driver, models, sources, joined


def diagnose_previous(root, arms):
    summary = {}
    for arm in arms:
        fields = Counter()
        examples = []
        terminal_matches = 0
        decision_only = 0
        count = 0
        for path in sorted((root / f"replay-{arm}").glob("*.json")):
            for record in read(path):
                archived, actual = record["archived"], record["actual"]
                differences = [field for field in archived if archived[field] != actual.get(field)]
                fields.update(differences)
                count += 1
                terminal_matches += all(archived[k] == actual.get(k) for k in TERMINAL_FIELDS)
                decision_only += differences == ["decisions"]
                if differences and len(examples) < 2:
                    examples.append(dict(seed=record["seed"], fields=differences,
                                         archived=archived, actual=actual))
        summary[arm] = dict(records=count, terminal_matches=terminal_matches,
                            decisions_only_mismatches=decision_only, different_fields=dict(fields),
                            examples=examples)
    return summary


def original_blocks(seeds, selected):
    blocks = {}
    for offset in range(0, len(seeds), BATCH_SIZE):
        block = seeds[offset:offset+BATCH_SIZE]
        if selected.intersection(block):
            blocks[offset] = block
    return blocks


def candidate_trace(original_call, targets, allowed_resets, record_candidate, check_visible):
    """Observe the frozen evaluator's existing reset and step calls."""
    traces = {}
    slots = {}
    latest = {}
    resets = Counter()

    def traced_call(engine, requests, *args, **kwargs):
        engine_key = id(engine)
        for slot, req in requests.items():
            key = engine_key, slot
            op = req.get("op")
            if op == "reset":
                seed = req["seed"]
                if seed not in allowed_resets:
                    raise RuntimeError(f"Frozen evaluator reset a seed outside the uncached original batches: {seed}")
                resets[seed] += 1
                slots[key] = seed
                latest.pop(key, None)
                if seed in targets:
                    traces[seed] = []
            elif op == "step" and slots.get(key) in targets:
                obs = latest.get(key)
                if obs is None:
                    raise RuntimeError("Missing public observation immediately before evaluator action")
                check_visible(obs)
                action = int(req["action"])
                if not 0 <= action < obs.num_actions:
                    raise RuntimeError("Frozen evaluator sent an action outside the public candidate array")
                traces[slots[key]].append(record_candidate(obs, action, {"floor": int(obs.floor)}))
        replies = original_call(engine, requests, *args, **kwargs)
        for slot, (obs, error) in replies.items():
            key = engine_key, slot
            if slots.get(key) in targets:
                latest[key] = obs if error is None else None
        return replies

    return traced_call, traces, resets


def saved_block(path, wanted, expected_seeds):
    saved = read(path)
    if [r["seed"] for r in saved["batch"]["runs"]] != expected_seeds:
        raise ValueError("Cached evaluator batch seed order differs")
    if set(saved["records"]) != wanted:
        raise ValueError("Cached replay trace coverage differs")
    return saved


def replay_via_evaluator(args, ar16, driver, arm, model, source, selected, joined, write_json):
    from scripts.study_teacher_guidance import check_visible
    from scripts.train_alphadefect_ppo import Engines

    blocks = original_blocks(ar16.SEEDS, selected)
    saved_dir = args.out / f"exact-{arm}"
    saved_dir.mkdir(exist_ok=True)
    output = {}
    pending = {}
    for offset, block in blocks.items():
        saved_path = saved_dir / f"{offset:06d}.json"
        if saved_path.exists():
            saved = saved_block(saved_path, selected.intersection(block), block)
            output.update(saved["records"])
        else:
            pending[offset] = block
    if not pending:
        return output

    print(f"{arm}: replaying {len(pending)} original four-seed batches; capturing {sum(len(selected.intersection(b)) for b in pending.values())} traces.",
          flush=True)
    pending_seeds = {seed for block in pending.values() for seed in block}
    with TemporaryDirectory(prefix=f"frozen-eval-{arm}-", dir=args.out) as folder:
        audit_args = copy(args)
        audit_args.out = Path(folder)
        audit_args.prefix = "AR15"
        audit_args.eval_count = len(ar16.SEEDS)
        target_dir = audit_args.out / f"eval-{arm}"
        target_dir.mkdir()
        for offset in range(0, len(ar16.SEEDS), BATCH_SIZE):
            if offset in pending:
                continue
            target = target_dir / f"{offset:06d}.json"
            if offset in blocks:
                saved = saved_block(saved_dir / target.name, selected.intersection(blocks[offset]), blocks[offset])
                write_json(target, saved["batch"])
            else:
                shutil.copyfile(source / f"eval-{arm}" / target.name, target)
        traced_call, traces, resets = candidate_trace(Engines.call, selected & pending_seeds,
                                                       pending_seeds, ar16.candidate_record, check_visible)
        try:
            with patch.object(Engines, "call", traced_call):
                driver.evaluate(audit_args, {arm: model}, ())
        finally:
            for offset, block in pending.items():
                path = target_dir / f"{offset:06d}.json"
                wanted = selected.intersection(block)
                if not path.exists() or any(not traces.get(seed) for seed in wanted):
                    continue
                batch = read(path)
                if [r["seed"] for r in batch["runs"]] != block:
                    raise ValueError("Replayed evaluator batch seed order differs")
                records = {}
                for row in batch["runs"]:
                    seed = row["seed"]
                    if seed not in wanted:
                        continue
                    expected = ar16.replay_signature(joined[seed][arm])
                    actual = ar16.replay_signature(row)
                    reproduced = all(expected[k] == actual[k] for k in TERMINAL_FIELDS)
                    records[seed] = dict(seed=seed, archived=expected, actual=actual,
                                         reproduced=reproduced,
                                         decisions_match=(None if None in (expected["decisions"], actual["decisions"])
                                                          else expected["decisions"] == actual["decisions"]),
                                         reset_count=resets[seed], trace=traces[seed])
                write_json(saved_dir / path.name, dict(batch=batch, records=records))
                output.update(records)
    if set(output) != selected:
        missing = sorted(selected - set(output))
        raise RuntimeError(f"Frozen evaluator did not capture all selected traces: {missing[:8]}")
    return output


def main():
    p = ArgumentParser(description=__doc__)
    for name in (*PRIOR, "payload", "upstream", "game-bin", "dotnet", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--max-hours", type=float, default=2.)
    p.add_argument("--diagnose-only", action="store_true")
    args = p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours < 0:
        p.error("Invalid time budget")
    args.out = args.out.resolve()
    for key, value in vars(args).copy().items():
        if isinstance(value, Path) and key != "out":
            resolved = value.resolve(strict=True)
            setattr(args, key, resolved)
            if key not in ("payload", "upstream", "game_bin", "dotnet"):
                if args.out == resolved.parent or resolved.parent in args.out.parents or args.out in resolved.parents:
                    p.error("Output overlaps a source experiment")
    ar16 = load_ar16(args.ar16_source)
    old = diagnose_previous(args.ar16_source, ar16.ARMS)
    if args.diagnose_only:
        print(json.dumps(old, indent=2, allow_nan=False), flush=True)
        return

    args.prefix, args.eval_count = "AR4", 2048
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = BATCH_SIZE, 45, 3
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
        progress = args.out / "progress.json"
        try:
            write_json(args.out/"previous-replay-diff.json", old)
            print(json.dumps(dict(previous_replay=old), indent=2, allow_nan=False), flush=True)
            driver, models, sources, joined = load_evaluation(args, ar16, vocab)
            archive = ar16.build_cohorts(joined, ar16.PER_STRATUM)
            old_archive = read(args.ar16_source/"archive.json")
            if archive != old_archive:
                raise ValueError("AR16 samples or matched archive counts differ")
            plan = dict(schema="entity-ar16-exact-replay-v1", driver_sha256=digest(Path(__file__)),
                        original_ar16_driver_sha256=AR16_SHA, checkpoints=ar16.CHECKPOINTS,
                        ar15_comparison_sha256=digest(args.ar15_compare/"summary.json"),
                        vocabulary_sha256=vocab, eval_prefix="AR15E", batch_size=BATCH_SIZE,
                        sampling=archive["sampled"], evaluator="frozen_AR15_greedy",
                        terminal_verification=list(TERMINAL_FIELDS))
            manifest = args.out/"manifest.json"
            if manifest.exists() and read(manifest) != plan:
                raise ValueError("Exact replay manifest differs")
            if not manifest.exists():
                write_json(manifest, plan)
            torch.zeros(1, device="cuda")
            torch.cuda.synchronize()
            args.deadline = monotonic() + args.max_hours * 3600 if args.max_hours else None
            wanted = {arm: set() for arm in ar16.ARMS}
            for name, seeds in archive["sampled"].items():
                wanted["G2"].update(seeds)
                wanted[name.split("_", 1)[0]].update(seeds)
            traced = {}
            for arm in ar16.ARMS:
                write_json(progress, dict(status="running", phase=f"exact-{arm}"))
                traced[arm] = replay_via_evaluator(args, ar16, driver, arm, models[arm], sources[arm],
                                                  wanted[arm], joined, write_json)
            splits, details = ar16.summarize_splits(archive["sampled"], traced, joined)
            write_json(args.out/"first-splits.json", details)
            report = dict(status="complete", previous_replay=old, first_splits=splits,
                          replay_counts={a:len(traced[a]) for a in ar16.ARMS},
                          terminal_reproduced_counts={a:sum(r["reproduced"] for r in traced[a].values())
                                                      for a in ar16.ARMS},
                          decision_count_measured={a:sum(r["decisions_match"] is not None for r in traced[a].values())
                                                   for a in ar16.ARMS},
                          decision_count_match={a:sum(r["decisions_match"] is True for r in traced[a].values())
                                                for a in ar16.ARMS})
            write_json(args.out/"summary.json", report)
            write_json(progress, dict(status="complete"))
            print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            write_json(progress, dict(status="paused"))
            print("Replay budget reached. The next launch resumes saved original batches.", flush=True)
        except BaseException:
            write_json(progress, dict(status="failed"))
            raise


if __name__ == "__main__":
    main()
