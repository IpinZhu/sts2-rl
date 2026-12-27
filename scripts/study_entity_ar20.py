"""Compare old replay and refreshed Act 2 labels from the frozen G2 policy."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch


BATCH_SIZE = 64
LEARNING_RATE = 3e-5
WINDOWS = ("combat", "strategy")
ARMS = ("G2", "Old", "Fresh")
CONTRASTS = (("Old", "Fresh"), ("G2", "Fresh"), ("G2", "Old"))
NORMAL = ("won", "lost")


def seed_block(prefix, offset, count):
    return [f"{prefix}{i:06X}" for i in range(offset, offset + count)]


def act2_pools(data):
    pools = {key: [] for key in WINDOWS}
    for sample in data:
        if sample.act == 1:
            pools["combat" if sample.combat else "strategy"].append(sample)
    if not all(pools.values()):
        raise ValueError("Both Act 2 decision categories need teacher labels")
    return pools


def samples_for_step(step, replay, pools):
    import numpy as np

    shared = replay.batch(step)
    by_source = {source: [sample for sample in shared if sample.source == source]
                 for source in ("teacher", "student", "a3")}
    common = by_source["teacher"][:16] + by_source["student"][:8] + by_source["a3"][:8]
    if len(common) != 32:
        raise ValueError("Frozen replay pool has a different source mix")
    rng = np.random.default_rng(20261221 + step)
    for category in WINDOWS:
        pool = pools[category]
        common.extend(pool[int(i)] for i in rng.integers(len(pool), size=16))
    return common


def observe_labels(rollout, teacher, check_visible, position, samples):
    """Record legal teacher distributions while dispatching the student's original commands."""
    import torch

    def run(engines, seeds, *args, **kwargs):
        original = engines.call
        last = {}
        positions = Counter()
        combat_seen = Counter()

        def call(commands):
            selected = []
            for i, command in commands.items():
                if command["op"] == "reset":
                    if command["seed"] != seeds[i]:
                        raise ValueError("Unexpected collector seed")
                    continue
                if command["op"] != "step":
                    raise ValueError("Unexpected collector operation")
                obs = last[i]
                action = int(command["action"])
                step = positions[i]
                positions[i] += 1
                if int(obs.act) != 1 or obs.num_actions < 2:
                    continue
                check_visible(obs)
                if not 0 <= action < obs.num_actions:
                    raise ValueError("Invalid G2 action")
                if obs.in_combat:
                    combat_seen[i] += 1
                    if (combat_seen[i] - 1) % 3:
                        continue
                selected.append((i, obs, step, action))
            if selected:
                probabilities = teacher.probabilities([row[1] for row in selected])
                for (i, obs, step, action), p in zip(selected, probabilities, strict=True):
                    target = torch.as_tensor(p, dtype=torch.float32).clone()
                    if (target.shape != (int(obs.num_actions),) or not torch.isfinite(target).all()
                            or (target < 0).any() or abs(float(target.sum()) - 1) > 1e-6):
                        raise ValueError("Invalid legal-action probabilities")
                    compact = engines.describe(obs, action, p)
                    compact.pop("pr", None)
                    compact.pop("teacher_probs", None)
                    meta = dict(seed=seeds[i], step=step, act=1, combat=bool(obs.in_combat), compact=compact)
                    samples.append((meta, position(obs), target))
            replies = original(commands)
            last.clear()
            last.update((i, obs) for i, (obs, error) in replies.items() if error is None)
            return replies

        with patch.object(engines, "call", call):
            return rollout(engines, seeds, *args, **kwargs)
    return run


def progress(args, phase, done, total):
    from scripts.train_alphadefect_ppo import write_json

    write_json(args.out / "progress.json", dict(status="running", attempt=args.attempt,
                                              phase=phase, completed=done, planned=total))


def collect(args, run_batch, arch, name, prefix, count, teacher, model, rollout, plan_key, pilot=None):
    import torch
    from scripts.study_teacher_guidance import check_budget, check_visible

    root = args.out / name
    root.mkdir(exist_ok=True)
    paths = []
    for offset in range(0, count, args.envs):
        block = seed_block(prefix, offset, args.envs)
        path = root / f"{offset:06d}.pt"
        progress(args, name, offset, count)
        check_budget(args)
        if path.exists():
            blob = torch.load(path, weights_only=True, map_location="cpu")
        else:
            samples = []
            watched = observe_labels(rollout, teacher, check_visible, arch.public_position, samples)
            rows = run_batch(name, offset, block, model, watched)
            known = {r["seed"] for r in rows if r["outcome"] in NORMAL}
            blob = arch.pack(rows, [sample for sample in samples if sample[0]["seed"] in known])
            blob["plan"] = plan_key
        if ([r["seed"] for r in blob["runs"]] != block or blob["plan"] != plan_key
                or any(m["act"] != 1 for m in blob["meta"])):
            raise ValueError(f"Wrong Act 2 corpus shard: {path}")
        if not path.exists():
            arch.save_pt(path, blob)
        paths.append(path)
        if pilot is not None:
            pilot(blob)
        done = offset + len(block)
        if done % 32 == 0 or done == count:
            print(f"{name}: {done}/{count}", flush=True)
    return paths


def fit(args, driver, ar11, ar19, initial, name, replay, pools, vocab, receipt):
    import torch
    from scripts.study_teacher_guidance import BudgetElapsed, check_budget

    path = args.out / f"{name}.pt"
    resume = args.out / f"{name}-latest.pt"
    device = torch.device(args.student_device)
    model = deepcopy(initial).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    n, losses = 0, []
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location=device)
        if saved["receipt"] != receipt or saved["arm"] != name:
            raise ValueError("Distillation checkpoint inputs differ")
        n, losses = saved["steps"], saved["losses"]
        if not 0 <= n <= args.updates or len(losses) != n:
            raise ValueError("Distillation checkpoint step count differs")
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
        del saved
    else:
        torch.manual_seed(20261220)
    report_path = args.out / f"{name}-fit.json"
    if path.exists() and report_path.exists():
        report = ar19.read(report_path)
        if n != args.updates or ar19.digest(path) != report["checkpoint_sha256"]:
            raise ValueError("AR20 export differs from its receipt")
        return driver.load_entity(path, name, vocab, report["checkpoint_sha256"])[0], report
    model.train()
    progress(args, f"fit-{name}", n, args.updates)
    while n < args.updates:
        check_budget(args)
        optimizer.zero_grad(set_to_none=True)
        loss = ar11.replay_backward(driver, model, samples_for_step(n, replay, pools), device, weight=1.)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss))
        n += 1
        elapsed = args.deadline is not None and monotonic() >= args.deadline
        if n % 64 == 0 or n == args.updates or elapsed:
            driver.save_pt(resume, dict(arm=name, receipt=receipt, steps=n, state=model.state_dict(),
                                       optimizer=optimizer.state_dict(), losses=losses,
                                       cpu_rng=torch.get_rng_state(),
                                       cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            progress(args, f"fit-{name}", n, args.updates)
            print(f"{name} {n}/{args.updates} CE={sum(losses[-64:]) / len(losses[-64:]):.4f}", flush=True)
        if elapsed:
            raise BudgetElapsed
    driver.save_pt(path, dict(schema=driver.RAW_SCHEMA, arm=name, vocab_sha256=vocab,
                             architecture=model.architecture, width=model.width, layers=model.layers,
                             updates=n, state=model.cpu().state_dict(), training_receipt=receipt))
    report = dict(updates=n, sample_draws=n * BATCH_SIZE, checkpoint_sha256=ar19.digest(path),
                  ce_first_64=sum(losses[:64]) / len(losses[:64]),
                  ce_last_64=sum(losses[-64:]) / len(losses[-64:]))
    ar19.save(report_path, report)
    return model.eval(), report


def evaluate(args, driver, ar19, run_batch, rollout, models, receipts):
    from scripts.study_teacher_guidance import check_budget

    rows = {arm: [] for arm in ARMS}
    seeds = seed_block("AR20E", 0, args.eval_count)
    for offset in range(0, len(seeds), args.envs):
        block = seeds[offset:offset + args.envs]
        for arm, model in models.items():
            parent = args.out / f"eval-{arm}"
            parent.mkdir(exist_ok=True)
            path = parent / f"{offset:06d}.json"
            progress(args, f"eval-{arm}", offset, len(seeds))
            check_budget(args)
            if path.exists():
                record = ar19.read(path)
            else:
                batch = run_batch(arm, offset, block, model, rollout)
                record = dict(checkpoint=receipts[arm], runs=batch)
            if record["checkpoint"] != receipts[arm] or [r["seed"] for r in record["runs"]] != block:
                raise ValueError(f"Wrong evaluation batch: {arm}/{offset}")
            if not path.exists():
                ar19.save(path, record)
            rows[arm].extend(record["runs"])
        if (offset + len(block)) % 32 == 0:
            print(f"Paired evaluation: {offset + len(block)}/{len(seeds)}", flush=True)
    evaluation, comparisons = driver.summarize(rows, seeds, CONTRASTS)
    for before, after in CONTRASTS:
        diffs = [int(b["outcome"] == "won") - int(a["outcome"] == "won")
                 for a, b in zip(rows[before], rows[after], strict=True)
                 if a["outcome"] in NORMAL and b["outcome"] in NORMAL]
        comparisons[f"{after}_minus_{before}"]["wins"]["approx_95ci_pp"] = ar19.ci(diffs)
    return evaluation, comparisons


def archived_ar19(root):
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = ("G2", "teacher_combat", "teacher_strategy", "teacher_both")
    if (report.get("status") != "complete" or plan != report.get("plan")
            or plan["schema"] != "entity-ar19-paired-v3" or report["control_archive_exact"] != 512
            or any(report["raw_evaluation"][arm]["wins"] != wins
                   for arm, wins in zip(expected, (270, 329, 335, 373), strict=True))):
        raise ValueError("Expected the completed four-way AR19 run")
    digest = plan["driver_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid AR19 driver digest")
    path = root.parent / f"driver-{digest}.py"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("AR19 driver does not match its manifest")
    spec = importlib.util.spec_from_file_location("_frozen_ar19", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, plan


def experiment(args, ar19, parent_plan, stable, manifest):
    import torch
    from scripts import study_entity_architecture as arch
    from scripts.study_teacher_guidance import Teacher, check_budget
    from sts2_rl.student import vocabulary_hash

    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    if vocab != parent_plan["vocabulary_sha256"] or vocab != manifest["vocabulary_sha256"]:
        raise ValueError("Vocabulary differs from AR19")
    if ar19.digest(args.teacher) != parent_plan["teacher_sha256"]:
        raise ValueError("Teacher differs from AR19")
    exact = stable.load_exact(args.exact_source)
    ar16 = exact.load_ar16(args.ar16_source)
    source_args = deepcopy(args)
    source_args.eval_count = 2048
    driver, models, _, old = exact.load_evaluation(source_args, ar16, vocab)
    probe = stable.select_probe(args.exact_source, ar16.SEEDS, old)
    dll, qualification = stable.qualified_trial_dll(args.trial_source, probe)
    if (qualification != manifest["qualification_sha256"]
            or ar19.digest(dll) != parent_plan["engine_sha256"]
            or parent_plan["g2_sha256"] != ar19.G2_SHA
            or ar19.digest(args.holdout_source / "summary.json") != parent_plan["ar18_summary_sha256"]):
        raise ValueError("Engine, checkpoint or holdout differs from AR19")
    evaluator = driver.evaluate.__globals__["evaluate_cohort"]
    rollout = evaluator.__globals__["rollout"]
    engines = evaluator.__globals__["Engines"]
    ar11 = sys.modules["_frozen_ar11"]
    del old

    def run_batch(arm, offset, seeds, model, run):
        return stable.fresh_engine_batch(args, arm, offset, seeds, model, run, engines, dll)

    progress(args, "load-old-corpus", 0, 1)
    original = ar19.read(args.source / "dataset.json")
    corpus = ar19.read(args.corpus_source / "dataset.json")
    powers = driver.load_policy(args.init, vocab).power_ids
    paths = ar11.verified_paths(args, driver, original, corpus, "train")
    data, hashes, groups, old_seeds = driver.load_corpus(paths, powers)
    if (hashes != corpus["train_hashes"] or dict(groups) != corpus["train_labels"]
            or old_seeds != set(corpus["old_train_seeds"]) | set(corpus["new_train_seeds"])):
        raise ValueError("Frozen AR11 corpus differs")
    new_groups = (seed_block("AR20S", 0, args.collect_count), seed_block("AR20V", 0, args.validation_count),
                  seed_block("AR20E", 0, args.eval_count))
    seen = old_seeds | set(corpus["validation_seeds"]) | set(seed_block("AR18E", 0, 2048))
    for group in new_groups:
        if set(group) & seen:
            raise ValueError("Collection, validation and evaluation seeds must be disjoint")
        seen.update(group)
    replay = ar11.ReplayPool(data)
    old_pools = act2_pools(data)
    plan = dict(schema="entity-ar20-act2-distill-v1", driver_sha256=ar19.digest(Path(__file__)),
                source_ar19_sha256=ar19.digest(args.ar19_source / "summary.json"),
                old_corpus_sha256=ar19.digest(args.corpus_source / "dataset.json"),
                init_sha256=ar19.G2_SHA, teacher_sha256=parent_plan["teacher_sha256"],
                engine_sha256=parent_plan["engine_sha256"], vocab_sha256=vocab, envs=args.envs,
                train_seeds=new_groups[0], validation_seeds=new_groups[1], eval_seeds=new_groups[2],
                batch_size=BATCH_SIZE, shared_legacy=[16, 8, 8], act2_combat=16, act2_strategy=16,
                combat_stride=3, steps=args.updates, learning_rate=LEARNING_RATE, objective="teacher_soft_ce",
                primary_comparison="Fresh_minus_Old", primary_metric="whole_run_wins")
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and ar19.read(manifest_path) != plan:
        raise ValueError("AR20 plan differs. Resume with the same counts and code.")
    if not manifest_path.exists():
        ar19.save(manifest_path, plan)
    plan_key = ar19.fingerprint(plan)
    g2 = models["G2"].to(args.student_device).eval()
    del models
    guidance = Teacher(args, args.teacher_device)
    receipt_path = args.out / f"ready-{args.attempt}.json"
    checked = False
    pilot_data = []

    def pilot(blob):
        nonlocal checked
        if checked:
            return
        pilot_data.extend(arch.unpack(blob, powers, "fresh"))
        if {s.combat for s in pilot_data} != {True, False}:
            return
        probe_model = deepcopy(g2)
        for pools in (old_pools, act2_pools(pilot_data)):
            probe_model.zero_grad(set_to_none=True)
            ar11.replay_backward(driver, probe_model, samples_for_step(0, replay, pools),
                                 torch.device(args.student_device), weight=1.)
            torch.nn.utils.clip_grad_norm_(probe_model.parameters(), 1., error_if_nonfinite=True)
        ar19.save(receipt_path, dict(attempt=args.attempt, pilot_examples=len(pilot_data)))
        checked = True
        pilot_data.clear()

    train_paths = collect(args, run_batch, arch, "collect-train", "AR20S", args.collect_count,
                          guidance, g2, rollout, plan_key, pilot)
    if not checked:
        raise ValueError("Collection did not produce both Act 2 decision categories")
    valid_paths = collect(args, run_batch, arch, "collect-validation", "AR20V", args.validation_count,
                          guidance, g2, rollout, plan_key)
    del guidance
    g2.cpu()
    torch.cuda.empty_cache()
    fresh, fresh_hashes, fresh_groups, fresh_seeds = driver.load_corpus({"fresh": train_paths}, powers)
    valid, valid_hashes, valid_groups, valid_seeds = driver.load_corpus({"fresh": valid_paths}, powers)
    if fresh_seeds != set(new_groups[0]) or valid_seeds != set(new_groups[1]):
        raise ValueError("AR20 archived label seed coverage differs")
    act2_pools(valid)
    training, fitted = {}, {"G2": g2}
    fresh_pools = act2_pools(fresh)
    for name, pools, hashes in (("Old", old_pools, {}), ("Fresh", fresh_pools, fresh_hashes)):
        receipt = ar19.fingerprint(dict(plan=plan_key, fresh_train=hashes))
        fitted[name], training[name] = fit(args, driver, ar11, ar19, g2, name, replay, pools, vocab, receipt)
    del data, replay, old_pools, fresh, fresh_pools, pools
    validation = {}
    for arm, model in fitted.items():
        progress(args, f"validate-{arm}", 0, len(valid))
        check_budget(args)
        validation[arm] = driver.label_metrics(valid, model.to(args.student_device), args.student_device, BATCH_SIZE)
        model.cpu()
    del valid
    receipts = dict(G2=ar19.G2_SHA, **{name: info["checkpoint_sha256"] for name, info in training.items()})
    for arm, model in fitted.items():
        model.to(args.student_device).eval()
    evaluation, comparisons = evaluate(args, driver, ar19, run_batch, rollout, fitted, receipts)
    return dict(status="complete", plan=plan, primary_comparison=plan["primary_comparison"],
                primary_metric=plan["primary_metric"], trained_checkpoints=training,
                labels=dict(old=dict(groups), fresh=dict(fresh_groups), validation=dict(valid_groups),
                            train_shards=fresh_hashes, validation_shards=valid_hashes),
                validation=validation, evaluation=evaluation, comparisons=comparisons)


def main():
    early = ArgumentParser(add_help=False)
    early.add_argument("--ar19-source", type=Path, required=True)
    early.add_argument("--holdout-source", type=Path, required=True)
    path_args, _ = early.parse_known_args()
    ar19, parent_plan = archived_ar19(path_args.ar19_source.resolve(strict=True))
    stable, manifest, _ = ar19.load_stable_driver(path_args.holdout_source.resolve(strict=True))
    sources = tuple(dict.fromkeys((*stable.PRIOR, "exact-source", "trial-source", "holdout-source", "ar19-source")))
    paths = (*sources, "payload", "upstream", "game-bin", "dotnet")
    parser = ArgumentParser(description=__doc__)
    for name in (*paths, "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--collect-count", type=int, default=512)
    parser.add_argument("--validation-count", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=512)
    parser.add_argument("--updates", type=int, default=2048)
    parser.add_argument("--max-hours", type=float, default=6.)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if (any(n < 4 or n % 4 for n in (args.collect_count, args.validation_count, args.eval_count))
            or args.updates < 1 or not args.attempt.isalnum()
            or not math.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error("Use aligned positive counts, positive updates and a finite time budget")
    args.out = args.out.resolve()
    for name in paths:
        attr = name.replace("-", "_")
        value = getattr(args, attr).resolve(strict=True)
        setattr(args, attr, value)
        protected = value.parent if name in sources else value
        if args.out == protected or protected in args.out.parents or args.out in protected.parents:
            parser.error(f"AR20 output overlaps {name}")
    args.prefix = "AR4"
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = 4, 45, 3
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
    with run_lock(args.out):
        status_path = args.out / "progress.json"
        progress(args, "verify-sources", 0, 1)
        try:
            args.deadline = monotonic() + 3600 * args.max_hours
            result = experiment(args, ar19, parent_plan, stable, manifest)
            ar19.save(args.out / "summary.json", result)
            ar19.save(status_path, dict(status="complete", attempt=args.attempt))
        except BudgetElapsed:
            ar19.save(status_path, dict(ar19.read(status_path), status="paused"))
            print("AR20 paused. Relaunch with the same plan.", flush=True)
        except BaseException:
            ar19.save(status_path, dict(ar19.read(status_path), status="failed"))
            raise


if __name__ == "__main__":
    main()
