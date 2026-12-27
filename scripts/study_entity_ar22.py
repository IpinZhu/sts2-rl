"""Pair isolated, one-action Act 2 teacher interventions with frozen G2."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic
from unittest.mock import patch


BATCH = 4
COUNT = 256
CATEGORIES = ("combat", "strategy")
NORMAL = ("won", "lost")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_ar21(root):
    report, plan = read(root / "summary.json"), read(root / "manifest.json")
    if (report.get("status") != "complete" or report.get("plan") != plan
            or plan["schema"] != "entity-ar21-frozen-act2-v1"
            or report["control_archive_exact"] != 512
            or report["planned_act2_entries"] != 432
            or report["evaluation"]["Fresh_act2"]["outcomes"]["won"] != 278):
        raise ValueError("Expected the completed AR21 Act 2 diagnosis")
    sha = plan["driver_sha256"]
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid AR21 driver digest")
    path = root.parent / f"driver-{sha}.py"
    if digest(path) != sha:
        raise ValueError("AR21 driver differs from its manifest")
    spec = importlib.util.spec_from_file_location("_frozen_ar21", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, plan


def sampling_key(seed, category, step):
    return sha256(f"AR22SAMPLE/{seed}/{category}/{step}".encode()).hexdigest()


def append_frame(prefix, frame_hash, proposed):
    prefix.update(bytes.fromhex(frame_hash))
    prefix.update(int(proposed).to_bytes(4, "little"))


def resources(engines, obs):
    import numpy as np

    row = engines.describe(obs, 0, np.zeros(obs.num_actions))
    return dict(hp=int(obs.hp), max_hp=int(obs.max_hp), gold=int(obs.gold),
                potions=sorted(p[0] for p in row["pot"]))


def update_endpoints(engines, obs, site, result):
    if site is None or obs is None or obs.stuck:
        return
    if site["category"] == "combat" and "fight" not in result:
        same_room = (int(obs.act), int(obs.floor)) == (1, site["floor"])
        if same_room and obs.done and obs.hp == 0:
            result["fight"] = dict(outcome="lost")
        elif same_room and not obs.done and not obs.in_combat:
            result["fight"] = dict(outcome="won", **resources(engines, obs))
        elif not same_room:
            result["fight"] = dict(outcome="unknown")
    if "act3_entry" not in result and int(obs.act) >= 2 and not obs.done:
        result["act3_entry"] = resources(engines, obs)


def instrument(rollout, teacher, check_visible, public_digest, captured, targets=None):
    """Trace the exact G2 rollout, or inject a single action after verifying its full prefix."""
    def run(engines, seeds, *args, **kwargs):
        send = engines.call
        last = {}
        prefix = {i: sha256() for i in range(len(seeds))}
        seen = Counter()
        record = [{"sites": {}, "endpoints": {}, "applied": False, "mismatch": False,
                   "disagreements": dict.fromkeys(CATEGORIES, 0)} for _ in seeds]

        def call(commands, *extra, **options):
            outgoing = dict(commands)
            eligible = []
            for lane, cmd in commands.items():
                seed = seeds[lane]
                if cmd["op"] == "reset":
                    if cmd["seed"] != seed or seen[lane]:
                        raise ValueError("Unexpected reset in frozen rollout")
                    continue
                if cmd["op"] != "step":
                    raise ValueError("Unexpected engine request in frozen rollout")
                obs, trace = last[lane], record[lane]
                step, action = seen[lane], int(cmd["action"])
                seen[lane] += 1
                target = None if targets is None else targets.get(seed)
                if targets is None and int(obs.act) > 1:
                    continue
                if targets is not None and (target is None or step > target["step"]):
                    continue
                check_visible(obs)
                if not 0 <= action < int(obs.num_actions):
                    raise ValueError("Illegal G2 candidate")
                frame_hash = public_digest(obs)
                append_frame(prefix[lane], frame_hash, action)
                if targets is None:
                    if int(obs.act) == 1 and obs.num_actions > 1:
                        eligible.append((lane, obs, step, action, frame_hash, prefix[lane].hexdigest()))
                    continue
                if step == target["step"]:
                    same = (int(obs.act) == 1 and frame_hash == target["frame_sha256"]
                            and action == target["g2_action"] and prefix[lane].hexdigest() == target["prefix_sha256"])
                    alt = target["teacher_action"]
                    if same and 0 <= alt < int(obs.num_actions) and alt != action:
                        outgoing[lane] = dict(cmd, action=alt)
                        trace["applied"] = True
                    else:
                        trace["mismatch"] = True
            if eligible:
                probabilities = teacher.probabilities([item[1] for item in eligible])
                for item, row in zip(eligible, probabilities, strict=True):
                    lane, obs, step, action, frame_hash, history = item
                    values = [float(p) for p in row]
                    if (len(values) != obs.num_actions or any(not math.isfinite(v) or v < 0 for v in values)
                            or abs(sum(values) - 1) > 2e-6):
                        raise ValueError("Invalid legal teacher probabilities")
                    choice = max(range(len(values)), key=values.__getitem__)
                    if action == choice:
                        continue
                    category = "combat" if obs.in_combat else "strategy"
                    trace = record[lane]
                    trace["disagreements"][category] += 1
                    key = sampling_key(seeds[lane], category, step)
                    previous = trace["sites"].get(category)
                    if previous is not None and key >= previous["sampling_key"]:
                        continue
                    trace["sites"][category] = dict(category=category, step=step, floor=int(obs.floor),
                        g2_action=action, teacher_action=choice, frame_sha256=frame_hash, prefix_sha256=history,
                        sampling_key=key, g2_candidate=[int(x) for x in obs.cand_ints[action]],
                        teacher_candidate=[int(x) for x in obs.cand_ints[choice]],
                        teacher_margin=values[choice] - values[action], hp=int(obs.hp))
                    trace["endpoints"][category] = {}
            replies = send(outgoing, *extra, **options)
            last.clear()
            for lane, (obs, error) in replies.items():
                if error is not None or obs is None:
                    continue
                last[lane] = obs
                if commands[lane]["op"] == "reset":
                    continue
                trace = record[lane]
                if targets is None:
                    for category, site in trace["sites"].items():
                        update_endpoints(engines, obs, site, trace["endpoints"][category])
                elif trace["applied"]:
                    site = targets[seeds[lane]]
                    endpoint = trace["endpoints"].setdefault(site["category"], {})
                    update_endpoints(engines, obs, site, endpoint)
            return replies

        with patch.object(engines, "call", call):
            result = rollout(engines, seeds, *args, **kwargs)
        captured.update(zip(seeds, record, strict=True))
        return result
    return run


def result_pairs(ar19, category, base, branch, archive):
    exclusions = Counter()
    samples = []
    for original, alternate in zip(base, branch, strict=True):
        seed = original["row"]["seed"]
        site = original["trace"]["sites"].get(category)
        if site is None:
            continue
        reason = None
        if ar19.terminal_signature(archive[seed]) != ar19.terminal_signature(original["row"]):
            reason = "control_archive_mismatch"
        elif not alternate["trace"]["applied"]:
            reason = "prefix_mismatch" if alternate["trace"]["mismatch"] else "site_not_reached"
        elif alternate["row"]["outcome"] not in NORMAL:
            reason = "unknown_terminal"
        if reason:
            exclusions[reason] += 1
        samples.append(dict(seed=seed, site=site, reason=reason,
            control=original["row"], alternate=alternate["row"],
            control_endpoints=original["trace"]["endpoints"].get(category, {}),
            alternate_endpoints=alternate["trace"]["endpoints"].get(category, {})))
    known = [s for s in samples if s["reason"] is None]
    comparison = {}
    for metric in ("wins", "act3"):
        if metric == "wins":
            value = lambda r: int(r["outcome"] == "won")
        else:
            value = lambda r: int(r["act"] >= 2)
        comparison[metric] = ar19.effect(
            [value(s["alternate"]) - value(s["control"]) for s in known], len(samples))
    both_act3 = [(s["control_endpoints"]["act3_entry"], s["alternate_endpoints"]["act3_entry"]) for s in known
                 if "act3_entry" in s["control_endpoints"] and "act3_entry" in s["alternate_endpoints"]]
    comparison["resources_when_both_enter_act3"] = resource_comparison(both_act3)
    if category == "combat":
        fights = [(s["control_endpoints"].get("fight", {}), s["alternate_endpoints"].get("fight", {}))
                  for s in known]
        valid = [(a, b) for a, b in fights if a.get("outcome") in NORMAL and b.get("outcome") in NORMAL]
        comparison["fight_wins"] = ar19.effect(
            [int(b["outcome"] == "won") - int(a["outcome"] == "won") for a, b in valid], len(samples))
        comparison["resources_when_both_win_fight"] = resource_comparison(
            [(a, b) for a, b in valid if a["outcome"] == b["outcome"] == "won"])
    return dict(planned=len(samples), excluded=dict(exclusions), **comparison), samples


def resource_comparison(pairs):
    return dict(pairs=len(pairs), hp_delta_median=median(b["hp"] - a["hp"] for a,b in pairs) if pairs else None,
                gold_delta_median=median(b["gold"] - a["gold"] for a,b in pairs) if pairs else None,
                potion_count_delta_median=median(len(b["potions"]) - len(a["potions"]) for a,b in pairs) if pairs else None)


def run_batches(args, ar19, ar20, plan, archive, run_batch):
    from scripts.study_teacher_guidance import check_budget

    root = args.out
    tag = ar19.fingerprint(plan)
    manifest = root / "manifest.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("AR22 plan differs. Resume with the original launcher.")
    if not manifest.exists():
        ar19.save(manifest, plan)
    seeds = list(archive)
    base, branches = [], {c: [] for c in CATEGORIES}
    ready = False
    for offset in range(0, len(seeds), BATCH):
        block = seeds[offset:offset + BATCH]
        for arm in ("G2", *CATEGORIES):
            ar20.progress(args, f"eval-{arm}", offset, len(seeds))
            check_budget(args)
            folder = root / f"eval-{arm}"
            folder.mkdir(exist_ok=True)
            path = folder / f"{offset:06d}.json"
            targets = None if arm == "G2" else {
                r["row"]["seed"]: r["trace"]["sites"][arm] for r in base[offset:offset + BATCH]
                if arm in r["trace"]["sites"]}
            binding = ar19.fingerprint(dict(plan=tag, arm=arm, seeds=block, targets=targets))
            if path.exists():
                data = read(path)
                if data["binding"] != binding or data["checksum"] != ar19.fingerprint(data["records"]):
                    raise ValueError(f"AR22 cached frame binding differs: {path}")
                records = data["records"]
            elif targets == {}:
                records = base[offset:offset + BATCH]
            else:
                records = run_batch(arm, offset, block, targets)
            if [r["row"]["seed"] for r in records] != block:
                raise ValueError("AR22 batch seed order differs")
            if not path.exists():
                ar19.save(path, dict(binding=binding, records=records, checksum=ar19.fingerprint(records)))
            (base if arm == "G2" else branches[arm]).extend(records)
        done = offset + len(block)
        if not ready:
            if any(ar19.terminal_signature(r["row"]) != ar19.terminal_signature(archive[r["row"]["seed"]]) for r in base):
                raise RuntimeError("Pilot G2 outcome did not reproduce AR20")
            pilot = [result_pairs(ar19, c, base, branches[c], archive)[0] for c in CATEGORIES]
            if any(r["excluded"] for r in pilot):
                raise RuntimeError(f"Pilot branch did not qualify: {pilot}")
            ready = all(r["planned"] for r in pilot)
            if ready:
                ar19.save(root / f"ready-{args.attempt}.json", dict(attempt=args.attempt, pilot_seeds=done))
            elif done == min(len(seeds), 16):
                raise RuntimeError("Pilot did not find disagreements in both Act 2 categories")
        if done % 16 == 0 or done == len(seeds):
            print(f"AR22 verified batches through {done}/{len(seeds)} seeds", flush=True)
    comparisons, cases = {}, {}
    for category in CATEGORIES:
        comparisons[category], cases[category] = result_pairs(ar19, category, base, branches[category], archive)
    ar19.save(root / "paired-cases.json", cases)
    return dict(status="complete", plan=plan, evaluated_baseline_seeds=len(seeds),
                control_archive_exact=sum(ar19.terminal_signature(r["row"]) ==
                    ar19.terminal_signature(archive[r["row"]["seed"]]) for r in base),
                observed_disagreements={c: sum(r["trace"]["disagreements"][c] for r in base) for c in CATEGORIES},
                comparisons=comparisons)


def experiment(args, upstream):
    import torch
    from scripts.study_teacher_guidance import Teacher, check_visible
    from sts2_rl.student import vocabulary_hash

    ar21, plan21, ar20, plan20, report20, ar19, stable, stable_manifest = upstream
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    if (plan21["ar20_summary_sha256"] != digest(args.ar20_source / "summary.json")
            or plan20["init_sha256"] != ar19.G2_SHA
            or vocab != plan20["vocab_sha256"]
            or digest(args.teacher) != plan20["teacher_sha256"]):
        raise ValueError("AR22 sources differ from AR20/21")
    exact = stable.load_exact(args.exact_source)
    ar16 = exact.load_ar16(args.ar16_source)
    driver, models, _, old = exact.load_evaluation(args, ar16, vocab)
    probe = stable.select_probe(args.exact_source, ar16.SEEDS, old)
    dll, qualification = stable.qualified_trial_dll(args.trial_source, probe)
    if (qualification != stable_manifest["qualification_sha256"]
            or digest(dll) != plan20["engine_sha256"] or plan21["engine_sha256"] != plan20["engine_sha256"]):
        raise ValueError("Qualified engine differs from AR20/21")
    full = ar21.read_archive(args.ar20_source, driver, ar20, plan20, report20)
    archive = {seed: full["G2"][seed] for seed in ar21.SEEDS[:COUNT]}
    g2 = models["G2"].to(args.student_device).eval().requires_grad_(False)
    del models, old, full
    evaluator = driver.evaluate.__globals__["evaluate_cohort"]
    rollout = evaluator.__globals__["rollout"]
    engines = evaluator.__globals__["Engines"]
    teacher = Teacher(args, args.teacher_device)
    plan = dict(schema="entity-ar22-act2-single-action-v1", driver_sha256=digest(Path(__file__)),
                ar21_summary_sha256=digest(args.ar21_source / "summary.json"),
                ar20_summary_sha256=plan21["ar20_summary_sha256"],
                g2_sha256=ar19.G2_SHA, teacher_sha256=plan20["teacher_sha256"],
                engine_sha256=plan20["engine_sha256"], vocab_sha256=vocab,
                seeds=list(archive), batch_size=BATCH, categories=list(CATEGORIES),
                sampling="min_hash_per_seed_and_category_among_all_teacher_top1_disagreements",
                scope="one substitution followed by frozen G2 on the original seed",
                primary_metric="whole_run_wins_among_sampled_disagreements")

    def run_batch(arm, offset, block, targets):
        captured = {}
        wrapped = instrument(rollout, teacher if targets is None else None,
                             check_visible, ar16.public_digest, captured, targets)
        rows = stable.fresh_engine_batch(args, arm, offset, block, g2, wrapped, engines, dll)
        return [dict(row=row, trace=captured[row["seed"]]) for row in rows]

    return run_batches(args, ar19, ar20, plan, archive, run_batch)


def main():
    early = ArgumentParser(add_help=False)
    for name in ("ar21-source", "ar20-source", "ar19-source", "holdout-source"):
        early.add_argument("--" + name, type=Path, required=True)
    query, _ = early.parse_known_args()
    ar21, plan21 = load_ar21(query.ar21_source.resolve(strict=True))
    ar20, plan20, report20 = ar21.archived_ar20(query.ar20_source.resolve(strict=True))
    ar19, _ = ar20.archived_ar19(query.ar19_source.resolve(strict=True))
    stable, stable_manifest, _ = ar19.load_stable_driver(query.holdout_source.resolve(strict=True))
    sources = tuple(dict.fromkeys((*stable.PRIOR, "exact-source", "trial-source", "holdout-source",
                                  "ar19-source", "ar20-source", "ar21-source")))
    parser = ArgumentParser(description=__doc__)
    paths = (*sources, "payload", "upstream", "game-bin", "dotnet")
    for name in (*paths, "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=6.)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if not args.attempt.isalnum() or not math.isfinite(args.max_hours) or args.max_hours <= 0:
        parser.error("Invalid attempt ID or run budget")
    args.out = args.out.resolve()
    for name in paths:
        attr = name.replace("-", "_")
        value = getattr(args, attr).resolve(strict=True)
        setattr(args, attr, value)
        protected = value.parent if name in sources else value
        if args.out == protected or protected in args.out.parents or args.out in protected.parents:
            parser.error(f"AR22 output overlaps {name}")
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
            support = (ar21, plan21, ar20, plan20, report20, ar19, stable, stable_manifest)
            summary = experiment(args, support)
            ar19.save(args.out / "summary.json", summary)
            ar19.save(status, dict(status="complete", attempt=args.attempt))
        except BudgetElapsed:
            ar19.save(status, dict(read(status), status="paused"))
            print("AR22 paused. Relaunch with the same plan.", flush=True)
        except BaseException:
            ar19.save(status, dict(read(status), status="failed"))
            raise


if __name__ == "__main__":
    main()
