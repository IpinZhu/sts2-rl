"""Act 2 teacher interventions on matched G2 trajectories from the AR18 evaluation."""

from argparse import ArgumentParser
from collections import Counter
from statistics import mean, stdev
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch


ENGINE_SHA = "3a4e1362361cd1245317f5678b751e51dfca8b17e2dc82f99e8d3d87a272a63f"
G2_SHA = "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce"
N = 512
AR18_COUNT = 2048
BATCH_SIZE = 4
G, C, S, J = ARMS = ("G2", "teacher_combat", "teacher_strategy", "teacher_both")
CORE = ARMS[:3]
WINDOW = {G: (), C: ("combat",), S: ("strategy",), J: ("combat", "strategy")}
NORMAL = ("won", "lost")
TERMINAL = ("seed", "outcome", "act", "floor", "decisions")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_stable_driver(source):
    report = read(source / "summary.json")
    manifest = read(source / "manifest.json")
    expected = dict(schema="entity-ar18-stable-holdout-v1", seed_cohort="AR18E", planned_seeds=AR18_COUNT,
                    engine_sha256=ENGINE_SHA, evaluation="greedy", envs=BATCH_SIZE,
                    engine_lifetime="fresh_process_per_slot_per_batch")
    differences = {k:manifest.get(k) for k,v in expected.items() if manifest.get(k) != v}
    if (report.get("status") != "complete" or report.get("plan") != manifest
            or differences or manifest.get("checkpoint_sha256", {}).get("G2") != G2_SHA):
        raise ValueError(f"AR18 manifest validation failed. Fields: {sorted(manifest)}. "
                         f"Differences: {differences}. Plan match: {report.get('plan') == manifest}. "
                         f"G2: {manifest.get('checkpoint_sha256', {}).get('G2')}")
    sha = manifest["driver_sha256"]
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid AR18 driver digest")
    path = source.parent / f"driver-{sha}.py"
    if digest(path) != sha:
        raise ValueError("AR18 driver differs from the saved plan")
    spec = importlib.util.spec_from_file_location("_frozen_ar18", path)
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    return driver, manifest, report


def read_ar18_g2(source, summarize, report):
    seeds = [f"AR18E{i:06X}" for i in range(AR18_COUNT)]
    rows = []
    for offset in range(0, len(seeds), BATCH_SIZE):
        block = read(source / "eval-G2" / f"{offset:06d}.json")["runs"]
        if [r["seed"] for r in block] != seeds[offset:offset+BATCH_SIZE]:
            raise ValueError(f"AR18 G2 seed order differs at {offset}")
        rows.extend(block)
    evaluation, _ = summarize({"G2": rows}, seeds, ())
    if (evaluation["G2"] != report["evaluation"]["G2"]
            or sum(r["outcome"] == "won" for r in rows) != 1137
            or sum(r["act"] >= 1 for r in rows) != 1752
            or sum(r["act"] >= 2 for r in rows) != 1405
            or any(r["outcome"] not in NORMAL for r in rows)):
        raise ValueError("AR18 G2 archive does not match the saved summary")
    return rows[:N]


def terminal_signature(row):
    return tuple(row[k] for k in TERMINAL)


def save(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def instrument_rollout(rollout, arm, guidance, check_visible, public_digest, captured):
    """Preserve the frozen G2 forward pass. Verify every input and G2 proposal until takeover."""
    def run(engines, seeds, *args, **kwargs):
        original = engines.call
        last, reset = {}, set()
        hashes = [sha256() for _ in seeds]
        trials = [dict(entry=None, queries=dict(combat=0, strategy=0), changes=dict(combat=0, strategy=0),
                       first_override=None, prefix_steps=0, checkpoints=[]) for _ in seeds]

        def call(commands, *extra, **options):
            outbound = dict(commands)
            eligible = []
            for i, cmd in commands.items():
                if cmd["op"] == "reset":
                    if i in reset or cmd["seed"] != seeds[i]:
                        raise ValueError("Unexpected seed or repeated reset")
                    reset.add(i)
                    continue
                if cmd["op"] != "step" or i not in last:
                    raise RuntimeError("Missing observation before step")
                obs = last[i]
                check_visible(obs)
                t = trials[i]
                if hasattr(obs, "act"):
                    act = int(obs.act)
                else:
                    from scripts.train_alphadefect_ppo import Game, set_frame, episode
                    game = Game(seeds[i])
                    set_frame(game, obs)
                    act = int(episode(game, "lost", None)["act"])
                proposed = int(cmd["action"])
                if not 0 <= proposed < int(obs.num_actions):
                    raise ValueError("Illegal student candidate")
                if t["prefix_steps"] == 0 and (act != 0 or int(obs.header[12]) != 0):
                    raise ValueError("Expected a fresh Act 1 start with zero CombatsWon")
                if t["first_override"] is None:
                    public = public_digest(obs)
                    hashes[i].update(bytes.fromhex(public))
                    hashes[i].update(proposed.to_bytes(4, "little"))
                    t["prefix_steps"] += 1
                    if arm == G:
                        t["checkpoints"].append(hashes[i].hexdigest())
                    if act == 1 and t["entry"] is None:
                        t["entry"] = dict(public_sha256=public, floor=int(obs.floor))
                if act == 1 and int(obs.num_actions) > 1:
                    category = "combat" if obs.in_combat else "strategy"
                    if category in WINDOW[arm]:
                        eligible.append((i, category))

            if eligible:
                scores = guidance.probabilities([last[i] for i, _ in eligible])
                for (i, category), values in zip(eligible, scores, strict=True):
                    obs = last[i]
                    vals = [float(v) for v in values]
                    if len(vals) != int(obs.num_actions) or not all(math.isfinite(v) for v in vals):
                        raise ValueError("Expected one finite teacher score per legal candidate")
                    choice = max(range(len(vals)), key=vals.__getitem__)
                    previous = int(commands[i]["action"])
                    t = trials[i]
                    t["queries"][category] += 1
                    if previous != choice:
                        t["changes"][category] += 1
                        if t["first_override"] is None:
                            t["first_override"] = dict(step=t["prefix_steps"]-1, floor=int(obs.floor),
                                category=category, g2=previous, teacher=choice, num_actions=len(vals))
                        outbound[i] = dict(commands[i], action=choice)
            replies = original(outbound, *extra, **options)
            for i, (obs, error) in replies.items():
                if error is None and obs is not None:
                    last[i] = obs
                else:
                    last.pop(i, None)
            return replies

        with patch.object(engines, "call", call):
            result = rollout(engines, seeds, *args, **kwargs)
        if reset != set(range(len(seeds))):
            raise RuntimeError("Not all four lanes reset in frozen evaluator")
        for i, seed in enumerate(seeds):
            captured[seed] = dict(trials[i], prefix_hash=hashes[i].hexdigest())
        return result
    return run


def qualification(base, other, archive):
    if base["row"]["outcome"] not in NORMAL or terminal_signature(base["row"]) != terminal_signature(archive):
        return "control_archive_mismatch"
    if other["row"]["outcome"] not in NORMAL:
        return "unknown_terminal"
    a, b = base["trace"], other["trace"]
    if a["entry"] != b["entry"]:
        return "entry_mismatch"
    n = b["prefix_steps"]
    if not 0 < n <= len(a["checkpoints"]) or a["checkpoints"][n-1] != b["prefix_hash"]:
        return "prefix_through_proposed_action_mismatch"
    if b["first_override"] is None and (n != a["prefix_steps"] or
            terminal_signature(base["row"]) != terminal_signature(other["row"])):
        return "changed_without_override"
    return None


def ci(values):
    # Paired differences, approximation over seeds. Avoid spurious zero-width CIs.
    if len(values) < 2 or min(values) == max(values):
        return None
    half = 1.96 * stdev(values) / math.sqrt(len(values))
    return [100*(mean(values)-half), 100*(mean(values)+half)]


def exact(gain, loss):
    n = gain + loss
    return min(1., (2 * sum(math.comb(n, k) for k in range(min(gain, loss)+1))) / (1 << n))


def effect(values, planned, interaction=False):
    n = len(values)
    d = sum(values)
    unknown = planned - n
    slack = (2 if interaction else 1) * unknown
    r = dict(complete_pairs=n, unknown_pairs=unknown, delta_pp=100*d/n if n else None,
             approx_95ci_pp=ci(values), planned_delta_bounds_pp=(
                 [100*(d-slack)/planned, 100*(d+slack)/planned] if planned else None))
    if not interaction:
        gain, loss = values.count(1), values.count(-1)
        r.update(gained=gain, lost=loss, exact_p_two_sided=exact(gain, loss) if n else None)
    return r


def summarize(arms, reference, include_joint):
    names = ARMS if include_joint else CORE
    seeds = list(reference)
    n = len(seeds)
    reasons, evaluation, coverage = {}, {}, {}
    for a in names:
        records = arms[a]
        issues = {s: qualification(arms[G][s], records[s], reference[s]) for s in seeds}
        reasons[a] = {s: e for s, e in issues.items() if e}
        qualified = [records[s]["trace"] for s in seeds if s not in reasons[a]]
        rows = [records[s]["row"] for s in seeds]
        normal = [r for r in rows if r["outcome"] in NORMAL]
        wins = sum(r["outcome"] == "won" for r in normal)
        evaluation[a] = dict(complete=len(normal), unknown=n-len(normal), wins=wins,
            win_rate_pp=100*wins/len(normal) if normal else None,
            act2=sum(r["act"] >= 1 for r in normal), act3=sum(r["act"] >= 2 for r in normal))
        coverage[a] = dict(excluded=dict(Counter(reasons[a].values())),
            excluded_examples=dict(list(reasons[a].items())[:5]),
            changed_seeds=sum(t["first_override"] is not None for t in qualified),
            queries={k:sum(t["queries"][k] for t in qualified) for k in WINDOW[a]},
            changes={k:sum(t["changes"][k] for t in qualified) for k in WINDOW[a]})

    def val(a, seed, key):
        row = arms[a][seed]["row"]
        return int(row["act"] >= 2 if key == "act3" else row["outcome"] == "won")

    comparisons = {}
    pairs = [(C, G), (S, G), (C, S)]
    if include_joint:
        pairs += [(J, G), (J, C), (J, S)]
    for left, right in pairs:
        ok = [s for s in seeds if s not in reasons[left] and s not in reasons[right]]
        entrants = [s for s in ok if arms[G][s]["trace"]["entry"] is not None]
        row = {}
        for key in ("act3", "wins"):
            diffs = [val(left, s, key) - val(right, s, key) for s in ok]
            row[key] = effect(diffs, n)
        row["qualified_act2_entries"] = len(entrants)
        row["entry_cohort_delta_pp"] = {key:100*mean(
            val(left,s,key)-val(right,s,key) for s in entrants) if entrants else None for key in ("act3","wins")}
        comparisons[f"{left}_minus_{right}"] = row
    report = dict(paired_seeds_processed=n, control_archive_exact=n-len(reasons[G]),
                  raw_evaluation=evaluation, coverage=coverage, comparisons=comparisons)
    if include_joint:
        common = [s for s in seeds if all(s not in reasons[a] for a in ARMS)]
        report["interaction_both_minus_combat_minus_strategy_plus_G2"] = {
            key: effect([val(J,s,key)-val(C,s,key)-val(S,s,key)+val(G,s,key) for s in common], n, True)
            for key in ("act3","wins")}
    return report


def validate_record(record, arm, seed):
    t, r = record["trace"], record["row"]
    if r["seed"] != seed:
        raise ValueError("Batch seed order mismatch")
    if r["outcome"] in NORMAL:
        terminal_signature(r)
        if not t["prefix_steps"] or (r["act"] >= 1) != (t["entry"] is not None):
            raise ValueError(f"Act indexing or observation capture failed: {arm}/{seed}")
    for category in ("combat", "strategy"):
        if not 0 <= t["changes"][category] <= t["queries"][category]:
            raise ValueError("Invalid teacher counts")
        if category not in WINDOW[arm] and t["queries"][category]:
            raise ValueError("Teacher queried outside assigned window")
    if (sum(t["changes"].values()) > 0) != (t["first_override"] is not None):
        raise ValueError("Teacher override log inconsistent")
    if arm == G and len(t["checkpoints"]) != t["prefix_steps"]:
        raise ValueError("Incomplete control trace")


def execute(out, plan, reference, run_batch, budget, attempt):
    """First verify all arms. Finish all three core arms before filling in the joint arm."""
    seeds = list(reference)
    total = len(seeds)
    if total < BATCH_SIZE or total % BATCH_SIZE or total != plan["planned_seeds"]:
        raise ValueError("Unaligned AR19 plan")
    manifest = out / "manifest.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("AR19 plan changed, refusing to mix batches")
    if not manifest.exists():
        save(manifest, plan)
    tag = fingerprint(plan)
    arms = {a:{} for a in ARMS}
    started = monotonic()
    live_batches = 0
    ready = False
    core_done = joint_done = 0
    for stage in ("core", "joint"):
        for offset in range(0, total, BATCH_SIZE):
            block = seeds[offset:offset+BATCH_SIZE]
            names = ARMS if stage == "core" and not ready else (CORE if stage == "core" else (J,))
            if stage == "joint" and block[0] in arms[J]:
                continue
            for arm in names:
                cache = out / "batches" / arm / f"{offset:06d}.json"
                cache.parent.mkdir(parents=True, exist_ok=True)
                save(out/"progress.json", dict(status="running", phase=stage, arm=arm, offset=offset,
                    core_paired=core_done, joint_paired=joint_done, planned=total,
                    ready=(out/f"ready-{attempt}.json").exists(), attempt=attempt, new_batches=live_batches,
                    elapsed_seconds=round(monotonic()-started,1)))
                budget()
                if cache.exists():
                    data = read(cache)
                    if (data["plan"] != tag or data["arm"] != arm or data["offset"] != offset
                            or fingerprint(data["records"]) != data["checksum"]):
                        raise ValueError(f"Invalid AR19 cache {cache}")
                    rows = data["records"]
                else:
                    rows = run_batch(arm, offset, block)
                    live_batches += 1
                for seed, record in zip(block, rows, strict=True):
                    validate_record(record, arm, seed)
                if not cache.exists():
                    save(cache, dict(plan=tag, arm=arm, offset=offset, records=rows, checksum=fingerprint(rows)))
                arms[arm].update(zip(block, rows, strict=True))
            done = offset + len(block)
            if stage == "core":
                core_done = done
                if J in names:
                    joint_done = done
            else:
                joint_done = done
            if not ready:
                pilot = summarize(arms, {s:reference[s] for s in seeds[:done]}, True)
                if any(info["excluded"] for info in pilot["coverage"].values()):
                    raise RuntimeError(f"Pilot mismatch: {pilot['coverage']}")
                ready = all(pilot["coverage"][a]["queries"][k] for a in ARMS for k in WINDOW[a])
                if ready:
                    save(out/"pilot.json", dict(attempt=attempt, **pilot))
                elif done >= min(total, 16):
                    raise RuntimeError("Teacher windows not exercised by pilot")
            if ready and live_batches and not (out/f"ready-{attempt}.json").exists():
                save(out/f"ready-{attempt}.json", dict(attempt=attempt, core_paired=core_done,
                    joint_paired=joint_done, pilot_seeds=read(out/"pilot.json")["paired_seeds_processed"]))
            if done % 32 == 0 or done == total or done == BATCH_SIZE:
                report = summarize(arms, {s:reference[s] for s in seeds[:done]}, stage == "joint")
                if stage == "core" and done == total:
                    save(out/"core.json", dict(status="core_complete", **report))
                save(out/"partial.json", dict(status="interim", phase=stage, **report))
                print(f"Core {core_done}/{total}, joint {joint_done}/{total}", flush=True)
    return dict(status="complete", plan=plan, **summarize(arms, reference, True))


def run_experiment(args, stable, manifest, report):
    import torch
    from scripts.study_teacher_guidance import Teacher, check_budget, check_visible
    from sts2_rl.student import vocabulary_hash

    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    if vocab != manifest["vocabulary_sha256"]:
        raise ValueError("Vocabulary does not match AR18")
    exact = stable.load_exact(args.exact_source)
    ar16 = exact.load_ar16(args.ar16_source)
    driver, models, _, old = exact.load_evaluation(args, ar16, vocab)
    probe = stable.select_probe(args.exact_source, ar16.SEEDS, old)
    dll, qualification_sha = stable.qualified_trial_dll(args.trial_source, probe)
    if qualification_sha != manifest["qualification_sha256"]:
        raise ValueError("Qualification receipt differs from AR18")
    reference = {row["seed"]: row for row in read_ar18_g2(args.holdout_source, driver.summarize, report)}
    seeds = list(reference)
    evaluator = driver.evaluate.__globals__["evaluate_cohort"]
    rollout = evaluator.__globals__["rollout"]
    engines = evaluator.__globals__["Engines"]

    if digest(Path(dll)) != ENGINE_SHA:
        raise ValueError("Qualified DLL bytes differ")
    plan = dict(schema="entity-ar19-paired-v3", driver_sha256=digest(Path(__file__)),
                ar18_summary_sha256=digest(args.holdout_source / "summary.json"),
                ar18_driver_sha256=manifest["driver_sha256"], engine_sha256=ENGINE_SHA,
                vocabulary_sha256=vocab, g2_sha256=G2_SHA, teacher_sha256=digest(args.teacher),
                seed_prefix="AR18E", first_seed=seeds[0], last_seed=seeds[-1], planned_seeds=len(seeds),
                archive_digest=fingerprint(reference), envs=BATCH_SIZE, evaluation="greedy",
                arms=list(ARMS), primary_metric="act3", primary_comparison="teacher_combat_minus_G2",
                secondary_metric="whole_run_wins", exploratory="strategy, direct contrast, joint and interaction")
    model = models[G].to(args.student_device).eval()
    guidance = Teacher(args, args.teacher_device)

    def run_batch(arm, offset, block):
        captured = {}
        watched = instrument_rollout(rollout, arm, guidance, check_visible, ar16.public_digest, captured)
        batch = stable.fresh_engine_batch(args, arm, offset, block, model, watched, engines, dll)
        return [dict(row=row, trace=captured[row["seed"]]) for row in batch]

    return execute(args.out, plan, reference, run_batch, lambda: check_budget(args), args.attempt)


def main():
    # Parse the source path early to recover the verified AR18 driver argument list.
    early = ArgumentParser(add_help=False)
    early.add_argument("--holdout-source", type=Path, required=True)
    parsed, _ = early.parse_known_args()
    stable, manifest, report = load_stable_driver(parsed.holdout_source.resolve(strict=True))
    source_paths = tuple(dict.fromkeys((*stable.PRIOR, "exact-source", "trial-source", "holdout-source")))
    parser = ArgumentParser(description=__doc__)
    for name in (*source_paths, "payload", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=6.)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if not args.attempt.isalnum():
        parser.error("Invalid launch id")
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        parser.error("Positive finite budget required")
    args.out = args.out.resolve()
    for name in (*source_paths, "payload", "upstream", "game-bin", "dotnet"):
        attr = name.replace("-", "_")
        value = getattr(args, attr).resolve(strict=True)
        setattr(args, attr, value)
        if name in source_paths and (args.out == value.parent or value.parent in args.out.parents or args.out in value.parents):
            parser.error("AR19 output overlaps a source experiment")
    args.prefix, args.eval_count = "AR4", 2048
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = BATCH_SIZE, 45, 3
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools"), str(args.payload)]
    from scripts.study_teacher_guidance import BudgetElapsed

    from scripts.train_alphadefect_ppo import run_lock
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        progress = args.out / "progress.json"
        save(progress, dict(status="running", phase="check-sources", attempt=args.attempt))
        try:
            args.deadline = monotonic() + 3600*args.max_hours
            result = run_experiment(args, stable, manifest, report)
            save(args.out / "summary.json", result)
            save(progress, dict(status="complete", attempt=args.attempt))
            print("AR19 complete", flush=True)
        except BudgetElapsed:
            save(progress, dict(read(progress), status="paused"))
            print("AR19 paused. Relaunch to resume.", flush=True)
        except BaseException:
            save(progress, dict(read(progress), status="failed"))
            raise


if __name__ == "__main__":
    main()
