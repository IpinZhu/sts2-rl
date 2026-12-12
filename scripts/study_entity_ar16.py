"""Pair archived AR15 results and replay sampled Act 1 disagreements."""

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
import sys
from tempfile import TemporaryDirectory
from time import monotonic


AR15_SHA = "6a40c7a0e223ab9039a80f8dfd08c1f099dbb1bbad623061735d8b36530c0cc1"
CHECKPOINTS = {
    "G2": "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce",
    "F3": "c4a9351ac66daf12e362580d8061a4f5a011377b3e2cdd26b34835508a77ee04",
    "N3": "ce8a3b16a2842f7fe346681c498aa5c11f18f020a7ffc2418a62f3253bdeef26",
}
ARMS = ("G2", "F3", "N3")
NORMAL = ("won", "lost")
PER_STRATUM = 16
SEEDS = [f"AR15E{i:06X}" for i in range(1024)]
EVAL_KEYS = ("seed", "outcome", "act", "floor", "decisions")
PUBLIC_ARRAYS = ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_ar15(path):
    if digest(path) != AR15_SHA:
        raise ValueError(f"AR15 driver differs: {path}")
    spec = importlib.util.spec_from_file_location("_frozen_ar15", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pin_report(report):
    header = dict(status="complete", schema="entity-ar15-gradient-norm-comparison-v1",
                  primary_comparison="N3_minus_F3", primary_metric="whole_run_wins",
                  eval_prefix="AR15E", planned_seeds=1024, baseline_source="fixed",
                  baseline_repeated_known_disagreements=0)
    if any(report.get(k) != v for k, v in header.items()):
        raise ValueError("AR15 comparison header differs")
    for arm, wins, losses, unknown, act2, act3 in (
            ("G2", 504, 519, 1, 830, 631), ("F3", 485, 539, 0, 823, 617), ("N3", 479, 545, 0, 816, 613)):
        r = report["evaluation"][arm]
        outcomes = {"won": wins, "lost": losses}
        if unknown:
            outcomes["truncated"] = unknown
        if (r["outcomes"], r["complete"], r["unknown"], r["act2"], r["act3"]) != (
                outcomes, 1024-unknown, unknown, act2, act3):
            raise ValueError(f"AR15 evaluation differs: {arm}")
    for arm in ("F3", "N3"):
        if report["training"][arm]["checkpoint_sha256"] != CHECKPOINTS[arm]:
            raise ValueError(f"AR15 checkpoint receipt differs: {arm}")
    for name, gains, losses, unknown in (
            ("N3_minus_F3", 75, 82, 0), ("N3_minus_G2", 74, 89, 1), ("F3_minus_G2", 69, 77, 1)):
        row = report["comparisons"][name]["act2"]
        if (row["gained"], row["lost"], row["complete_pairs"], row["unknown_pairs"]) != (
                gains, losses, 1024-unknown, unknown):
            raise ValueError(f"AR15 Act 2 pair counts differ: {name}")


def stage(row):
    if row["outcome"] == "won":
        return "won"
    if row["outcome"] != "lost":
        return "unknown"
    if row["act"] == 0:
        return "act1_loss"
    if row["act"] == 1:
        return "act2_loss"
    if row["act"] >= 2:
        return "after_act3_entry_loss"
    raise ValueError("Known loss has invalid act index")


def build_cohorts(joined, cap):
    cohort_names = [f"{arm}_{direction}" for arm in ("F3", "N3") for direction in ("regression", "rescue")]
    cohorts = {name: [] for name in cohort_names}
    complete = {a: Counter() for a in ARMS}
    common = 0
    shared_regressions = []
    shared_rescues = []
    first_act_deaths = {a: Counter() for a in ARMS}
    for seed, rows in joined.items():
        # All comparisons use the same common-complete seed set.
        if any(row["outcome"] not in NORMAL for row in rows.values()):
            continue
        common += 1
        for arm, row in rows.items():
            complete[arm][stage(row)] += 1
            if stage(row) == "act1_loss":
                first_act_deaths[arm][str(row["floor"])] += 1
        passed = {a: rows[a]["act"] >= 1 for a in ARMS}
        for arm in ("F3", "N3"):
            if passed["G2"] and not passed[arm]:
                cohorts[f"{arm}_regression"].append(seed)
            elif passed[arm] and not passed["G2"]:
                cohorts[f"{arm}_rescue"].append(seed)
        if passed["G2"] and not (passed["F3"] or passed["N3"]):
            shared_regressions.append(seed)
        if not passed["G2"] and passed["F3"] and passed["N3"]:
            shared_rescues.append(seed)
    sampled = {
        name: sorted(seeds, key=lambda seed: sha256(f"AR16/{name}/{seed}".encode()).digest())[:cap]
        for name, seeds in cohorts.items()
    }
    return dict(common_complete_seeds=common, unknown_seeds=len(joined)-common,
                stages={a: dict(rows) for a, rows in complete.items()},
                act1_death_floors={a: dict(rows) for a, rows in first_act_deaths.items()},
                cohort_counts={a: len(s) for a, s in cohorts.items()},
                shared_regressions=len(shared_regressions), shared_rescues=len(shared_rescues),
                cohort_seeds=cohorts, sampled=sampled)


def public_digest(obs):
    import numpy as np

    h = sha256()
    for key in PUBLIC_ARRAYS:
        # These are the public arrays used in the previous observation audit.
        value = np.asarray(getattr(obs, key))
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def candidate_record(obs, action, game_row):
    candidates = obs.cand_ints
    row = [int(x) for x in candidates[action].tolist()]
    # The data below retain numeric encodings verbatim. Only explicit public
    # decision labels, when the engine supplies one, are reported as labels.
    label = None
    for attr in ("decision_kind", "decision_type", "kind"):
        value = getattr(obs, attr, None)
        if hasattr(value, "name"):
            label = str(value.name)
            break
        if isinstance(value, (str, int)):
            label = str(value)
            break
    return dict(public_sha256=public_digest(obs), floor=game_row["floor"],
                num_actions=int(obs.num_actions), action=int(action), candidate_ints=row,
                decision_label=label, combat_stat_present=bool((obs.tok_ints[:, 0] == 15).any()))


def first_divergence(base, other):
    for step, (left, right) in enumerate(zip(base, other)):
        if left["public_sha256"] != right["public_sha256"]:
            return dict(status="public_state_mismatch", prefix_length=step,
                        G2_floor=left["floor"], candidate_floor=right["floor"])
        if left["action"] != right["action"]:
            return dict(status="verified_first_action_split", prefix_length=step, floor=left["floor"],
                        decision_label=left["decision_label"], combat_stat_present=left["combat_stat_present"],
                        num_actions=left["num_actions"], g2_action=left["action"],
                        candidate_action=right["action"], g2_candidate_ints=left["candidate_ints"],
                        alternative_candidate_ints=right["candidate_ints"],
                        public_sha256=left["public_sha256"])
    return dict(status="trajectory_length_mismatch" if len(base) != len(other) else "no_act1_split",
                shared_actions=min(len(base), len(other)))


def load_sources(args, ar15, vocab):
    for root in (args.fixed15_source, args.balance15_source, args.ar15_compare):
        if digest(root.parent / f"driver-{AR15_SHA}.py") != AR15_SHA:
            raise ValueError("AR15 source driver differs")
    driver, ar7, ar9, ar11, ar12, ar13, g2, dataset, replay, cfg, provenance = ar15.load_sources(args, vocab, False)
    source_report = args.ar15_compare / "summary.json"
    report = read(source_report)
    pin_report(report)
    # Recompute the frozen Compare in a separate output directory. It checks
    # exports, optimized states, history, and archived per-arm greedy results.
    with TemporaryDirectory(prefix="verify-ar15-", dir=args.out) as temp:
        verify = copy(args)
        verify.out = Path(temp)
        with redirect_stdout(io.StringIO()):
            ar15.compare(verify, driver, ar9, ar11, ar12, ar13, vocab, provenance, cfg, dataset)
        if read(verify.out / "summary.json") != report:
            raise ValueError("Saved AR15 comparison differs from reconstructed report")
    rows = {"G2": ar9.eval_rows(args.fixed15_source, "G2", SEEDS)}
    models = {"G2": g2}
    if ar15.INIT_SHA != CHECKPOINTS["G2"]:
        raise ValueError("Frozen G2 checkpoint differs")
    for arm, root in (("F3", args.fixed15_source), ("N3", args.balance15_source)):
        models[arm], _ = driver.load_entity(root / f"{arm}.pt", arm, vocab, CHECKPOINTS[arm])
        rows[arm] = ar9.eval_rows(root, arm, SEEDS)
    joined = {seed: {a: rows[a][i] for a in ARMS} for i, seed in enumerate(SEEDS)}
    source = dict(ar15_driver_sha256=AR15_SHA, ar15_compare_sha256=digest(source_report),
                  source_provenance=provenance)
    return ar7, models, joined, cfg, source


def replay_batch(engines, seeds, model, ar7, args, cfg):
    import torch
    from scripts.train_alphadefect_ppo import Game, episode, outcome, request, set_frame
    from scripts.study_teacher_guidance import check_budget, check_visible
    from sts2_rl.entity_student import public_position

    games = [Game(s) for s in seeds]
    rows = [None] * len(seeds)
    traces = [[] for _ in seeds]
    device = next(model.parameters()).device
    with torch.inference_mode():
        replies = engines.call({i: request(seed) for i, seed in enumerate(seeds)})
        while replies:
            check_budget(args)
            active = {}
            samples = []
            slots = []
            choices = {}
            for i, (obs, error) in replies.items():
                game = games[i]
                terminal, reason = outcome(obs, error, game.decisions, cfg["max_decisions"])
                if game.decisions == 0 and terminal is not None:
                    terminal, reason = "engine_failed", reason or "invalid reset"
                set_frame(game, obs)
                if terminal is not None:
                    rows[i] = episode(game, terminal, reason)
                    if terminal == "engine_failed":
                        engines.replace(i)
                    continue
                check_visible(obs)
                active[i] = obs
                if obs.num_actions == 1:
                    choices[i] = 0
                else:
                    slots.append(i)
                    samples.append(ar7.Sample(public_position(obs), 0, 0., 0.))
            if slots:
                batch = ar7.batch_positions(samples, device)
                logits = model(*batch)
                greedy = logits.masked_fill(~batch[-1], -torch.inf).argmax(dim=-1).tolist()
                choices.update(zip(slots, greedy, strict=True))
            for i, obs in active.items():
                choice = choices[i]
                # episode() supplies the same zero-based stage as the archive.
                public_location = episode(games[i], "lost", None)
                if public_location["act"] == 0:
                    traces[i].append(candidate_record(obs, choice, public_location))
                games[i].decisions += 1
            replies = engines.call({i: {"op": "step", "action": choice} for i, choice in choices.items()}) if choices else {}
    if any(row is None for row in rows):
        raise ValueError("Incomplete replay batch")
    return rows, traces


def replay_signature(row):
    return {key: row.get(key) for key in EVAL_KEYS}


def replay_arm(args, ar7, arm, model, seeds, joined, cfg, write_json):
    from scripts.train_alphadefect_ppo import Engines
    from scripts.study_teacher_guidance import check_budget, progress

    root = args.out / f"replay-{arm}"
    root.mkdir(exist_ok=True)
    model.to(args.student_device).eval()
    result = {}
    try:
        with Engines(args, f"trace-{arm}", args.envs) as engines:
            for offset in range(0, len(seeds), args.envs):
                check_budget(args)
                progress(args, f"trace-{arm}", offset, len(seeds))
                subset = seeds[offset:offset+args.envs]
                path = root / f"{offset:06d}.json"
                if path.exists():
                    records = read(path)
                else:
                    rows, traces = replay_batch(engines, subset, model, ar7, args, cfg)
                    records = []
                    for seed, row, trace in zip(subset, rows, traces, strict=True):
                        expected = replay_signature(joined[seed][arm])
                        actual = replay_signature(row)
                        verified = actual == expected
                        records.append(dict(seed=seed, reproduced=verified, archived=expected,
                                            actual=actual, trace=trace))
                    write_json(path, records)
                if [r["seed"] for r in records] != subset:
                    raise ValueError("AR16 cached replay seeds differ")
                for r in records:
                    archived = replay_signature(joined[r["seed"]][arm])
                    if r["archived"] != archived or r["reproduced"] != (r["actual"] == archived):
                        raise ValueError("AR16 cached replay archive mismatch")
                result.update((r["seed"], r) for r in records)
    finally:
        model.cpu()
    return result


def summarize_splits(sampled, traced, joined):
    summaries, details = {}, {}
    for name, seeds in sampled.items():
        arm = name.split("_", 1)[0]
        cases = []
        for seed in seeds:
            g2, candidate = (traced[a][seed] for a in ("G2", arm))
            if not (g2["reproduced"] and candidate["reproduced"]):
                case = dict(status="replay_outcome_mismatch",
                            G2_actual=g2["actual"], candidate_actual=candidate["actual"])
            else:
                case = first_divergence(g2["trace"], candidate["trace"])
            case.update(seed=seed, G2_terminal=replay_signature(joined[seed]["G2"]),
                        candidate_terminal=replay_signature(joined[seed][arm]))
            cases.append(case)
        splits = [c for c in cases if c["status"] == "verified_first_action_split"]
        details[name] = cases
        summaries[name] = dict(sampled=len(seeds), statuses=dict(Counter(c["status"] for c in cases)),
                               first_split_floors=dict(Counter(str(c["floor"]) for c in splits)),
                               first_split_combat_marker=sum(c["combat_stat_present"] for c in splits),
                               first_split_without_combat_marker=sum(not c["combat_stat_present"] for c in splits),
                               explicit_decision_labels=dict(Counter(c["decision_label"] for c in splits
                                                                     if c["decision_label"] is not None)),
                               candidate_code0_pairs=dict(Counter(
                                   f"{c['g2_candidate_ints'][0]}->{c['alternative_candidate_ints'][0]}"
                                   for c in splits)),
                               examples=splits[:2])
    return summaries, details


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--ar15-compare", type=Path, required=True)
    p.add_argument("--fixed15-source", type=Path, required=True)
    p.add_argument("--balance15-source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-hours", type=float, default=2.)
    p.add_argument("--archive-only", action="store_true")
    for key in ("payload", "upstream", "game-bin", "dotnet", "source", "dagger-source", "replication-source",
                "ar5-source", "ar6-source", "ar7-dagger", "ar7-ppo", "ar8-confirm", "ar8-diagnose",
                "low-source", "high-source", "ar9-compare", "ar10-source", "corpus-source", "ppo-source",
                "replay-source", "hybrid-source", "ar11-compare", "ar12-source", "fixed-source",
                "project-source", "ar13-compare", "ar14-source"):
        p.add_argument("--" + key, type=Path, required=True)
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
                    p.error("AR16 output overlaps the source experiments")
    args.prefix, args.eval_count = "AR4", 2048
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = 4, 45, 3
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools"), str(args.payload)]
    import torch
    from sts2_rl.student import vocabulary_hash
    from scripts.train_alphadefect_ppo import run_lock, write_json
    from scripts.study_teacher_guidance import BudgetElapsed

    ar15 = frozen_ar15(args.ar15_compare.parent / f"driver-{AR15_SHA}.py")
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        progress_path = args.out / "progress.json"
        try:
            ar7, models, joined, cfg, source = load_sources(args, ar15, vocab)
            archive = build_cohorts(joined, PER_STRATUM)
            if archive["cohort_counts"] != {"F3_regression":77, "F3_rescue":69,
                                            "N3_regression":89, "N3_rescue":74}:
                raise ValueError("AR15 paired Act 2 cohort counts differ")
            plan = dict(schema="entity-ar16-ar15-act1-diagnosis-v1", driver_sha256=digest(Path(__file__)),
                        source=source, checkpoints=CHECKPOINTS, vocabulary_sha256=vocab,
                        source_seed_prefix="AR15E", source_seeds=len(SEEDS), replay_envs=args.envs,
                        max_per_stratum=PER_STRATUM, sampling="sha256-ranked within each AR15 outcome stratum")
            manifest = args.out / "manifest.json"
            if manifest.exists() and read(manifest) != plan:
                raise ValueError("AR16 manifest changed")
            if not manifest.exists():
                write_json(manifest, plan)
            write_json(args.out / "archive.json", archive)
            compact = {k:v for k,v in archive.items() if k not in ("cohort_seeds", "sampled")}
            if args.archive_only:
                print(json.dumps(compact, indent=2, allow_nan=False), flush=True)
                return
            torch.zeros(1, device="cuda")
            torch.cuda.synchronize()
            args.deadline = monotonic() + 3600*args.max_hours if args.max_hours else None
            wanted = {a: set() for a in ARMS}
            for name, seeds in archive["sampled"].items():
                wanted["G2"].update(seeds)
                wanted[name.split("_", 1)[0]].update(seeds)
            traced = {a: replay_arm(args, ar7, a, models[a], sorted(wanted[a]), joined, cfg, write_json) for a in ARMS}
            summaries, detail = summarize_splits(archive["sampled"], traced, joined)
            write_json(args.out / "first-splits.json", detail)
            result = dict(status="complete", archive=compact, first_splits=summaries,
                          replay_counts={a: len(traced[a]) for a in ARMS},
                          reproduced_counts={a: sum(r["reproduced"] for r in traced[a].values()) for a in ARMS})
            write_json(args.out / "summary.json", result)
            write_json(progress_path, {"status": "complete"})
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            write_json(progress_path, {"status": "paused"})
            print("Replay budget reached. The next launch resumes saved batches.", flush=True)
        except BaseException:
            write_json(progress_path, {"status": "failed"})
            raise


if __name__ == "__main__":
    main()
