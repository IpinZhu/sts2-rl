"""Paired teacher-free whole-game evaluation: Unified-128x4 vs frozen 3-Boss baseline.

Runs strictly disjoint new seeds (`LZUE000000`..`LZUE0007FF`, 2,048 pilot seeds
in four 512-seed partitions) under identical batch-invariant greedy decoding.
Supports built-in `--repeat` verification (reverse order, width 32 -> 16) and
optional `--with-guard` diagnostic pass.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_unified_whole_game as whole
from scripts import train_unified_student as training
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    TOLERANCE,
    assert_disjoint_seeds,
    atomic_write_bytes,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    is_boss_combat,
    load_entity_checkpoint,
    load_frozen_three_boss_baseline,
    managed_run,
    paired_effect,
    paired_win_summary,
    read_json,
    route_three_boss,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)
from sts2_rl.stall_guard import CombatStallGuard, GuardConfig
from scripts import study_entity_architecture as arch


WIDTH = 32
ARMS = ("Base", "Unified")
PILOT_PARTS = {f"part{i}": whole.PILOT_SEEDS[i * 512 : (i + 1) * 512] for i in range(4)}
PILOT_ROOT = whole.OUT_ROOT / "pilot-128x4"


def play_arm(engines, seeds, *, base_models=None, unified_model=None, use_guard=False):
    if (base_models is None) == (unified_model is None):
        raise ValueError("Provide exactly one of base_models or unified_model")
    games = [arch.Game(s) for s in seeds]
    tapes = [[] for _ in seeds]
    boss_entries = [[False, False, False] for _ in seeds]
    last_room = [0] * len(seeds)
    guards = [CombatStallGuard(GuardConfig()) if use_guard else None for _ in seeds]
    results = [None] * len(seeds)
    commands = {i: arch.request(s) for i, s in enumerate(seeds)}
    counters = Counter()

    while commands:
        live, actions = {}, {}
        groups = defaultdict(list)
        for i, (obs, error) in engines.call(commands).items():
            g = games[i]
            status, reason = arch.outcome(obs, error, g.decisions, 6000)
            arch.set_frame(g, obs)
            if status:
                results[i] = dict(
                    run=arch.episode(g, status, reason),
                    tape=tapes[i],
                    boss_entries=boss_entries[i],
                    last_room=last_room[i],
                    guard=guards[i].summary() if guards[i] is not None else None,
                )
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            live[i] = obs
            last_room[i] = int(obs.tok_feats[0, 14]) if obs.in_combat else 0
            if is_boss_combat(obs) and 0 <= obs.act < 3:
                boss_entries[i][obs.act] = True
            if guards[i] is not None:
                guards[i].observe(obs)
            if obs.num_actions == 1:
                actions[i] = 0
                if guards[i] is not None:
                    guards[i].record_action(obs, 0, raw_choice=0, trigger=None)
                continue
            idx = 0 if unified_model is not None else route_three_boss(obs, use_elite=False)
            groups[idx].append((i, obs, arch.public_position(obs)))

        for idx, items in groups.items():
            model = unified_model if unified_model is not None else base_models[idx]
            lane_ids = [t[0] for t in items]
            obs_list = [t[1] for t in items]
            positions = [t[2] for t in items]
            lane_guards = [guards[i] for i in lane_ids] if use_guard else None
            chosen, raw, triggers = stable_greedy_select(
                model,
                positions,
                obs_list=obs_list if use_guard else None,
                guards=lane_guards,
                tolerance=TOLERANCE,
                counters=counters,
            )
            for i, obs, act, r_act, trig in zip(lane_ids, obs_list, chosen, raw, triggers, strict=True):
                actions[i] = act
                if guards[i] is not None:
                    guards[i].record_action(obs, act, raw_choice=r_act, trigger=trig)

        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action selected during evaluation")
            tapes[i].append(a)
            games[i].decisions += 1
        commands = {i: dict(op="step", action=actions[i]) for i in live}
    return results


def pair_batch(batch: dict, seeds: list[str]) -> list[dict]:
    if [g["run"]["seed"] for g in batch["Base"]] != seeds or [g["run"]["seed"] for g in batch["Unified"]] != seeds:
        raise ValueError("Seed mismatch in evaluation batch")
    rows = []
    for a, b, seed in zip(batch["Base"], batch["Unified"], seeds, strict=True):
        valid = a["run"]["outcome"] in NORMAL_OUTCOMES and b["run"]["outcome"] in NORMAL_OUTCOMES
        row = dict(seed=seed, valid=valid)
        for arm, g in (("Base", a), ("Unified", b)):
            r = g["run"]
            row[arm] = r["outcome"]
            row[arm + "_reason"] = r["reason"] or ""
            row[arm + "_act"] = int(r["act"]) + 1
            row[arm + "_floor"] = int(r["floor"])
            row[arm + "_steps"] = int(r["decisions"])
            row[arm + "_room"] = int(g["last_room"])
            row[arm + "_final"] = bool(g["boss_entries"][2])
            if g.get("guard") is not None:
                row[arm + "_triggers"] = int(g["guard"]["total_triggers"])
        rows.append(row)
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["valid"]]

    def stage_compare(min_act: int) -> dict:
        diffs = [int(r["Unified_act"] >= min_act) - int(r["Base_act"] >= min_act) for r in valid]
        out = paired_effect(diffs, len(rows))
        out["control"] = sum(r["Base_act"] >= min_act for r in valid)
        out["treatment"] = sum(r["Unified_act"] >= min_act for r in valid)
        return out

    def death_breakdown(arm: str) -> dict:
        room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}
        c = Counter()
        for r in valid:
            if r[arm] == "lost":
                c[f"act{r[arm + '_act']}_{room_names.get(r[arm + '_room'], 'other')}"] += 1
        return dict(sorted(c.items()))

    q_size = max(1, len(rows) // 4)
    return dict(
        full=paired_win_summary(rows, "Base", "Unified"),
        act2=stage_compare(2),
        act3=stage_compare(3),
        final_reached={k: sum(r[k + "_final"] for r in valid) for k in ARMS},
        outcomes={k: dict(Counter(r[k] for r in rows)) for k in ARMS},
        deaths={k: death_breakdown(k) for k in ARMS},
        quarters=[paired_win_summary(rows[i : i + q_size], "Base", "Unified") for i in range(0, len(rows), q_size)],
        excluded=[r for r in rows if not r["valid"]],
    )


def write_pairs_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())

    def _write(tmp: Path):
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    atomic_write_bytes(path, _write)


def run_part(args, base_models, unified_model, plan: dict, part: str, out_root: Path, use_guard: bool) -> None:
    folder = out_root / part
    seeds = PILOT_PARTS[part]
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"eval-{part}", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j : j + WIDTH]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        Base=play_arm(engines, block, base_models=base_models, use_guard=use_guard),
                        Unified=play_arm(engines, block, unified_model=unified_model, use_guard=use_guard),
                    )
                    pair_batch(batch, block)
                    write_json(path, batch)
                rows.extend(pair_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                st = paired_win_summary(rows, "Base", "Unified")
                print(
                    f"[eval {part}] {len(rows)}/{len(seeds)} Base={st['control']} ({st['control_rate_pp']:.2f}%) "
                    f"Unified={st['treatment']} ({st['treatment_rate_pp']:.2f}%) "
                    f"delta={st['delta_pp']:+.2f}pp (net {st['net']:+d}, unk={st['unknown_pairs']})",
                    flush=True,
                )
        report = dict(status="complete", part=part, hashes=hashes, **summarize_rows(rows))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed evaluation archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def finalize_pilot(plan: dict, out_root: Path, parts: list[str]) -> dict:
    rows = []
    archives = {}
    for part in parts:
        folder = out_root / part
        if read_json(folder / "manifest.json") != dict(plan, part=part):
            raise ValueError(f"Protocol mismatch in {folder}")
        seeds = PILOT_PARTS[part]
        hashes = {}
        for j in range(0, len(seeds), WIDTH):
            p = folder / f"{j:06d}.json"
            hashes[p.name] = file_sha256(p)
            rows.extend(pair_batch(read_json(p), seeds[j : j + WIDTH]))
        part_sum = read_json(folder / "summary.json")
        if part_sum["hashes"] != hashes or part_sum["status"] != "complete":
            raise ValueError(f"Part summary mismatch in {folder}")
        archives[part] = file_sha256(folder / "summary.json")
    csv_path = out_root / "pairs.csv"
    write_pairs_csv(csv_path, rows)
    report = dict(
        status="complete" if len(parts) == len(PILOT_PARTS) else "partial",
        parts=parts,
        plan=plan,
        archives=archives,
        pairs_sha256=file_sha256(csv_path),
        **summarize_rows(rows),
    )
    write_json(out_root / "summary.json", report)
    return report


def run_repeat_check(args, base_models, unified_model, plan: dict, out_root: Path, parts: list[str], use_guard: bool) -> dict:
    """Re-run first 16 seeds of each completed part in reverse order at width=16."""
    rep_dir = out_root / "repeat"
    args.out = rep_dir
    mismatches = []
    checked = 0
    with managed_run(rep_dir):
        with arch.Engines(args, "repeat-16", 16) as engines:
            for part in parts:
                orig = read_json(out_root / part / "000000.json")
                seeds = PILOT_PARTS[part][:16]
                rev = list(reversed(seeds))
                rerun_base = list(reversed(play_arm(engines, rev, base_models=base_models, use_guard=use_guard)))
                rerun_uni = list(reversed(play_arm(engines, rev, unified_model=unified_model, use_guard=use_guard)))
                for idx, seed in enumerate(seeds):
                    for arm, a, b in (("Base", orig["Base"][idx], rerun_base[idx]), ("Unified", orig["Unified"][idx], rerun_uni[idx])):
                        checked += 1
                        if a["tape"] != b["tape"] or a["run"] != b["run"]:
                            mismatches.append(dict(part=part, seed=seed, arm=arm))
        report = dict(
            status="passed" if not mismatches else "failed",
            checked_games=checked,
            mismatches=mismatches,
        )
        write_json(rep_dir / "summary.json", report)
        if mismatches:
            raise ValueError(f"Repeatability check failed: {mismatches}")
        print(f"[repeat] PASSED {checked}/{checked} exact action-tape & outcome matches (width 32->16 reversed)", flush=True)
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=list(PILOT_PARTS))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--with-guard", action="store_true")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    base_models, base_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    train_summary = read_json(training.OUT / "summary.json")
    unified_model, uni_ck = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=train_summary["checkpoint_sha256"],
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    unified_model = unified_model.to(args.student_device)

    assert_disjoint_seeds(
        set(uni_ck["train_seeds"]),
        set(uni_ck["validation_seeds"]),
        whole.PILOT_SEEDS,
    )
    assert_disjoint_seeds(historical_seed_set(), whole.PILOT_SEEDS)

    out_root = PILOT_ROOT if not opt.with_guard else whole.OUT_ROOT / "pilot-128x4-guarded"
    plan = dict(
        schema="unified-pilot-eval-v1",
        runtime=runtime_info,
        baseline_weights=base_meta["weights"],
        unified_sha256=train_summary["checkpoint_sha256"],
        unified_arm=training.CFG["arm"],
        unified_params=train_summary["parameters"],
        training_summary=file_sha256(training.OUT / "summary.json"),
        tolerance=TOLERANCE,
        use_guard=opt.with_guard,
        width=WIDTH,
        prefix="LZUE",
        count=len(whole.PILOT_SEEDS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
        guard_code=file_sha256(ROOT / "sts2_rl/stall_guard.py"),
    )

    if not opt.summarize and not opt.repeat:
        target_parts = [opt.part] if opt.part else list(PILOT_PARTS)
        for part in target_parts:
            run_part(args, base_models, unified_model, plan, part, out_root, opt.with_guard)

    completed_parts = [p for p in PILOT_PARTS if (out_root / p / "summary.json").exists()]
    if completed_parts:
        report = finalize_pilot(plan, out_root, completed_parts)
        print("[pilot summary]", report["full"], flush=True)
        print("[pilot deaths]", report["deaths"], flush=True)
        if opt.repeat:
            run_repeat_check(args, base_models, unified_model, plan, out_root, completed_parts, opt.with_guard)


if __name__ == "__main__":
    main()
