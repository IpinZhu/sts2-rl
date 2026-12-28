"""Frozen 4,096-seed paired confirmation for Unified-128x4 vs four-weight 3-Boss baseline.

Runs strictly disjoint new confirmation seeds (`LZUC000000`..`LZUC000FFF`, 4,096 pairs
= 8,192 full games across four 1,024-seed partitions) using the frozen pilot checkpoint
with no retraining, no teacher, no search, and no stall guard. Follows with a 128-game
reverse-order, concurrency 32 -> 16 repeatability check.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_unified_whole_game as whole
from scripts import eval_unified_student as pilot
from scripts import train_unified_student as training
from sts2_rl.local_core import (
    TOLERANCE,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    load_entity_checkpoint,
    load_frozen_three_boss_baseline,
    managed_run,
    paired_win_summary,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from scripts import study_entity_architecture as arch


WIDTH = 32
CONFIRM_ROOT = whole.OUT_ROOT / "confirm-128x4"
CONFIRM_PARTS = {f"part{i}": whole.CONFIRM_SEEDS[i * 1024 : (i + 1) * 1024] for i in range(4)}

FROZEN_MODEL_SHA = "8237a1649dbc85c62625db7bfa0d93bddfc09c281a10fe9583ecb12d5c347155"
PILOT_SUMMARY_SHA = "4ab12373e37ae2f8d211c5dee172054425938b9e039547e725e1ec343438cde6"


def qualifies_pilot(summary: dict) -> bool:
    full = summary.get("full", {})
    return (
        summary.get("status") == "complete"
        and full.get("complete_pairs", 0) > 0
        and full.get("delta_pp", 0.0) > 0.0
        and full.get("exact_p_two_sided", 1.0) < 0.05
    )


def verify_prerequisites(uni_ck: dict, runtime_info: dict) -> tuple[dict, str]:
    pilot_sum_path = pilot.PILOT_ROOT / "summary.json"
    pilot_sum = read_json(pilot_sum_path)
    if not qualifies_pilot(pilot_sum):
        raise ValueError("Pilot evaluation does not qualify for frozen confirmation")
    pilot_sha = file_sha256(pilot_sum_path)
    if pilot_sha != PILOT_SUMMARY_SHA:
        raise ValueError("Pilot summary SHA mismatch")
    if pilot_sum["plan"]["unified_sha256"] != FROZEN_MODEL_SHA:
        raise ValueError("Pilot checkpoint SHA mismatch")
    if pilot_sum["pairs_sha256"] != file_sha256(pilot.PILOT_ROOT / "pairs.csv"):
        raise ValueError("Pilot pairs.csv SHA mismatch")
    rep_path = pilot.PILOT_ROOT / "repeat/summary.json"
    if not rep_path.exists() or read_json(rep_path).get("status") != "passed":
        raise ValueError("Pilot repeatability audit missing or failed")
    nosl_path = pilot.PILOT_ROOT / "nosl-audit/summary.json"
    if not nosl_path.exists() or read_json(nosl_path).get("status") != "passed":
        raise ValueError("Pilot NoSL perturbation audit missing or failed")
    assert_disjoint_seeds(
        set(uni_ck["train_seeds"]),
        set(uni_ck["validation_seeds"]),
        whole.PILOT_SEEDS,
        whole.CONFIRM_SEEDS,
        whole.STALL_SEEDS,
        whole.AUDIT_SEEDS,
    )
    assert_disjoint_seeds(historical_seed_set(), whole.CONFIRM_SEEDS)
    if sum(CONFIRM_PARTS.values(), []) != whole.CONFIRM_SEEDS or len(whole.CONFIRM_SEEDS) != 4096:
        raise ValueError("Invalid confirmation seed schedule")
    return pilot_sum, pilot_sha


def run_part(args, base_models, unified_model, plan: dict, part: str) -> None:
    folder = CONFIRM_ROOT / part
    seeds = CONFIRM_PARTS[part]
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"confirm-{part}", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j : j + WIDTH]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        Base=pilot.play_arm(engines, block, base_models=base_models, use_guard=False),
                        Unified=pilot.play_arm(engines, block, unified_model=unified_model, use_guard=False),
                    )
                    pilot.pair_batch(batch, block)
                    write_json(path, batch)
                rows.extend(pilot.pair_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                if len(rows) % 128 == 0 or len(rows) == len(seeds):
                    st = paired_win_summary(rows, "Base", "Unified")
                    print(
                        f"[confirm {part}] {len(rows):>4}/{len(seeds)} Base={st['control']} ({st['control_rate_pp']:.2f}%) "
                        f"Unified={st['treatment']} ({st['treatment_rate_pp']:.2f}%) "
                        f"delta={st['delta_pp']:+.2f}pp (net {st['net']:+d}, unk={st['unknown_pairs']})",
                        flush=True,
                    )
        report = dict(status="complete", part=part, hashes=hashes, **pilot.summarize_rows(rows))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed confirmation archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def finalize_confirm(plan: dict, parts: list[str]) -> dict:
    rows = []
    archives = {}
    for part in parts:
        folder = CONFIRM_ROOT / part
        if read_json(folder / "manifest.json") != dict(plan, part=part):
            raise ValueError(f"Protocol mismatch in {folder}")
        seeds = CONFIRM_PARTS[part]
        hashes = {}
        for j in range(0, len(seeds), WIDTH):
            p = folder / f"{j:06d}.json"
            hashes[p.name] = file_sha256(p)
            rows.extend(pilot.pair_batch(read_json(p), seeds[j : j + WIDTH]))
        part_sum = read_json(folder / "summary.json")
        if part_sum["hashes"] != hashes or part_sum["status"] != "complete":
            raise ValueError(f"Part summary mismatch in {folder}")
        archives[part] = file_sha256(folder / "summary.json")
    csv_path = CONFIRM_ROOT / "pairs.csv"
    pilot.write_pairs_csv(csv_path, rows)
    report = dict(
        status="complete" if len(parts) == len(CONFIRM_PARTS) else "partial",
        parts=parts,
        plan=plan,
        archives=archives,
        pairs_sha256=file_sha256(csv_path),
        **pilot.summarize_rows(rows),
    )
    write_json(CONFIRM_ROOT / "summary.json", report)
    return report


def run_repeat_check(args, base_models, unified_model, parts: list[str]) -> dict:
    """Re-run first 16 seeds of each completed part in reverse order at width=16."""
    rep_dir = CONFIRM_ROOT / "repeat"
    args.out = rep_dir
    mismatches = []
    checked = 0
    with managed_run(rep_dir):
        with arch.Engines(args, "confirm-repeat-16", 16) as engines:
            for part in parts:
                orig = read_json(CONFIRM_ROOT / part / "000000.json")
                seeds = CONFIRM_PARTS[part][:16]
                rev = list(reversed(seeds))
                rerun_base = list(reversed(pilot.play_arm(engines, rev, base_models=base_models, use_guard=False)))
                rerun_uni = list(reversed(pilot.play_arm(engines, rev, unified_model=unified_model, use_guard=False)))
                for idx, seed in enumerate(seeds):
                    for arm, a, b in (
                        ("Base", orig["Base"][idx], rerun_base[idx]),
                        ("Unified", orig["Unified"][idx], rerun_uni[idx]),
                    ):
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
            raise ValueError(f"Confirmation repeatability check failed: {mismatches}")
        print(f"[confirm repeat] PASSED {checked}/{checked} exact matches (width 32->16 reversed)", flush=True)
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=list(CONFIRM_PARTS))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--skip-repeat", action="store_true")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    base_models, base_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    train_summary = read_json(training.OUT / "summary.json")
    unified_model, uni_ck = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    unified_model = unified_model.to(args.student_device)

    pilot_sum, pilot_sha = verify_prerequisites(uni_ck, runtime_info)
    plan = dict(
        schema="unified-confirm-eval-v1",
        runtime=runtime_info,
        baseline_weights=base_meta["weights"],
        unified_sha256=FROZEN_MODEL_SHA,
        unified_arm=training.CFG["arm"],
        unified_params=train_summary["parameters"],
        training_summary=file_sha256(training.OUT / "summary.json"),
        pilot_summary=pilot_sha,
        pilot_pairs=pilot_sum["pairs_sha256"],
        tolerance=TOLERANCE,
        use_guard=False,
        width=WIDTH,
        prefix="LZUC",
        count=len(whole.CONFIRM_SEEDS),
        driver=file_sha256(Path(__file__)),
        pilot_driver=file_sha256(Path(pilot.__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    if not opt.summarize:
        target_parts = [opt.part] if opt.part else list(CONFIRM_PARTS)
        for part in target_parts:
            run_part(args, base_models, unified_model, plan, part)

    completed_parts = [p for p in CONFIRM_PARTS if (CONFIRM_ROOT / p / "summary.json").exists()]
    if completed_parts:
        report = finalize_confirm(plan, completed_parts)
        print("[confirm summary]", report["full"], flush=True)
        print("[confirm deaths]", report["deaths"], flush=True)
        if not opt.skip_repeat and len(completed_parts) == len(CONFIRM_PARTS):
            run_repeat_check(args, base_models, unified_model, completed_parts)


if __name__ == "__main__":
    main()
