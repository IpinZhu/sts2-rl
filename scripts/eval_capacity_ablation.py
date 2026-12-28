"""Three-arm paired capacity ablation on 1,024 fresh A0 seeds (`LZAE000000`..`LZAE0003FF`).

Compares on identical openings (zero teacher, zero search, zero guard):
  - Base:         Old frozen 4-weight 3-Boss baseline (1,550,084 total params)
  - Unified64x2:  Single 387,521-param network trained on the exact 846K corpus & 16k recipe
  - Unified128x4: Frozen single 1,526,657-param network on the same 846K corpus & 16k recipe
Cleanly decomposes total gain into:
  (1) Unified64x2 - Base        (new v0.115.0 whole-game corpus + 8-stratum 16k recipe at 387K)
  (2) Unified128x4 - Unified64x2 (pure capacity scaling: 387K -> 1.53M on identical corpus/recipe)
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_unified_whole_game as whole
from scripts import confirm_unified_student as confirm
from scripts import eval_a10_probe as a10
from scripts import eval_unified_student as pilot
from scripts import study_entity_architecture as arch
from scripts import train_ablation_64x2 as abl64
from scripts import train_unified_student as uni128
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    TOLERANCE,
    assert_disjoint_seeds,
    atomic_write_bytes,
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


WIDTH = 32
OUT_ROOT = whole.OUT_ROOT / "ablation-64x2-eval"
SEEDS = [f"LZAE{i:06X}" for i in range(1024)]
PARTS = {"part0": SEEDS[:512], "part1": SEEDS[512:]}
ARMS = ("Base", "Unified64x2", "Unified128x4")


def flatten_batch(batch: dict, seeds: list[str]) -> list[dict]:
    for arm in ARMS:
        if [g["run"]["seed"] for g in batch[arm]] != seeds:
            raise ValueError(f"Seed mismatch in {arm}")
    rows = []
    for i, seed in enumerate(seeds):
        row = dict(seed=seed)
        row["valid_all"] = all(batch[a][i]["run"]["outcome"] in NORMAL_OUTCOMES for a in ARMS)
        for arm in ARMS:
            g = batch[arm][i]
            r = g["run"]
            row[arm] = r["outcome"]
            row[arm + "_reason"] = r["reason"] or ""
            row[arm + "_act"] = int(r["act"]) + 1
            row[arm + "_floor"] = int(r["floor"])
            row[arm + "_steps"] = int(r["decisions"])
            row[arm + "_room"] = int(g["last_room"])
            row[arm + "_final"] = bool(g["boss_entries"][2])
        rows.append(row)
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}
    common = [r for r in rows if r["valid_all"]]

    def arm_stats(arm: str) -> dict:
        valid = [r for r in rows if r[arm] in NORMAL_OUTCOMES]
        n = len(valid)
        won = sum(r[arm] == "won" for r in valid)
        act2 = sum(r[arm + "_act"] >= 2 for r in valid)
        act3 = sum(r[arm + "_act"] >= 3 for r in valid)
        final = sum(r[arm + "_final"] for r in valid)
        deaths = Counter()
        for r in valid:
            if r[arm] == "lost":
                deaths[f"act{r[arm + '_act']}_{room_names.get(r[arm + '_room'], 'other')}"] += 1
        return dict(
            complete=n,
            unknown=len(rows) - n,
            won=won,
            win_rate_pp=100.0 * won / n if n else 0.0,
            act2=act2,
            act2_pp=100.0 * act2 / n if n else 0.0,
            act3=act3,
            act3_pp=100.0 * act3 / n if n else 0.0,
            final_reached=final,
            final_win_rate_pp=100.0 * won / final if final else 0.0,
            outcomes=dict(Counter(r[arm] for r in rows)),
            deaths=dict(sorted(deaths.items())),
        )

    return dict(
        planned=len(rows),
        complete_triples=len(common),
        arms={arm: arm_stats(arm) for arm in ARMS},
        comparisons=dict(
            Unified64x2_minus_Base=paired_win_summary(rows, "Base", "Unified64x2"),
            Unified128x4_minus_Unified64x2=paired_win_summary(rows, "Unified64x2", "Unified128x4"),
            Unified128x4_minus_Base=paired_win_summary(rows, "Base", "Unified128x4"),
        ),
        halves=[
            dict(
                Unified64x2_minus_Base=paired_win_summary(rows[i : i + 512], "Base", "Unified64x2"),
                Unified128x4_minus_Unified64x2=paired_win_summary(rows[i : i + 512], "Unified64x2", "Unified128x4"),
            )
            for i in range(0, len(rows), 512)
        ],
        excluded=[r for r in rows if not r["valid_all"]],
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())

    def _w(tmp: Path):
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    atomic_write_bytes(path, _w)


def run_part(args, base_models, model_64, model_128, plan: dict, part: str) -> None:
    folder = OUT_ROOT / part
    seeds = PARTS[part]
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"abl-{part}", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j : j + WIDTH]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        Base=pilot.play_arm(engines, block, base_models=base_models, use_guard=False),
                        Unified64x2=pilot.play_arm(engines, block, unified_model=model_64, use_guard=False),
                        Unified128x4=pilot.play_arm(engines, block, unified_model=model_128, use_guard=False),
                    )
                    flatten_batch(batch, block)
                    write_json(path, batch)
                rows.extend(flatten_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                if len(rows) % 128 == 0 or len(rows) == len(seeds):
                    st = summarize_rows(rows)["arms"]
                    print(
                        f"[ablation {part}] {len(rows):>3}/{len(seeds)} "
                        f"Base={st['Base']['won']} ({st['Base']['win_rate_pp']:.2f}%) "
                        f"64x2={st['Unified64x2']['won']} ({st['Unified64x2']['win_rate_pp']:.2f}%) "
                        f"128x4={st['Unified128x4']['won']} ({st['Unified128x4']['win_rate_pp']:.2f}%)",
                        flush=True,
                    )
        report = dict(status="complete", part=part, hashes=hashes, **summarize_rows(rows))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed ablation archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def run_repeat_check(args, base_models, model_64, model_128, parts: list[str]) -> dict:
    rep_dir = OUT_ROOT / "repeat"
    args.out = rep_dir
    mismatches = []
    checked = 0
    with managed_run(rep_dir):
        with arch.Engines(args, "abl-repeat-16", 16) as engines:
            for part in parts:
                orig = read_json(OUT_ROOT / part / "000000.json")
                seeds = PARTS[part][:16]
                rev = list(reversed(seeds))
                reruns = dict(
                    Base=list(reversed(pilot.play_arm(engines, rev, base_models=base_models, use_guard=False))),
                    Unified64x2=list(reversed(pilot.play_arm(engines, rev, unified_model=model_64, use_guard=False))),
                    Unified128x4=list(reversed(pilot.play_arm(engines, rev, unified_model=model_128, use_guard=False))),
                )
                for idx, seed in enumerate(seeds):
                    for arm in ARMS:
                        checked += 1
                        a, b = orig[arm][idx], reruns[arm][idx]
                        if a["tape"] != b["tape"] or a["run"] != b["run"]:
                            mismatches.append(dict(part=part, seed=seed, arm=arm))
        report = dict(status="passed" if not mismatches else "failed", checked_games=checked, mismatches=mismatches)
        write_json(rep_dir / "summary.json", report)
        if mismatches:
            raise ValueError(f"Ablation repeatability check failed: {mismatches}")
        print(f"[ablation repeat] PASSED {checked}/{checked} exact matches (width 32->16 reversed)", flush=True)
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=list(PARTS))
    parser.add_argument("--skip-repeat", action="store_true")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    base_models, base_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    abl_summary = read_json(abl64.OUT / "summary.json")
    model_64, ck_64 = load_entity_checkpoint(
        abl64.MODEL_PATH,
        expected_sha=abl_summary["checkpoint_sha256"],
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=abl64.CFG["arm"],
    )
    model_64 = model_64.to(args.student_device)
    model_128, ck_128 = load_entity_checkpoint(
        uni128.MODEL_PATH,
        expected_sha=confirm.FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=uni128.CFG["arm"],
    )
    model_128 = model_128.to(args.student_device)

    assert_disjoint_seeds(
        set(ck_128["train_seeds"]),
        set(ck_128["validation_seeds"]),
        whole.PILOT_SEEDS,
        whole.CONFIRM_SEEDS,
        whole.STALL_SEEDS,
        a10.SEEDS,
        SEEDS,
    )
    assert_disjoint_seeds(historical_seed_set(), SEEDS)

    plan = dict(
        schema="unified-capacity-ablation-eval-v1",
        runtime=runtime_info,
        baseline_weights=base_meta["weights"],
        unified_64x2_sha256=abl_summary["checkpoint_sha256"],
        unified_128x4_sha256=confirm.FROZEN_MODEL_SHA,
        ablation_train_summary=file_sha256(abl64.OUT / "summary.json"),
        tolerance=TOLERANCE,
        use_guard=False,
        width=WIDTH,
        prefix="LZAE",
        count=len(SEEDS),
        arms=list(ARMS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    for part in [opt.part] if opt.part else list(PARTS):
        run_part(args, base_models, model_64, model_128, plan, part)

    if all((OUT_ROOT / p / "summary.json").exists() for p in PARTS):
        rows, archives = [], {}
        for part, seeds in PARTS.items():
            folder = OUT_ROOT / part
            for j in range(0, len(seeds), WIDTH):
                rows.extend(flatten_batch(read_json(folder / f"{j:06d}.json"), seeds[j : j + WIDTH]))
            archives[part] = file_sha256(folder / "summary.json")
        csv_path = OUT_ROOT / "triples.csv"
        write_csv(csv_path, rows)
        report = dict(
            status="complete",
            plan=plan,
            archives=archives,
            triples_sha256=file_sha256(csv_path),
            **summarize_rows(rows),
        )
        write_json(OUT_ROOT / "summary.json", report)
        print("[ablation arms]", {k: (v["won"], round(v["win_rate_pp"], 2)) for k, v in report["arms"].items()}, flush=True)
        print("[64x2 - Base]", report["comparisons"]["Unified64x2_minus_Base"], flush=True)
        print("[128x4 - 64x2]", report["comparisons"]["Unified128x4_minus_Unified64x2"], flush=True)
        print("[128x4 - Base]", report["comparisons"]["Unified128x4_minus_Base"], flush=True)
        if not opt.skip_repeat:
            run_repeat_check(args, base_models, model_64, model_128, list(PARTS))


if __name__ == "__main__":
    main()
