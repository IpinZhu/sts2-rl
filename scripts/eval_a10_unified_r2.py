"""Strict NoSL whole-game paired evaluation: Round-1 `Unified-A0A10-128x4` vs Round-2 `Unified-A0A10-R2-128x4`.

Evaluates both:
  - A10 on 1,024 unseen seeds (`LZNE000000`..`LZNE0003FF`)
  - A0 on 1,024 unseen seeds (`LZNC000000`..`LZNC0003FF`)
Plus 128-seed reverse-order determinism repeat check (`--repeat`).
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

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import eval_a10_unified as r1_eval
from scripts import study_entity_architecture as arch
from scripts import train_a10_unified_r2 as r2_train
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    TOLERANCE,
    assert_disjoint_seeds,
    atomic_write_bytes,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    paired_win_summary,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)


DEFAULT_ENVS = 32
ARMS = ("R1", "R2")

MODE_SPECS = {
    "a10": dict(
        ascension=10,
        prefix="LZNE",
        seeds=r2_col.A10_EVAL_SEEDS,
        parts={f"part{i}": r2_col.A10_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
        out_name="eval-a10-1024",
    ),
    "a0": dict(
        ascension=0,
        prefix="LZNC",
        seeds=r2_col.A0_EVAL_SEEDS,
        parts={f"part{i}": r2_col.A0_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
        out_name="eval-a0-1024",
    ),
}


def flatten_batch(batch: dict, seeds: list[str]) -> list[dict]:
    for arm in ARMS:
        if [g["run"]["seed"] for g in batch[arm]] != seeds:
            raise ValueError(f"Seed mismatch in {arm}")
    rows = []
    for i, seed in enumerate(seeds):
        row = dict(seed=seed)
        row["valid_pair"] = all(batch[a][i]["run"]["outcome"] in NORMAL_OUTCOMES for a in ARMS)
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


def summarize_rows(rows: list[dict], ascension: int) -> dict:
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}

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
        ascension=int(ascension),
        planned=len(rows),
        arms={arm: arm_stats(arm) for arm in ARMS},
        paired=paired_win_summary(rows, "R1", "R2"),
        excluded=[r for r in rows if not r["valid_pair"]],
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


def run_eval_part(args, r1_model, r2_model, plan: dict, *, out_root: Path, part: str, seeds: list[str], ascension: int, envs: int) -> None:
    folder = out_root / part
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part, count=len(seeds)))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"r2ev-a{ascension}-{part}", envs) as engines:
            for j in range(0, len(seeds), envs):
                block = seeds[j : j + envs]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        R1=r1_eval.play_single_model(engines, block, ascension, r1_model),
                        R2=r1_eval.play_single_model(engines, block, ascension, r2_model),
                    )
                    flatten_batch(batch, block)
                    write_json(path, batch)
                rows.extend(flatten_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                p = summarize_rows(rows, ascension)["paired"]
                print(
                    f"[eval R2 A{ascension} {part}] {len(rows):>3}/{len(seeds)} "
                    f"R1={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
                    f"R2={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) "
                    f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, +{p['gained']}/-{p['lost']})",
                    flush=True,
                )
        report = dict(status="complete", part=part, hashes=hashes, **summarize_rows(rows, ascension))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed evaluation archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def run_repeat_check(args, r2_model, plan: dict, *, out_root: Path, part0_seeds: list[str], ascension: int, envs: int, repeat_count: int = 128) -> dict:
    check_seeds = part0_seeds[:repeat_count]
    rev_seeds = list(reversed(check_seeds))
    orig_by_seed = {}
    for path in sorted((out_root / "part0").glob("[0-9]*.json")):
        b = read_json(path)
        for g in b["R2"]:
            orig_by_seed[g["run"]["seed"]] = g

    rep_dir = out_root / "repeat-reverse"
    args.out = rep_dir
    with managed_run(rep_dir):
        bind_manifest(rep_dir, dict(plan, repeat_count=len(rev_seeds), order="reversed"))
        if (rep_dir / "summary.json").exists():
            return read_json(rep_dir / "summary.json")
        mismatches = []
        with arch.Engines(args, f"r2rep-a{ascension}", envs) as engines:
            for j in range(0, len(rev_seeds), envs):
                block = rev_seeds[j : j + envs]
                res = r1_eval.play_single_model(engines, block, ascension, r2_model)
                for g in res:
                    s = g["run"]["seed"]
                    o = orig_by_seed[s]
                    if g["run"]["outcome"] != o["run"]["outcome"] or g["tape"] != o["tape"]:
                        mismatches.append(dict(seed=s, orig=o["run"]["outcome"], rep=g["run"]["outcome"]))
        report = dict(
            status="complete",
            ascension=int(ascension),
            checked=len(rev_seeds),
            exact_matches=len(rev_seeds) - len(mismatches),
            mismatches=mismatches,
        )
        write_json(rep_dir / "summary.json", report)
        print(f"[repeat R2 A{ascension}] {report['exact_matches']}/{report['checked']} exact reverse-order matches", flush=True)
        return report


def run_mode(args, runtime_info: dict, r1_model, r2_model, r2_sha: str, r2_ck: dict, mode: str, *, part_filter: str | None, envs: int, do_repeat: bool) -> None:
    spec = MODE_SPECS[mode]
    ascension = spec["ascension"]
    out_root = r2_col.OUT_ROOT / spec["out_name"]
    parts = spec["parts"]

    assert_disjoint_seeds(
        set(r2_ck["train_seeds"]),
        set(r2_ck["validation_seeds"]),
        spec["seeds"],
    )
    assert_disjoint_seeds(r2_col.all_prior_seeds_before_r2(), spec["seeds"])

    plan = dict(
        schema="a10-unified-r2-eval-v1",
        mode=mode,
        ascension=int(ascension),
        runtime=runtime_info,
        r1_sha256=r2_col.R1_MODEL_SHA,
        r2_sha256=r2_sha,
        r2_arm=r2_ck["arm"],
        tolerance=TOLERANCE,
        block_width=int(envs),
        prefix=spec["prefix"],
        count=len(spec["seeds"]),
        arms=list(ARMS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    for part in [part_filter] if part_filter else list(parts):
        run_eval_part(args, r1_model, r2_model, plan, out_root=out_root, part=part, seeds=parts[part], ascension=ascension, envs=envs)

    if all((out_root / p / "summary.json").exists() for p in parts):
        rows, archives = [], {}
        for part, seeds in parts.items():
            folder = out_root / part
            for j in range(0, len(seeds), envs):
                rows.extend(flatten_batch(read_json(folder / f"{j:06d}.json"), seeds[j : j + envs]))
            archives[part] = file_sha256(folder / "summary.json")
        csv_path = out_root / "pairs.csv"
        write_csv(csv_path, rows)
        report = dict(
            status="complete",
            plan=plan,
            archives=archives,
            pairs_sha256=file_sha256(csv_path),
            **summarize_rows(rows, ascension),
        )
        write_json(out_root / "summary.json", report)
        p = report["paired"]
        print(
            f"[FINAL R2 A{ascension}] R1={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
            f"R2={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) | "
            f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, CI95=[{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}], "
            f"p={p['exact_p_two_sided']:.3g}, bounds={p['net_bounds']})",
            flush=True,
        )
        if do_repeat:
            run_repeat_check(args, r2_model, plan, out_root=out_root, part0_seeds=parts["part0"], ascension=ascension, envs=envs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("a10", "a0", "both"), default="both")
    parser.add_argument("--part", choices=("part0", "part1", "part2", "part3"))
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--engine-timeout", type=int, default=60)
    parser.add_argument("--repeat", action="store_true")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime(opt.device, engine_timeout=opt.engine_timeout, envs=opt.envs)
    r1_model, _ = load_entity_checkpoint(
        r2_col.R1_MODEL_PATH,
        expected_sha=r2_col.R1_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=r2_col.R1_ARM,
    )
    train_summary = read_json(r2_train.OUT / "summary.json")
    r2_sha = train_summary["checkpoint_sha256"]
    r2_model, r2_ck = load_entity_checkpoint(
        r2_train.MODEL_PATH,
        expected_sha=r2_sha,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=r2_train.CFG["arm"],
    )
    r1_model = r1_model.to(args.student_device)
    r2_model = r2_model.to(args.student_device)

    for m in (["a10", "a0"] if opt.mode == "both" else [opt.mode]):
        run_mode(args, runtime_info, r1_model, r2_model, r2_sha, r2_ck, m, part_filter=opt.part, envs=opt.envs, do_repeat=opt.repeat)


if __name__ == "__main__":
    main()
