"""Unseen paired evaluation: `Unified-A0A10-R2-128x4` vs Teacher-Free RL v2 (`Unified-A0A10-RL2-128x4`).

Evaluates on brand-new strictly disjoint blind holdout seeds NEVER seen during RL v2
self-play or validation:
  - A10: 1,024 seeds (`RL2E000000`..`RL2E0003FF`)
  - A0:  1,024 seeds (`RL2C000000`..`RL2C0003FF`)
Plus 128-seed reverse-order exact determinism check (`--repeat`).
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

from scripts import eval_a10_unified as r1_eval
from scripts import study_entity_architecture as arch
from scripts import train_a10_teacher_free_rest as rl2_train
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


DEFAULT_ENVS = 16
ARMS = ("R2", "RL2")

MODE_SPECS = {
    "a10": dict(
        ascension=10,
        prefix="RL2E",
        seeds=rl2_train.A10_EVAL_SEEDS,
        parts={f"part{i}": rl2_train.A10_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
        out_name="eval-a10-1024",
    ),
    "a0": dict(
        ascension=0,
        prefix="RL2C",
        seeds=rl2_train.A0_EVAL_SEEDS,
        parts={f"part{i}": rl2_train.A0_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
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
        paired=paired_win_summary(rows, "R2", "RL2"),
        excluded=[r for r in rows if not r["valid_pair"]],
    )


def write_pairs_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "seed", "valid_pair",
        "R2", "R2_reason", "R2_act", "R2_floor", "R2_steps", "R2_room", "R2_final",
        "RL2", "RL2_reason", "RL2_act", "RL2_floor", "RL2_steps", "RL2_room", "RL2_final",
    ]
    def _dump(tmp: Path):
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    atomic_write_bytes(path, _dump)


def eval_part(args, engines, part_dir: Path, part_name: str, seeds: list[str], ascension: int, r2_model, rl2_model, plan: dict, width: int):
    args.out = part_dir
    with managed_run(part_dir):
        bind_manifest(part_dir, dict(plan, part=part_name, seeds_count=len(seeds)))
        summary_path = part_dir / "summary.json"
        if summary_path.exists():
            rows = []
            for j in range(0, len(seeds), width):
                rows.extend(flatten_batch(read_json(part_dir / f"{j:06d}.json"), seeds[j : j + width]))
            return rows, file_sha256(summary_path)

        rows = []
        hashes = {}
        write_progress(part_dir, f"eval-{part_name}", 0, len(seeds))
        for j in range(0, len(seeds), width):
            block = seeds[j : j + width]
            bpath = part_dir / f"{j:06d}.json"
            if bpath.exists():
                batch = read_json(bpath)
            else:
                batch = dict(
                    R2=r1_eval.play_single_model(engines, block, ascension, r2_model),
                    RL2=r1_eval.play_single_model(engines, block, ascension, rl2_model),
                )
                flatten_batch(batch, block)
                write_json(bpath, batch)
            rows.extend(flatten_batch(batch, block))
            hashes[bpath.name] = file_sha256(bpath)
            write_progress(part_dir, f"eval-{part_name}", len(rows), len(seeds))
            p = paired_win_summary(rows, "R2", "RL2")
            print(
                f"[eval A{ascension} {part_name}] {len(rows):3d}/{len(seeds)} "
                f"R2={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
                f"RL2={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) "
                f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, +{p['gained']}/-{p['lost']})",
                flush=True,
            )

        sm = dict(status="complete", part=part_name, hashes=hashes, **summarize_rows(rows, ascension))
        write_json(summary_path, sm)
        write_progress(part_dir, "complete", len(seeds), len(seeds), status="complete")
        return rows, file_sha256(summary_path)


def run_repeat_check(args, engines, out_dir: Path, seeds: list[str], ascension: int, rl2_model, width: int, n_check: int) -> dict:
    rep_dir = out_dir / "repeat-reverse"
    rep_dir.mkdir(parents=True, exist_ok=True)
    summary_path = rep_dir / "summary.json"
    if summary_path.exists():
        return read_json(summary_path)

    orig_tapes = {}
    p0 = out_dir / "part0"
    for j in range(0, n_check, width):
        batch = read_json(p0 / f"{j:06d}.json")
        for g in batch["RL2"]:
            orig_tapes[g["run"]["seed"]] = (g["run"]["outcome"], g["tape"])

    rev_seeds = list(reversed(seeds[:n_check]))
    args.out = rep_dir
    mismatches = []
    checked = 0
    for j in range(0, len(rev_seeds), width):
        block = rev_seeds[j : j + width]
        res = r1_eval.play_single_model(engines, block, ascension, rl2_model)
        for g in res:
            s = g["run"]["seed"]
            exp_out, exp_tape = orig_tapes[s]
            if g["run"]["outcome"] != exp_out or g["tape"] != exp_tape:
                mismatches.append(dict(seed=s, orig=exp_out, repeat=g["run"]["outcome"]))
            checked += 1

    rep = dict(status="complete", ascension=ascension, checked=checked, exact_matches=checked - len(mismatches), mismatches=mismatches)
    write_json(summary_path, rep)
    print(f"[repeat A{ascension}] {rep['exact_matches']}/{rep['checked']} exact reverse-order matches", flush=True)
    if mismatches:
        raise RuntimeError(f"Reverse-order determinism mismatch on A{ascension}: {mismatches[:3]}")
    return rep


def run_mode(mode: str, opt, args, info, r2_model, rl2_model, rl2_ck, rl2_sha: str, rl2_path: Path):
    spec = MODE_SPECS[mode]
    ascension = spec["ascension"]
    width = opt.envs
    if opt.smoke:
        out_dir = rl2_train.OUT_ROOT / "smoke" / f"eval-a{ascension}-{opt.candidate}"
        seeds = spec["seeds"][:8]
        parts = {"part0": seeds}
        n_repeat = 4
    else:
        suffix = "" if opt.candidate == "best" else f"-{opt.candidate}"
        out_dir = rl2_train.OUT_ROOT / f"{spec['out_name']}{suffix}"
        seeds = spec["seeds"]
        parts = spec["parts"]
        n_repeat = 128

    all_seen = (
        rl2_train.all_prior_seeds_before_rl2()
        | set(rl2_train.A10_TRAIN_SEEDS)
        | set(rl2_train.A0_TRAIN_SEEDS)
        | set(rl2_train.A10_VAL_SEEDS)
        | set(rl2_train.A0_VAL_SEEDS)
        | set(rl2_ck.get("train_seeds", ()))
        | set(rl2_ck.get("validation_seeds", ()))
    )
    assert_disjoint_seeds(all_seen, spec["seeds"])

    plan = dict(
        schema="a10-teacher-free-rest-v2-eval",
        mode=mode,
        ascension=ascension,
        candidate=opt.candidate,
        candidate_file=rl2_path.name,
        runtime=info,
        r2_sha256=rl2_train.INIT_MODEL_SHA,
        rl2_sha256=rl2_sha,
        rl2_arm=rl2_ck["arm"],
        rl2_iteration=int(rl2_ck.get("iteration", -1)),
        tolerance=TOLERANCE,
        block_width=width,
        prefix=spec["prefix"],
        count=len(seeds),
        arms=list(ARMS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        args.out = out_dir
        all_rows = []
        part_hashes = {}
        with arch.Engines(args, f"eval-a{ascension}", width) as engines:
            for pname, pseeds in parts.items():
                rows, h = eval_part(args, engines, out_dir / pname, pname, pseeds, ascension, r2_model, rl2_model, plan, width)
                all_rows.extend(rows)
                part_hashes[pname] = h

            csv_path = out_dir / "pairs.csv"
            write_pairs_csv(csv_path, all_rows)
            sm = dict(
                status="complete",
                plan=plan,
                archives=part_hashes,
                pairs_sha256=file_sha256(csv_path),
                **summarize_rows(all_rows, ascension),
            )
            write_json(out_dir / "summary.json", sm)
            write_progress(out_dir, "complete", len(all_rows), len(seeds), status="complete")
            p = sm["paired"]
            print(
                f"[FINAL A{ascension}] R2={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
                f"RL2({opt.candidate})={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) | "
                f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, CI95=[{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}], "
                f"p={p['exact_p_two_sided']:.5g}, bounds={p['net_bounds']})",
                flush=True,
            )

            if opt.repeat:
                run_repeat_check(args, engines, out_dir, seeds, ascension, rl2_model, width, n_repeat)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("a10", "a0", "both"), default="both")
    parser.add_argument("--candidate", choices=("best", "final"), default="best")
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    args, info = setup_v115_runtime("cuda", envs=opt.envs, require_exact_engine_sha=not opt.allow_rebuilt_engine)
    train_dir = rl2_train.OUT_ROOT / "smoke" / "training" if opt.smoke else rl2_train.TRAIN_OUT
    rl2_path = train_dir / (
        "Unified-A0A10-RL2-best.pt" if opt.candidate == "best" else "Unified-A0A10-RL2-final.pt"
    )
    train_summary = read_json(train_dir / "summary.json")
    expected_sha = train_summary[opt.candidate]["sha256"]

    r2_model, _ = load_entity_checkpoint(
        rl2_train.INIT_MODEL_PATH,
        expected_sha=rl2_train.INIT_MODEL_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=rl2_train.INIT_MODEL_ARM,
    )
    rl2_model, rl2_ck = load_entity_checkpoint(
        rl2_path,
        expected_sha=expected_sha,
        vocab_sha=info["vocab_sha256"],
    )
    r2_model = r2_model.to("cuda").eval()
    rl2_model = rl2_model.to("cuda").eval()

    modes = ("a10", "a0") if opt.mode == "both" else (opt.mode,)
    for m in modes:
        run_mode(m, opt, args, info, r2_model, rl2_model, rl2_ck, expected_sha, rl2_path)


if __name__ == "__main__":
    main()
