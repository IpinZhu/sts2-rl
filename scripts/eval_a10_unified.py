"""Strict NoSL whole-game paired evaluation: frozen `Unified-128x4` vs `Unified-A0A10-128x4`.

Evaluates both:
  - A10 domain migration on 1,024 unseen seeds (`LZME000000`..`LZME0003FF`)
  - A0 retention check on 1,024 unseen seeds (`LZMC000000`..`LZMC0003FF`)
Plus optional `--repeat` 128-seed reverse-order determinism audit.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_migration_corpus as col
from scripts import study_entity_architecture as arch
from scripts import train_a10_unified as train_a10
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    TOLERANCE,
    UNIFIED_MODEL_PATH,
    UNIFIED_MODEL_SHA,
    assert_disjoint_seeds,
    atomic_write_bytes,
    bind_manifest,
    file_sha256,
    is_boss_combat,
    load_entity_checkpoint,
    managed_run,
    paired_win_summary,
    read_json,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)


DEFAULT_ENVS = 16
ARMS = ("Unified128x4", "UnifiedA0A10")

MODE_SPECS = {
    "a10": dict(
        ascension=10,
        prefix="LZME",
        seeds=col.A10_EVAL_SEEDS,
        parts={f"part{i}": col.A10_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
        out_name="eval-a10-1024",
    ),
    "a0": dict(
        ascension=0,
        prefix="LZMC",
        seeds=col.A0_EVAL_SEEDS,
        parts={f"part{i}": col.A0_EVAL_SEEDS[i * 256 : (i + 1) * 256] for i in range(4)},
        out_name="eval-a0-1024",
    ),
}


@torch.inference_mode()
def play_single_model(engines, seeds: list[str], ascension: int, model):
    """Run `seeds` at `ascension` under a single EntityStudent (strict NoSL, no search/guard)."""
    games = [arch.Game(s) for s in seeds]
    tapes = [[] for _ in seeds]
    boss_entries = [[False, False, False] for _ in seeds]
    last_room = [0] * len(seeds)
    results = [None] * len(seeds)
    commands = {i: col.run_request(s, ascension) for i, s in enumerate(seeds)}
    counters = Counter()

    while commands:
        live, actions = {}, {}
        lane_ids, positions = [], []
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
                )
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            live[i] = obs
            last_room[i] = int(round(float(obs.tok_feats[0, 14]))) if obs.in_combat else 0
            if is_boss_combat(obs) and 0 <= obs.act < 3:
                boss_entries[i][obs.act] = True
            if obs.num_actions == 1:
                actions[i] = 0
                continue
            lane_ids.append(i)
            positions.append(arch.public_position(obs))

        if lane_ids:
            chosen, _, _ = stable_greedy_select(model, positions, tolerance=TOLERANCE, counters=counters)
            for i, act in zip(lane_ids, chosen, strict=True):
                actions[i] = act

        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action selected during A10 migration eval")
            tapes[i].append(a)
            games[i].decisions += 1
        commands = {i: dict(op="step", action=actions[i]) for i in live}
    return results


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

    paired = paired_win_summary(rows, "Unified128x4", "UnifiedA0A10")
    return dict(
        ascension=int(ascension),
        planned=len(rows),
        arms={arm: arm_stats(arm) for arm in ARMS},
        paired=paired,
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


def run_eval_part(
    args,
    base_model,
    cand_model,
    plan: dict,
    *,
    out_root: Path,
    part: str,
    seeds: list[str],
    ascension: int,
    envs: int,
) -> None:
    folder = out_root / part
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part, count=len(seeds)))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"ev-a{ascension}-{part}", envs) as engines:
            for j in range(0, len(seeds), envs):
                block = seeds[j : j + envs]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        Unified128x4=play_single_model(engines, block, ascension, base_model),
                        UnifiedA0A10=play_single_model(engines, block, ascension, cand_model),
                    )
                    flatten_batch(batch, block)
                    write_json(path, batch)
                rows.extend(flatten_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                sm = summarize_rows(rows, ascension)
                p = sm["paired"]
                print(
                    f"[eval A{ascension} {part}] {len(rows):>3}/{len(seeds)} "
                    f"Base={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
                    f"A0A10={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) "
                    f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, +{p['gained']}/-{p['lost']})",
                    flush=True,
                )
        report = dict(status="complete", part=part, hashes=hashes, **summarize_rows(rows, ascension))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed evaluation archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def run_repeat_check(
    args,
    cand_model,
    plan: dict,
    *,
    out_root: Path,
    part0_seeds: list[str],
    ascension: int,
    envs: int,
    repeat_count: int = 128,
) -> dict:
    """Reverse-order determinism check on the first `repeat_count` seeds of part0."""
    check_seeds = part0_seeds[:repeat_count]
    rev_seeds = list(reversed(check_seeds))
    orig_by_seed = {}
    p0 = out_root / "part0"
    for path in sorted(p0.glob("[0-9]*.json")):
        b = read_json(path)
        for g in b["UnifiedA0A10"]:
            orig_by_seed[g["run"]["seed"]] = g

    rep_dir = out_root / "repeat-reverse"
    args.out = rep_dir
    with managed_run(rep_dir):
        bind_manifest(rep_dir, dict(plan, repeat_count=len(rev_seeds), order="reversed"))
        if (rep_dir / "summary.json").exists():
            return read_json(rep_dir / "summary.json")
        mismatches = []
        with arch.Engines(args, f"rep-a{ascension}", envs) as engines:
            for j in range(0, len(rev_seeds), envs):
                block = rev_seeds[j : j + envs]
                res = play_single_model(engines, block, ascension, cand_model)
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
        print(
            f"[repeat A{ascension}] {report['exact_matches']}/{report['checked']} exact reverse-order matches",
            flush=True,
        )
        return report


def run_mode(
    args,
    runtime_info: dict,
    base_model,
    cand_model,
    cand_sha: str,
    cand_ck: dict,
    mode: str,
    *,
    part_filter: str | None,
    envs: int,
    smoke: bool,
    do_repeat: bool,
) -> None:
    spec = MODE_SPECS[mode]
    ascension = spec["ascension"]
    out_root = (col.OUT_ROOT / "smoke" / spec["out_name"]) if smoke else (col.OUT_ROOT / spec["out_name"])
    parts = {"part0": spec["seeds"][:envs]} if smoke else spec["parts"]

    if not smoke:
        assert_disjoint_seeds(
            set(cand_ck["train_seeds"]),
            set(cand_ck["validation_seeds"]),
            col.all_prior_v115_seeds(),
            spec["seeds"],
        )

    plan = dict(
        schema="a10-unified-eval-v1",
        mode=mode,
        smoke=bool(smoke),
        ascension=int(ascension),
        runtime=runtime_info,
        base_sha256=UNIFIED_MODEL_SHA,
        candidate_sha256=cand_sha,
        candidate_arm=cand_ck["arm"],
        tolerance=TOLERANCE,
        block_width=int(envs),
        prefix=spec["prefix"],
        count=sum(len(v) for v in parts.values()),
        arms=list(ARMS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    for part in [part_filter] if part_filter else list(parts):
        run_eval_part(
            args,
            base_model,
            cand_model,
            plan,
            out_root=out_root,
            part=part,
            seeds=parts[part],
            ascension=ascension,
            envs=envs,
        )

    if all((out_root / p / "summary.json").exists() for p in parts):
        rows, archives = [], {}
        for part, seeds in parts.items():
            folder = out_root / part
            for j in range(0, len(seeds), envs):
                block = seeds[j : j + envs]
                rows.extend(flatten_batch(read_json(folder / f"{j:06d}.json"), block))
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
            f"[FINAL A{ascension}] Base={p['control']}/{p['complete_pairs']} ({p['control_rate_pp']:.2f}%) -> "
            f"Unified-A0A10={p['treatment']}/{p['complete_pairs']} ({p['treatment_rate_pp']:.2f}%) | "
            f"net={p['net']:+d} ({p['delta_pp']:+.2f} pp, CI95=[{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}], "
            f"p={p['exact_p_two_sided']:.3g}, bounds={p['net_bounds']})",
            flush=True,
        )
        if do_repeat:
            rep_n = min(envs, 4) if smoke else 128
            run_repeat_check(
                args,
                cand_model,
                plan,
                out_root=out_root,
                part0_seeds=parts["part0"],
                ascension=ascension,
                envs=envs,
                repeat_count=rep_n,
            )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("a10", "a0", "both"), default="both")
    parser.add_argument("--part", choices=("part0", "part1", "part2", "part3"))
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--engine-timeout", type=int, default=60)
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    parser.add_argument("--repeat", action="store_true", help="Also run 128-seed reverse-order determinism check")
    parser.add_argument("--smoke", action="store_true")
    opt = parser.parse_args()

    envs = min(opt.envs, 4) if opt.smoke else opt.envs
    args, runtime_info = setup_v115_runtime(
        opt.device,
        engine_timeout=opt.engine_timeout,
        envs=envs,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    base_model, _ = load_entity_checkpoint(
        UNIFIED_MODEL_PATH,
        expected_sha=UNIFIED_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm="Unified128x4",
    )
    train_dir = (col.OUT_ROOT / "smoke/training") if opt.smoke else train_a10.OUT
    train_summary = read_json(train_dir / "summary.json")
    cand_path = train_dir / "Unified-A0A10-128x4.pt"
    cand_sha = train_summary["checkpoint_sha256"]
    cand_model, cand_ck = load_entity_checkpoint(
        cand_path,
        expected_sha=cand_sha,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=train_a10.CFG["arm"],
    )
    base_model = base_model.to(args.student_device)
    cand_model = cand_model.to(args.student_device)

    modes = ["a10", "a0"] if opt.mode == "both" else [opt.mode]
    for m in modes:
        run_mode(
            args,
            runtime_info,
            base_model,
            cand_model,
            cand_sha,
            cand_ck,
            m,
            part_filter=opt.part,
            envs=envs,
            smoke=opt.smoke,
            do_repeat=opt.repeat,
        )


if __name__ == "__main__":
    main()
