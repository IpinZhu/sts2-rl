"""Ironclad Ascension 10 zero-shot probe: Base (4-weight), Unified-128x4, and public Teacher.

Evaluates 512 strictly disjoint A10 seeds (`LZTE000000`..`LZTE0001FF`) under strict
NoSL public observations to measure zero-shot generalization of the A0-trained
`Unified-128x4` baseline and establish the A10 teacher diagnostic ceiling.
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
from scripts import confirm_unified_student as confirm
from scripts import study_entity_architecture as arch
from scripts import train_unified_student as training
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
    TEACHER_SHA,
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


OUT_ROOT = RUNS / "local-a10-probe-v1"
WIDTH = 32
ASCENSION = 10
SEEDS = [f"LZTE{i:06X}" for i in range(512)]
PARTS = {"part0": SEEDS[:256], "part1": SEEDS[256:]}
ARMS = ("Base", "Unified128x4", "Teacher")


def a10_request(seed: str) -> dict:
    return dict(arch.request(seed), ascension=ASCENSION)


def play_arm(engines, seeds, *, base_models=None, unified_model=None, teacher=None):
    chosen_modes = sum(x is not None for x in (base_models, unified_model, teacher))
    if chosen_modes != 1:
        raise ValueError("Provide exactly one controller")
    games = [arch.Game(s) for s in seeds]
    tapes = [[] for _ in seeds]
    boss_entries = [[False, False, False] for _ in seeds]
    last_room = [0] * len(seeds)
    results = [None] * len(seeds)
    commands = {i: a10_request(s) for i, s in enumerate(seeds)}
    counters = Counter()

    while commands:
        live, actions = {}, {}
        groups = defaultdict(list)
        expert = {}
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
            last_room[i] = int(obs.tok_feats[0, 14]) if obs.in_combat else 0
            if is_boss_combat(obs) and 0 <= obs.act < 3:
                boss_entries[i][obs.act] = True
            if obs.num_actions == 1:
                actions[i] = 0
                continue
            if teacher is not None:
                expert[i] = obs
            else:
                idx = 0 if unified_model is not None else route_three_boss(obs, use_elite=False)
                groups[idx].append((i, arch.public_position(obs)))

        if expert:
            probs = teacher.probabilities(list(expert.values()))
            for i, p in zip(expert, probs, strict=True):
                actions[i] = int(p.argmax())

        for idx, items in groups.items():
            model = unified_model if unified_model is not None else base_models[idx]
            lane_ids = [t[0] for t in items]
            positions = [t[1] for t in items]
            chosen, _, _ = stable_greedy_select(model, positions, tolerance=TOLERANCE, counters=counters)
            for i, act in zip(lane_ids, chosen, strict=True):
                actions[i] = act

        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action selected during A10 probe")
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
    common = [r for r in rows if r["valid_all"]]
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
        ascension=ASCENSION,
        planned=len(rows),
        complete_triples=len(common),
        arms={arm: arm_stats(arm) for arm in ARMS},
        comparisons=dict(
            Unified128x4_minus_Base=paired_win_summary(rows, "Base", "Unified128x4"),
            Teacher_minus_Unified128x4=paired_win_summary(rows, "Unified128x4", "Teacher"),
            Teacher_minus_Base=paired_win_summary(rows, "Base", "Teacher"),
        ),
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


def run_part(args, base_models, unified_model, teacher, plan: dict, part: str) -> None:
    folder = OUT_ROOT / part
    seeds = PARTS[part]
    args.out = folder
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part))
        hashes = {}
        rows = []
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"a10-{part}", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j : j + WIDTH]
                path = folder / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    batch = dict(
                        Base=play_arm(engines, block, base_models=base_models),
                        Unified128x4=play_arm(engines, block, unified_model=unified_model),
                        Teacher=play_arm(engines, block, teacher=teacher),
                    )
                    flatten_batch(batch, block)
                    write_json(path, batch)
                rows.extend(flatten_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, len(rows), len(seeds))
                st = summarize_rows(rows)["arms"]
                print(
                    f"[a10 {part}] {len(rows):>3}/{len(seeds)} "
                    f"Base={st['Base']['won']} ({st['Base']['win_rate_pp']:.2f}%) "
                    f"Unified={st['Unified128x4']['won']} ({st['Unified128x4']['win_rate_pp']:.2f}%) "
                    f"Teacher={st['Teacher']['won']} ({st['Teacher']['win_rate_pp']:.2f}%)",
                    flush=True,
                )
        report = dict(status="complete", part=part, hashes=hashes, **summarize_rows(rows))
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Changed A10 archive in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=list(PARTS))
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    base_models, base_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    unified_model, uni_ck = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=confirm.FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    unified_model = unified_model.to(args.student_device)
    if file_sha256(args.teacher) != TEACHER_SHA:
        raise ValueError("Teacher weight mismatch")
    teacher = arch.Teacher(args)

    assert_disjoint_seeds(
        set(uni_ck["train_seeds"]),
        set(uni_ck["validation_seeds"]),
        whole.PILOT_SEEDS,
        whole.CONFIRM_SEEDS,
        whole.STALL_SEEDS,
        SEEDS,
    )
    assert_disjoint_seeds(historical_seed_set(), SEEDS)

    plan = dict(
        schema="local-a10-probe-v1",
        ascension=ASCENSION,
        runtime=runtime_info,
        baseline_weights=base_meta["weights"],
        unified_sha256=confirm.FROZEN_MODEL_SHA,
        teacher_sha256=TEACHER_SHA,
        tolerance=TOLERANCE,
        width=WIDTH,
        prefix="LZTE",
        count=len(SEEDS),
        arms=list(ARMS),
        driver=file_sha256(Path(__file__)),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    for part in [opt.part] if opt.part else list(PARTS):
        run_part(args, base_models, unified_model, teacher, plan, part)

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
        print("[a10 final arms]", {k: (v["won"], round(v["win_rate_pp"], 2)) for k, v in report["arms"].items()}, flush=True)
        print("[a10 unified - base]", report["comparisons"]["Unified128x4_minus_Base"], flush=True)
        print("[a10 teacher - unified]", report["comparisons"]["Teacher_minus_Unified128x4"], flush=True)


if __name__ == "__main__":
    main()
