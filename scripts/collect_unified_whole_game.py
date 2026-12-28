"""Collect fresh v0.115.0 whole-game public teacher + 3-boss-baseline corpus.

Closes the whole-game strategy and normal-combat data gap so a single unified
1.53M EntityStudent can be trained cleanly alongside existing boss/elite shards.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import study_entity_architecture as arch
from sts2_rl.corpus import pack_public_samples, validate_corpus_dict
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
    TEACHER_SHA,
    TOLERANCE,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    is_boss_combat,
    is_elite_combat,
    load_frozen_three_boss_baseline,
    managed_run,
    read_json,
    route_three_boss,
    save_pt,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)


OUT_ROOT = RUNS / "local-unified-v115-v1"
CORPUS_ROOT = OUT_ROOT / "corpus"
WIDTH = 32
NORMAL_COMBAT_STRIDE = 2

TRAIN_SEEDS = [f"LZUT{i:06X}" for i in range(512)]
VALID_SEEDS = [f"LZUV{i:06X}" for i in range(64)]
PILOT_SEEDS = [f"LZUE{i:06X}" for i in range(2048)]
CONFIRM_SEEDS = [f"LZUC{i:06X}" for i in range(4096)]
STALL_SEEDS = [f"LZUS{i:06X}" for i in range(256)]
AUDIT_SEEDS = [f"LZUA{i:06X}" for i in range(4)]

PARTS = {
    "part0": TRAIN_SEEDS[:256] + VALID_SEEDS[:32],
    "part1": TRAIN_SEEDS[256:] + VALID_SEEDS[32:],
}


def should_record(obs, normal_combat_seen: int) -> tuple[bool, int]:
    """Keep all strategy, boss, and elite multi-action frames; stride normal combat."""
    if obs.num_actions <= 1:
        return False, normal_combat_seen
    if not obs.in_combat:
        return True, normal_combat_seen
    room = int(obs.tok_feats[0, 14])
    if room in (2, 3):  # Elite or Boss combat: keep every multi-action frame
        return True, normal_combat_seen
    take = (normal_combat_seen % NORMAL_COMBAT_STRIDE) == 0
    return take, normal_combat_seen + 1


@torch.inference_mode()
def rollout_cohort(engines, seeds, teacher, models, *, source_name: str):
    """Run `seeds` under either public teacher or frozen 3-boss baseline and label with teacher."""
    if source_name not in ("teacher", "base3boss"):
        raise ValueError(f"Unknown source_name: {source_name}")
    is_teacher_actor = source_name == "teacher"
    games = [arch.Game(s) for s in seeds]
    normal_seen = [0] * len(seeds)
    records = [[] for _ in seeds]
    results = [None] * len(seeds)
    commands = {i: arch.request(s) for i, s in enumerate(seeds)}
    counters = Counter()

    while commands:
        live = {}
        actions = {}
        selected = []
        model_groups = defaultdict(list)
        for i, (obs, error) in engines.call(commands).items():
            g = games[i]
            status, reason = arch.outcome(obs, error, g.decisions, 6000)
            if g.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(g, obs)
            if status is not None:
                results[i] = arch.episode(g, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            live[i] = obs
            if obs.num_actions == 1:
                actions[i] = 0
                continue
            take, normal_seen[i] = should_record(obs, normal_seen[i])
            if take:
                selected.append(i)
            if not is_teacher_actor:
                idx = route_three_boss(obs, use_elite=False)
                model_groups[idx].append((i, arch.public_position(obs)))

        query = [i for i in live if live[i].num_actions > 1] if is_teacher_actor else selected
        probs_map = (
            dict(zip(query, teacher.probabilities([live[i] for i in query]), strict=True))
            if query
            else {}
        )
        if is_teacher_actor:
            for i in live:
                if live[i].num_actions > 1:
                    actions[i] = int(probs_map[i].argmax())
        else:
            for idx, items in model_groups.items():
                lane_ids = [t[0] for t in items]
                positions = [t[1] for t in items]
                chosen, _, _ = stable_greedy_select(
                    models[idx], positions, tolerance=TOLERANCE, counters=counters
                )
                for i, act in zip(lane_ids, chosen, strict=True):
                    actions[i] = act

        for i in selected:
            obs = live[i]
            p = probs_map[i]
            room = int(obs.tok_feats[0, 14]) if obs.in_combat else 0
            meta = dict(
                seed=seeds[i],
                source=source_name,
                act=int(obs.act) + 1,
                combat=bool(obs.in_combat),
                room=room,
                decision=int(obs.header[1]),
                step=games[i].decisions,
            )
            records[i].append((meta, arch.public_position(obs), torch.tensor(p, dtype=torch.float32)))

        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action selected during collection")
            games[i].decisions += 1
        commands = {i: dict(op="step", action=actions[i]) for i in live}

    samples = [
        sample
        for items, run in zip(records, results, strict=True)
        if run["outcome"] in NORMAL_OUTCOMES
        for sample in items
    ]
    return results, samples


def summarize_blob(blob: dict, seeds: list[str]) -> tuple[Counter, Counter, Counter]:
    for key in ("teacher_runs", "student_runs"):
        if [r["seed"] for r in blob[key]] != seeds:
            raise ValueError(f"Seed mismatch in {key}")
    validate_corpus_dict(blob["corpus"])
    t_out = Counter(r["outcome"] for r in blob["teacher_runs"])
    s_out = Counter(r["outcome"] for r in blob["student_runs"])
    labels = Counter()
    for m in blob["corpus"]["meta"]:
        kind = "strategy" if not m["combat"] else (
            "boss" if m["room"] == 3 else ("elite" if m["room"] == 2 else "normal")
        )
        labels[f"{m['source']}/{kind}-act{m['act']}"] += 1
    return t_out, s_out, labels


def prepare_plan(runtime_info: dict, baseline_meta: dict) -> dict:
    assert_disjoint_seeds(
        historical_seed_set(),
        TRAIN_SEEDS,
        VALID_SEEDS,
        PILOT_SEEDS,
        CONFIRM_SEEDS,
        STALL_SEEDS,
        AUDIT_SEEDS,
    )
    return dict(
        schema="unified-whole-game-corpus-v1",
        runtime=runtime_info,
        teacher_sha256=TEACHER_SHA,
        baseline_weights=baseline_meta["weights"],
        normal_combat_stride=NORMAL_COMBAT_STRIDE,
        width=WIDTH,
        train_prefix="LZUT",
        train_count=len(TRAIN_SEEDS),
        valid_prefix="LZUV",
        valid_count=len(VALID_SEEDS),
        pilot_prefix="LZUE",
        pilot_count=len(PILOT_SEEDS),
        confirm_prefix="LZUC",
        confirm_count=len(CONFIRM_SEEDS),
        driver=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )


def collect_part(args, models, plan: dict, part: str) -> None:
    folder = CORPUS_ROOT / part
    seeds = PARTS[part]
    args.out = folder
    args.prefix = "LZU"
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part))
        if file_sha256(args.teacher) != TEACHER_SHA:
            raise ValueError("Teacher weight mismatch")
        teacher = arch.audited_teacher(args)
        hashes = {}
        t_outcomes, s_outcomes, labels = Counter(), Counter(), Counter()
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"uni-{part}", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j : j + WIDTH]
                path = folder / f"{j:06d}.pt"
                if not path.exists():
                    t_runs, t_samples = rollout_cohort(engines, block, teacher, models, source_name="teacher")
                    s_runs, s_samples = rollout_cohort(engines, block, teacher, models, source_name="base3boss")
                    blob = dict(
                        teacher_runs=t_runs,
                        student_runs=s_runs,
                        corpus=pack_public_samples([], t_samples + s_samples),
                    )
                    summarize_blob(blob, block)
                    save_pt(path, blob)
                else:
                    blob = torch.load(path, map_location="cpu", weights_only=True)
                to, so, lb = summarize_blob(blob, block)
                t_outcomes.update(to)
                s_outcomes.update(so)
                labels.update(lb)
                hashes[path.name] = file_sha256(path)
                write_progress(folder, part, j + len(block), len(seeds))
                print(
                    f"[collect {part}] {j + len(block)}/{len(seeds)} teacher={dict(t_outcomes)} base3boss={dict(s_outcomes)} labels={sum(labels.values())}",
                    flush=True,
                )
                del blob
        report = dict(
            status="complete",
            part=part,
            hashes=hashes,
            teacher_outcomes=dict(t_outcomes),
            student_outcomes=dict(s_outcomes),
            labels=dict(labels),
            total_labels=int(sum(labels.values())),
            audit=file_sha256(folder / "audit.json"),
        )
        dest = folder / "summary.json"
        if dest.exists() and read_json(dest) != report:
            raise ValueError(f"Archive mismatch in {folder}")
        write_json(dest, report)
        write_progress(folder, "complete", len(seeds), len(seeds), status="complete")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    models, baseline_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    plan = prepare_plan(runtime_info, baseline_meta)
    for part in [opt.part] if opt.part else list(PARTS):
        collect_part(args, models, plan, part)


if __name__ == "__main__":
    main()
