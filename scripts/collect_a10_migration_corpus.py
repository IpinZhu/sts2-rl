"""Collect v0.115.0 Ironclad A10 + A0-anchor dual-trajectory corpus for cross-ascension migration.

Runs both the public Teacher and the frozen A0 `Unified-128x4` policy on strictly
disjoint A10 seeds (`LZMT`/`LZMV`) and A0 anchor seeds (`LZM0`/`LZM1`), recording
strictly NoSL Format-28 observations with Teacher soft probabilities:
  - 100% of multi-action strategy, Elite, and Boss frames (including Act 3 Double Boss)
  - stride=2 on normal combat frames (keeps full archive compact for 16 GB RAM servers)
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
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
    UNIFIED_MODEL_PATH,
    UNIFIED_MODEL_SHA,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_pt,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)


OUT_ROOT = RUNS / "local-a10-unified-v1"
CORPUS_ROOT = OUT_ROOT / "corpus"
NORMAL_COMBAT_STRIDE = 2
DEFAULT_ENVS = 16

# Strictly disjoint `LZM*` (Migration) seed families.
A10_TRAIN_SEEDS = [f"LZMT{i:06X}" for i in range(768)]
A10_VALID_SEEDS = [f"LZMV{i:06X}" for i in range(96)]
A0_TRAIN_SEEDS = [f"LZM0{i:06X}" for i in range(256)]
A0_VALID_SEEDS = [f"LZM1{i:06X}" for i in range(64)]

A10_EVAL_SEEDS = [f"LZME{i:06X}" for i in range(1024)]
A0_EVAL_SEEDS = [f"LZMC{i:06X}" for i in range(1024)]

PARTS = {
    "a10_part0": (10, A10_TRAIN_SEEDS[0:256] + A10_VALID_SEEDS[0:32]),
    "a10_part1": (10, A10_TRAIN_SEEDS[256:512] + A10_VALID_SEEDS[32:64]),
    "a10_part2": (10, A10_TRAIN_SEEDS[512:768] + A10_VALID_SEEDS[64:96]),
    "a0_part0": (0, A0_TRAIN_SEEDS + A0_VALID_SEEDS),
}


def all_prior_v115_seeds() -> set[str]:
    """Include historical seeds plus all unified / ablation / RQ2 / A10-probe seeds."""
    seeds = historical_seed_set()
    extra_prefixes = (
        ("LZUT", 512),
        ("LZUV", 64),
        ("LZUE", 2048),
        ("LZUC", 4096),
        ("LZUS", 256),
        ("LZUA", 4),
        ("LZTE", 512),
        ("LZRK", 64),
        ("LZR0", 512),
        ("LZR1", 512),
    )
    for prefix, count in extra_prefixes:
        seeds.update(f"{prefix}{i:06X}" for i in range(count))
    return seeds


def run_request(seed: str, ascension: int) -> dict:
    return dict(arch.request(seed), ascension=int(ascension))


def should_record(obs, normal_combat_seen: int) -> tuple[bool, int]:
    """Keep all strategy, elite, and boss multi-action frames; stride normal combat."""
    if obs.num_actions <= 1:
        return False, normal_combat_seen
    if not obs.in_combat:
        return True, normal_combat_seen
    room = int(round(float(obs.tok_feats[0, 14])))
    if room in (2, 3):  # Elite or Boss (including Act 3 Double Boss)
        return True, normal_combat_seen
    take = (normal_combat_seen % NORMAL_COMBAT_STRIDE) == 0
    return take, normal_combat_seen + 1


@torch.inference_mode()
def rollout_cohort(engines, seeds: list[str], ascension: int, teacher, student_model, *, source_name: str):
    """Roll out `seeds` at `ascension` under Teacher or frozen Unified-128x4, labeled by Teacher."""
    if source_name not in ("teacher", "unified_a0"):
        raise ValueError(f"Unknown source_name: {source_name}")
    is_teacher_actor = source_name == "teacher"
    games = [arch.Game(s) for s in seeds]
    normal_seen = [0] * len(seeds)
    records = [[] for _ in seeds]
    results = [None] * len(seeds)
    commands = {i: run_request(s, ascension) for i, s in enumerate(seeds)}
    counters = Counter()

    while commands:
        live = {}
        actions = {}
        selected = []
        student_lanes = []
        student_positions = []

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
                student_lanes.append(i)
                student_positions.append(arch.public_position(obs))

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
        elif student_lanes:
            chosen, _, _ = stable_greedy_select(
                student_model, student_positions, tolerance=TOLERANCE, counters=counters
            )
            for i, act in zip(student_lanes, chosen, strict=True):
                actions[i] = act

        for i in selected:
            obs = live[i]
            p = probs_map[i]
            room = int(round(float(obs.tok_feats[0, 14]))) if obs.in_combat else 0
            meta = dict(
                seed=seeds[i],
                ascension=int(ascension),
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
                raise ValueError("Illegal action selected during A10 migration collection")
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
        kind = (
            "strategy"
            if not m["combat"]
            else ("boss" if m["room"] == 3 else ("elite" if m["room"] == 2 else "normal"))
        )
        labels[f"a{m['ascension']}/{m['source']}/{kind}-act{m['act']}"] += 1
    return t_out, s_out, labels


def prepare_plan(runtime_info: dict, *, envs: int, smoke: bool) -> dict:
    assert_disjoint_seeds(
        all_prior_v115_seeds(),
        A10_TRAIN_SEEDS,
        A10_VALID_SEEDS,
        A0_TRAIN_SEEDS,
        A0_VALID_SEEDS,
        A10_EVAL_SEEDS,
        A0_EVAL_SEEDS,
    )
    return dict(
        schema="a10-migration-corpus-v1",
        smoke=bool(smoke),
        runtime=runtime_info,
        teacher_sha256=TEACHER_SHA,
        init_student_sha256=UNIFIED_MODEL_SHA,
        normal_combat_stride=NORMAL_COMBAT_STRIDE,
        block_width=int(envs),
        a10_train_count=len(A10_TRAIN_SEEDS),
        a10_valid_count=len(A10_VALID_SEEDS),
        a0_train_count=len(A0_TRAIN_SEEDS),
        a0_valid_count=len(A0_VALID_SEEDS),
        driver=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )


def collect_part(
    args,
    student_model,
    plan: dict,
    part: str,
    *,
    corpus_root: Path,
    envs: int,
    smoke: bool,
) -> None:
    ascension, full_seeds = PARTS[part]
    seeds = full_seeds[:envs] if smoke else full_seeds
    folder = corpus_root / part
    args.out = folder
    args.prefix = "LZMA"
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part, ascension=ascension, count=len(seeds)))
        if file_sha256(args.teacher) != TEACHER_SHA:
            raise ValueError("Teacher weight mismatch")
        teacher = arch.audited_teacher(args)
        hashes = {}
        t_outcomes, s_outcomes, labels = Counter(), Counter(), Counter()
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"mig-{part}", envs) as engines:
            for j in range(0, len(seeds), envs):
                block = seeds[j : j + envs]
                path = folder / f"{j:06d}.pt"
                if not path.exists():
                    t_runs, t_samples = rollout_cohort(
                        engines, block, ascension, teacher, student_model, source_name="teacher"
                    )
                    s_runs, s_samples = rollout_cohort(
                        engines, block, ascension, teacher, student_model, source_name="unified_a0"
                    )
                    blob = dict(
                        ascension=int(ascension),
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
                    f"[collect {part} A{ascension}] {j + len(block):>3}/{len(seeds)} "
                    f"teacher={dict(t_outcomes)} unified_a0={dict(s_outcomes)} labels={sum(labels.values())}",
                    flush=True,
                )
                del blob
        report = dict(
            status="complete",
            part=part,
            ascension=int(ascension),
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
    parser.add_argument("--part", choices=list(PARTS))
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS,
                        help="Parallel headless engine processes (16 recommended on 16 GB RAM server)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--engine-timeout", type=int, default=60)
    parser.add_argument("--allow-rebuilt-engine", action="store_true",
                        help="Skip exact Windows Sts2Headless.dll SHA check if rebuilt locally on Linux")
    parser.add_argument("--smoke", action="store_true", help="Run tiny 1-block smoke test into smoke/ subdir")
    opt = parser.parse_args()

    envs = min(opt.envs, 4) if opt.smoke else opt.envs
    corpus_root = (OUT_ROOT / "smoke/corpus") if opt.smoke else CORPUS_ROOT
    args, runtime_info = setup_v115_runtime(
        opt.device,
        engine_timeout=opt.engine_timeout,
        envs=envs,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    student_model, _ = load_entity_checkpoint(
        UNIFIED_MODEL_PATH,
        expected_sha=UNIFIED_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm="Unified128x4",
    )
    student_model = student_model.to(args.student_device)
    plan = prepare_plan(runtime_info, envs=envs, smoke=opt.smoke)

    parts = [opt.part] if opt.part else (["a10_part0", "a0_part0"] if opt.smoke else list(PARTS))
    for part in parts:
        collect_part(args, student_model, plan, part, corpus_root=corpus_root, envs=envs, smoke=opt.smoke)


if __name__ == "__main__":
    main()
