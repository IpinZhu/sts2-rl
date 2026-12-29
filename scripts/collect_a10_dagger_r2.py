"""Collect Round-2 on-policy A10 DAgger corpus using 50.93% `Unified-A0A10-128x4` + public Teacher.

Round-1 error forensics revealed 279/502 (55.6%) of remaining A10 losses occur on the
Act 3 Double Boss (with highest validation KL=0.3276), because Round-1 student rollouts
used the 24% A0 baseline (only 47.6% Act 3 Boss reach). Rolling out the 50.93% Round-1
policy (78.2% Act 3 Boss reach) on 1,024 train + 128 valid unseen A10 seeds (`LZNT`/`LZNV`)
provides rich on-policy Act 2/3 & Double-Boss states labeled by the public Teacher.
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

from scripts import collect_a10_migration_corpus as r1_col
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
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_pt,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)


R1_MODEL_PATH = RUNS / "local-a10-unified-v1/training/Unified-A0A10-128x4.pt"
R1_MODEL_SHA = "f0e63e16222df30e5d84067a3781812ae057dad674de328004074901186b0c6d"
R1_ARM = "UnifiedA0A10_128x4"

OUT_ROOT = RUNS / "local-a10-unified-r2-v1"
CORPUS_ROOT = OUT_ROOT / "corpus"
NORMAL_COMBAT_STRIDE = 2
DEFAULT_ENVS = 32
ASCENSION = 10

# Strictly disjoint `LZN*` (Round-2) seed namespaces.
A10_TRAIN_SEEDS = [f"LZNT{i:06X}" for i in range(1024)]
A10_VALID_SEEDS = [f"LZNV{i:06X}" for i in range(128)]
A10_EVAL_SEEDS = [f"LZNE{i:06X}" for i in range(1024)]
A0_EVAL_SEEDS = [f"LZNC{i:06X}" for i in range(1024)]

PARTS = {
    f"a10_part{i}": A10_TRAIN_SEEDS[i * 256 : (i + 1) * 256] + A10_VALID_SEEDS[i * 32 : (i + 1) * 32]
    for i in range(4)
}


def all_prior_seeds_before_r2() -> set[str]:
    seeds = set(r1_col.all_prior_v115_seeds())
    seeds.update(r1_col.A10_TRAIN_SEEDS)
    seeds.update(r1_col.A10_VALID_SEEDS)
    seeds.update(r1_col.A0_TRAIN_SEEDS)
    seeds.update(r1_col.A0_VALID_SEEDS)
    seeds.update(r1_col.A10_EVAL_SEEDS)
    seeds.update(r1_col.A0_EVAL_SEEDS)
    return seeds


def should_record(obs, normal_combat_seen: int) -> tuple[bool, int]:
    """Keep 100% of strategy, elite, and boss multi-action frames; stride=2 on normal combat."""
    if obs.num_actions <= 1:
        return False, normal_combat_seen
    if not obs.in_combat:
        return True, normal_combat_seen
    room = int(round(float(obs.tok_feats[0, 14])))
    if room in (2, 3):
        return True, normal_combat_seen
    take = (normal_combat_seen % NORMAL_COMBAT_STRIDE) == 0
    return take, normal_combat_seen + 1


@torch.inference_mode()
def rollout_cohort(engines, seeds: list[str], teacher, student_model, *, source_name: str):
    if source_name not in ("teacher", "r1_student"):
        raise ValueError(f"Unknown source_name: {source_name}")
    is_teacher_actor = source_name == "teacher"
    games = [arch.Game(s) for s in seeds]
    normal_seen = [0] * len(seeds)
    records = [[] for _ in seeds]
    results = [None] * len(seeds)
    commands = {i: r1_col.run_request(s, ASCENSION) for i, s in enumerate(seeds)}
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
                ascension=ASCENSION,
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
                raise ValueError("Illegal action selected during Round-2 DAgger collection")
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


def prepare_plan(runtime_info: dict, *, envs: int) -> dict:
    assert_disjoint_seeds(
        all_prior_seeds_before_r2(),
        A10_TRAIN_SEEDS,
        A10_VALID_SEEDS,
        A10_EVAL_SEEDS,
        A0_EVAL_SEEDS,
    )
    return dict(
        schema="a10-dagger-r2-corpus-v1",
        ascension=ASCENSION,
        runtime=runtime_info,
        teacher_sha256=TEACHER_SHA,
        init_student_sha256=R1_MODEL_SHA,
        normal_combat_stride=NORMAL_COMBAT_STRIDE,
        block_width=int(envs),
        a10_train_count=len(A10_TRAIN_SEEDS),
        a10_valid_count=len(A10_VALID_SEEDS),
        driver=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )


def collect_part(args, student_model, plan: dict, part: str, *, envs: int) -> None:
    seeds = PARTS[part]
    folder = CORPUS_ROOT / part
    args.out = folder
    args.prefix = "LZNA"
    with managed_run(folder):
        bind_manifest(folder, dict(plan, part=part, count=len(seeds)))
        if file_sha256(args.teacher) != TEACHER_SHA:
            raise ValueError("Teacher weight mismatch")
        teacher = arch.audited_teacher(args)
        hashes = {}
        t_outcomes, s_outcomes, labels = Counter(), Counter(), Counter()
        write_progress(folder, part, 0, len(seeds))
        with arch.Engines(args, f"r2-{part}", envs) as engines:
            for j in range(0, len(seeds), envs):
                block = seeds[j : j + envs]
                path = folder / f"{j:06d}.pt"
                if not path.exists():
                    t_runs, t_samples = rollout_cohort(engines, block, teacher, student_model, source_name="teacher")
                    s_runs, s_samples = rollout_cohort(engines, block, teacher, student_model, source_name="r1_student")
                    blob = dict(
                        ascension=ASCENSION,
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
                b3 = labels["a10/teacher/boss-act3"] + labels["a10/r1_student/boss-act3"]
                print(
                    f"[collect R2 {part}] {j + len(block):>3}/{len(seeds)} "
                    f"teacher={dict(t_outcomes)} r1_student={dict(s_outcomes)} "
                    f"labels={sum(labels.values())} (boss3={b3})",
                    flush=True,
                )
                del blob
        report = dict(
            status="complete",
            part=part,
            ascension=ASCENSION,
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
    parser.add_argument("--envs", type=int, default=DEFAULT_ENVS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--engine-timeout", type=int, default=60)
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime(opt.device, engine_timeout=opt.engine_timeout, envs=opt.envs)
    student_model, _ = load_entity_checkpoint(
        R1_MODEL_PATH,
        expected_sha=R1_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=R1_ARM,
    )
    student_model = student_model.to(args.student_device)
    plan = prepare_plan(runtime_info, envs=opt.envs)

    for part in [opt.part] if opt.part else list(PARTS):
        collect_part(args, student_model, plan, part, envs=opt.envs)


if __name__ == "__main__":
    main()
