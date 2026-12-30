"""Stage 1A: Strictly teacher-free self-play value corpus collection (`V_phi`).

Uses ONLY our own `Unified-A0A10-R2-128x4.pt` policy (ZERO teacher loaded or queried!)
to generate 11,520 complete self-play runs across brand-new `VMP*` seeds:
  - A10 train: 4,096 seeds x 2 (1 greedy + 1 dedup focused-fork) = 8,192 A10 games
  - A10 valid:   512 seeds x 2 (1 greedy + 1 dedup focused-fork) = 1,024 A10 games
  - A0  train: 1,024 seeds x 2 (1 greedy + 1 dedup focused-fork) = 2,048 A0 games
  - A0  valid:   128 seeds x 2 (1 greedy + 1 dedup focused-fork) =   256 A0 games

Every normal-ending run labels each sampled strictly-public Format-28 state with 4 exact
empirical outcomes: `[win_run, win_combat, exit_hp_frac, reach_next_act]`.
Non-normal runs (`truncated`, `engine_failed`) are strictly excluded and accounted separately.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_migration_corpus as col
from scripts import study_entity_architecture as arch
from scripts import train_a10_teacher_free_rest as rl2
from sts2_rl.entity_student import collate_public, public_position
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_pt,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from sts2_rl.teacher_free_rest import sample_dedup_focused
from sts2_rl.value_net import (
    StateOnlyPosition,
    pack_value_shard,
    state_only_from_obs,
    validate_value_shard,
)


OUT_ROOT = RUNS / "local-value-mpc-v1"
CORPUS_ROOT = OUT_ROOT / "corpus"

POLICY_PATH = rl2.INIT_MODEL_PATH
POLICY_SHA = rl2.INIT_MODEL_SHA
POLICY_ARM = rl2.INIT_MODEL_ARM

# Strictly disjoint `VMP*` namespaces.
A10_TRAIN_SEEDS = [f"VMPT{i:06X}" for i in range(4096)]
A10_VALID_SEEDS = [f"VMPV{i:06X}" for i in range(512)]
A0_TRAIN_SEEDS = [f"VMP0{i:06X}" for i in range(1024)]
A0_VALID_SEEDS = [f"VMP1{i:06X}" for i in range(128)]
MPC_CALIB_SEEDS = [f"VMPK{i:06X}" for i in range(64)]
MPC_A10_EVAL_SEEDS = [f"VMPE{i:06X}" for i in range(512)]
MPC_A0_EVAL_SEEDS = [f"VMPC{i:06X}" for i in range(512)]

A10_ALL = A10_TRAIN_SEEDS + A10_VALID_SEEDS  # 4,608 seeds -> 4 parts of 1,152 seeds
A0_ALL = A0_TRAIN_SEEDS + A0_VALID_SEEDS     # 1,152 seeds -> 1 part of 1,152 seeds

PARTS = {
    "a10_part0": (10, A10_ALL[0:1152]),
    "a10_part1": (10, A10_ALL[1152:2304]),
    "a10_part2": (10, A10_ALL[2304:3456]),
    "a10_part3": (10, A10_ALL[3456:4608]),
    "a0_part0": (0, A0_ALL),
}

EXPLORE_CFG = dict(p_max_thresh=0.65, min_group_p=0.20, top_k=3, temp=0.80)
BATCH_SEEDS = 32


def all_prior_seeds_before_vmp() -> set[str]:
    return (
        rl2.all_prior_seeds_before_rl2()
        | set(rl2.A10_TRAIN_SEEDS)
        | set(rl2.A0_TRAIN_SEEDS)
        | set(rl2.A10_VAL_SEEDS)
        | set(rl2.A0_VAL_SEEDS)
        | set(rl2.A10_EVAL_SEEDS)
        | set(rl2.A0_EVAL_SEEDS)
    )


def _should_keep_frame(in_combat: bool, room: int, step_in_combat: int) -> bool:
    """Keep 100% strategic frames, dense Elite/Boss frames, and strided normal combat frames."""
    if not in_combat:
        return True
    if step_in_combat == 0:
        return True
    if room in (2, 3):  # Elite / Boss
        return (step_in_combat % 3) == 0
    return (step_in_combat % 6) == 0


def _finalize_episode_entries(
    raw_frames: list[tuple[StateOnlyPosition, bool, int, int, int, int]],
    *,
    outcome: str,
    final_act: int,
    ascension: int,
    source_flag: int,
    seed: str,
    combat_exits: dict[int, tuple[bool, float]],
) -> list[tuple[StateOnlyPosition, tuple[float, float, float, float], tuple[float, float, float, float], int, int, int, str]]:
    """Attach exact `[win_run, win_combat, exit_hp_frac, reach_next_act]` targets."""
    if outcome not in NORMAL_OUTCOMES:
        return []
    win_run = 1.0 if outcome == "won" else 0.0
    out = []
    for state, in_combat, room, act, combat_id, _step_c in raw_frames:
        # Did this run clear the current act (Act 0->1, Act 1->2, Act 2->win)?
        reach_next = 1.0 if (win_run > 0.5 or final_act > act) else 0.0
        if in_combat and combat_id in combat_exits:
            c_won, exit_hp = combat_exits[combat_id]
            t_wc = 1.0 if c_won else 0.0
            m_wc = 1.0
            t_hp = float(exit_hp) if c_won else 0.0
            m_hp = 1.0 if c_won else 0.0
        else:
            t_wc, m_wc, t_hp, m_hp = 0.0, 0.0, 0.0, 0.0
        out.append(
            (
                state,
                (win_run, t_wc, t_hp, reach_next),
                (1.0, m_wc, m_hp, 1.0),
                int(ascension),
                int(room),
                int(source_flag),
                seed,
            )
        )
    return out


@torch.inference_mode()
def collect_batch(
    engines,
    seeds: list[str],
    ascension: int,
    policy,
    *,
    device: str,
    rng_seed: int,
) -> tuple[list[dict], list[tuple]]:
    """Run `2 * len(seeds)` self-play games (`1 greedy + 1 dedup focused-fork` per seed)."""
    specs = [(s, False, 0) for s in seeds] + [(s, True, 1) for s in seeds]
    n_total = len(specs)
    runs_out: list[dict | None] = [None] * n_total
    entries_out: list[tuple] = []

    next_idx = 0
    lane_ep: dict[int, int] = {}
    lane_game: dict[int, object] = {}
    lane_frames: dict[int, list] = {}
    lane_in_combat: dict[int, bool] = {}
    lane_combat_id: dict[int, int] = {}
    lane_combat_step: dict[int, int] = {}
    lane_combat_exits: dict[int, dict[int, tuple[bool, float]]] = {}
    lane_gen: dict[int, torch.Generator] = {}
    commands: dict[int, dict] = {}

    def _assign(lane: int) -> None:
        nonlocal next_idx
        if next_idx >= n_total:
            return
        ep_idx = next_idx
        next_idx += 1
        seed, _is_exp, _src = specs[ep_idx]
        lane_ep[lane] = ep_idx
        lane_game[lane] = arch.Game(seed)
        lane_frames[lane] = []
        lane_in_combat[lane] = False
        lane_combat_id[lane] = -1
        lane_combat_step[lane] = 0
        lane_combat_exits[lane] = {}
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(rng_seed) + ep_idx * 1009 + 41)
        lane_gen[lane] = gen
        commands[lane] = col.run_request(seed, ascension)

    for lane in range(min(len(engines.envs), n_total)):
        _assign(lane)

    policy.eval()
    while commands:
        replies = engines.call(commands)
        commands = {}
        live_lanes, live_obs = [], []
        score_lanes, score_obs, score_pos, score_greedy, score_gens = [], [], [], [], []
        chosen_map: dict[int, int] = {}

        for lane, (obs, error) in replies.items():
            ep_idx = lane_ep[lane]
            seed, is_exp, src_flag = specs[ep_idx]
            game = lane_game[lane]
            status, reason = arch.outcome(obs, error, game.decisions, 6000)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)

            if status is not None:
                # Close any active combat on terminal state.
                if lane_in_combat[lane] and lane_combat_id[lane] >= 0:
                    if status == "won":
                        hp_f = max(0.0, min(1.0, float(obs.hp) / max(1.0, float(obs.max_hp)))) if obs is not None else 0.0
                        lane_combat_exits[lane][lane_combat_id[lane]] = (True, hp_f)
                    elif status == "lost":
                        lane_combat_exits[lane][lane_combat_id[lane]] = (False, 0.0)
                ep_rec = dict(arch.episode(game, status, reason), ascension=ascension, source="explore" if is_exp else "greedy")
                runs_out[ep_idx] = ep_rec
                entries_out.extend(
                    _finalize_episode_entries(
                        lane_frames[lane],
                        outcome=status,
                        final_act=int(ep_rec["act"]),
                        ascension=ascension,
                        source_flag=src_flag,
                        seed=seed,
                        combat_exits=lane_combat_exits[lane],
                    )
                )
                if status == "engine_failed":
                    engines.replace(lane)
                del (
                    lane_ep[lane], lane_game[lane], lane_frames[lane],
                    lane_in_combat[lane], lane_combat_id[lane], lane_combat_step[lane],
                    lane_combat_exits[lane], lane_gen[lane],
                )
                _assign(lane)
                continue

            arch.check_visible(obs)
            in_c = bool(obs.in_combat)
            prev_c = lane_in_combat[lane]
            if prev_c and not in_c:
                # Just exited combat alive! Record combat victory + exit HP fraction.
                hp_f = max(0.0, min(1.0, float(obs.hp) / max(1.0, float(obs.max_hp))))
                lane_combat_exits[lane][lane_combat_id[lane]] = (True, hp_f)
                lane_in_combat[lane] = False
            elif (not prev_c) and in_c:
                lane_combat_id[lane] += 1
                lane_combat_step[lane] = 0
                lane_in_combat[lane] = True

            room = int(round(float(obs.tok_feats[0, 14]))) if in_c else 0
            step_c = lane_combat_step[lane]
            if obs.num_actions > 1 and _should_keep_frame(in_c, room, step_c):
                lane_frames[lane].append(
                    (state_only_from_obs(obs), in_c, room, int(obs.act), lane_combat_id[lane], step_c)
                )
            if in_c:
                lane_combat_step[lane] += 1

            live_lanes.append(lane)
            live_obs.append(obs)
            if obs.num_actions == 1:
                chosen_map[lane] = 0
            else:
                score_lanes.append(lane)
                score_obs.append(obs)
                score_pos.append(public_position(obs))
                score_greedy.append(not is_exp)
                score_gens.append(lane_gen[lane])

        if score_pos:
            batch = tuple(t.to(device) for t in collate_public(score_pos))
            logits_cpu = policy(*batch).detach().cpu()
            chosen, _, _ = sample_dedup_focused(
                score_obs,
                logits_cpu,
                is_greedy_list=score_greedy,
                p_max_thresh=EXPLORE_CFG["p_max_thresh"],
                min_group_p=EXPLORE_CFG["min_group_p"],
                top_k=EXPLORE_CFG["top_k"],
                temp=EXPLORE_CFG["temp"],
                gens=score_gens,
            )
            for lane, a in zip(score_lanes, chosen, strict=True):
                chosen_map[lane] = a

        for lane, obs in zip(live_lanes, live_obs, strict=True):
            a = chosen_map[lane]
            if not 0 <= a < obs.num_actions:
                raise ValueError(f"Illegal action {a} / {obs.num_actions}")
            lane_game[lane].decisions += 1
            commands[lane] = dict(op="step", action=a)

    return [r for r in runs_out if r is not None], entries_out


def collect_part(part_name: str, ascension: int, seeds: list[str], opt, args, info, policy):
    root = OUT_ROOT / "smoke" / "corpus" if opt.smoke else CORPUS_ROOT
    part_dir = root / part_name
    plan = dict(
        schema="value-corpus-part-v1",
        teacher_used=False,
        part=part_name,
        ascension=ascension,
        seeds_count=len(seeds),
        first_seed=seeds[0],
        last_seed=seeds[-1],
        policy_sha256=POLICY_SHA,
        policy_arm=POLICY_ARM,
        explore_cfg=EXPLORE_CFG,
        runtime=info,
        driver=file_sha256(Path(__file__)),
        value_core=file_sha256(ROOT / "sts2_rl/value_net.py"),
    )

    with managed_run(part_dir):
        bind_manifest(part_dir, plan)
        summary_path = part_dir / "summary.json"
        if summary_path.exists():
            print(f"[{part_name}] Already complete.", flush=True)
            return

        args.out = part_dir
        hashes = {}
        outcomes = Counter()
        total_states = 0
        room_counts = Counter()
        t0 = monotonic()
        write_progress(part_dir, f"collect-{part_name}", 0, len(seeds))

        with arch.Engines(args, part_name, opt.envs) as engines:
            for j in range(0, len(seeds), BATCH_SEEDS):
                block = seeds[j : j + BATCH_SEEDS]
                spath = part_dir / f"{j:06d}.pt"
                if spath.exists():
                    blob = torch.load(spath, map_location="cpu", weights_only=True)
                    sh = validate_value_shard(blob)
                    runs = blob["runs"]
                else:
                    runs, entries = collect_batch(
                        engines,
                        block,
                        ascension,
                        policy,
                        device="cuda",
                        rng_seed=20270900 + hash(part_name) % 10000 + j,
                    )
                    blob = pack_value_shard(runs, entries)
                    sh = validate_value_shard(blob)
                    save_pt(spath, blob)

                hashes[spath.name] = file_sha256(spath)
                for r in runs:
                    outcomes[f"{r['source']}:{r['outcome']}"] += 1
                total_states += sh.n
                for rm in sh.rooms.tolist():
                    room_counts[int(rm)] += 1
                del blob, sh

                done_seeds = min(len(seeds), j + len(block))
                write_progress(part_dir, f"collect-{part_name}", done_seeds, len(seeds))
                elapsed = monotonic() - t0
                g_w = outcomes["greedy:won"]
                g_t = g_w + outcomes["greedy:lost"]
                e_w = outcomes["explore:won"]
                e_t = e_w + outcomes["explore:lost"]
                print(
                    f"[{part_name}] {done_seeds:4d}/{len(seeds)} seeds | "
                    f"greedy={g_w}/{g_t} ({100*g_w/max(1,g_t):5.1f}%) "
                    f"exp={e_w}/{e_t} ({100*e_w/max(1,e_t):5.1f}%) | "
                    f"states={total_states:7d} | {elapsed/60:4.1f}m",
                    flush=True,
                )

        sm = dict(
            status="complete",
            teacher_used=False,
            part=part_name,
            ascension=ascension,
            seeds_count=len(seeds),
            hashes=hashes,
            outcomes=dict(sorted(outcomes.items())),
            total_states=total_states,
            room_counts=dict(sorted(room_counts.items())),
            elapsed_s=monotonic() - t0,
        )
        write_json(summary_path, sm)
        write_progress(part_dir, "complete", len(seeds), len(seeds), status="complete")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", *PARTS.keys()), default="all")
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    assert_disjoint_seeds(
        all_prior_seeds_before_vmp(),
        A10_TRAIN_SEEDS,
        A10_VALID_SEEDS,
        A0_TRAIN_SEEDS,
        A0_VALID_SEEDS,
        MPC_CALIB_SEEDS,
        MPC_A10_EVAL_SEEDS,
        MPC_A0_EVAL_SEEDS,
    )

    args, info = setup_v115_runtime(
        "cuda",
        envs=opt.envs,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    policy, ck = load_entity_checkpoint(
        POLICY_PATH,
        expected_sha=POLICY_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=POLICY_ARM,
    )
    init_seen = set(ck.get("train_seeds", ())) | set(ck.get("validation_seeds", ()))
    assert_disjoint_seeds(
        init_seen,
        A10_TRAIN_SEEDS,
        A10_VALID_SEEDS,
        A0_TRAIN_SEEDS,
        A0_VALID_SEEDS,
        MPC_CALIB_SEEDS,
        MPC_A10_EVAL_SEEDS,
        MPC_A0_EVAL_SEEDS,
    )
    policy = policy.to("cuda").eval()

    if opt.smoke:
        smoke_parts = [
            ("a10_part0", 10, A10_TRAIN_SEEDS[:16] + A10_VALID_SEEDS[:8]),
            ("a0_part0", 0, A0_TRAIN_SEEDS[:8] + A0_VALID_SEEDS[:4]),
        ]
        for pname, asc, pseeds in smoke_parts:
            collect_part(pname, asc, pseeds, opt, args, info, policy)
    else:
        targets = list(PARTS.items()) if opt.part == "all" else [(opt.part, PARTS[opt.part])]
        for pname, (asc, pseeds) in targets:
            collect_part(pname, asc, pseeds, opt, args, info, policy)


if __name__ == "__main__":
    main()
