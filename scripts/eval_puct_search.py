"""RQ2 Stage 2: Strictly-NoSL Multi-Step PIMC-PUCT calibration & blind paired evaluation.

Compares frozen `Unified-A0A10-R2-128x4.pt` (`Policy`) against identical policy weights
augmented with Multi-Step PIMC-PUCT (`PUCT`, leaf-scored by teacher-free strictly-NoSL
`PublicValue-128x4.pt`):
  - `--mode calib`: 64 unseen calibration A10 seeds (`LPPK`) for multi-preset ablation
                    (caches the shared `Policy` baseline cleanly across presets).
  - `--mode a10`:   512 unseen blind A10 seeds (`LPPE`) + reverse-order repeat audit.
  - `--mode a0`:    512 unseen blind A0 seeds (`LPPC`) + reverse-order repeat audit.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import asdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import collect_a10_migration_corpus as mig
from scripts import collect_value_corpus as vcol
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
    V115_VOCAB_SHA,
    assert_disjoint_seeds,
    atomic_write_bytes,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    paired_effect,
    paired_win_summary,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from sts2_rl.puct_search import PuctConfig, play_games_with_puct
from sts2_rl.value_net import load_value_checkpoint


R2_MODEL_PATH = RUNS / "local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
R2_MODEL_SHA = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"
VALUE_MODEL_PATH = RUNS / "local-value-mpc-v1/training-v2/PublicValue-128x4.pt"
VALUE_MODEL_SHA = "bf36b1954c88a2dc8aa63e175c55a156a17839d4e529c7604b635cb62db63899"
DEFAULT_OUT_ROOT = RUNS / "local-puct-rq2-v1"

PRESETS: dict[str, PuctConfig] = {
    "boss3_pure": PuctConfig(
        rooms=("boss",),
        acts=(3,),
        max_prob_threshold=0.90,
        max_prob_gap=0.35,
        value_risk_gate=False,
        worlds=4,
        sims_per_world=32,
        max_depth=10,
        c_puct=1.25,
        fpu_reduction=0.08,
        max_blend=0.35,
        comb_blend=0.35,
        leaf_rollout_steps=0,
        min_gain=0.025,
        z_gate=1.25,
        strong_gain=0.075,
    ),
    "boss3_turn": PuctConfig(
        rooms=("boss",),
        acts=(3,),
        max_prob_threshold=0.90,
        max_prob_gap=0.35,
        value_risk_gate=False,
        worlds=4,
        sims_per_world=20,
        max_depth=8,
        c_puct=1.25,
        fpu_reduction=0.08,
        max_blend=0.35,
        comb_blend=0.35,
        leaf_rollout_steps=16,
        rollout_stop_next_turn=True,
        rollout_extra_turns=1,
        min_gain=0.025,
        z_gate=1.25,
        strong_gain=0.075,
    ),
    "boss3_deep": PuctConfig(
        rooms=("boss",),
        acts=(3,),
        max_prob_threshold=0.92,
        max_prob_gap=0.40,
        value_risk_gate=False,
        worlds=6,
        sims_per_world=28,
        max_depth=10,
        c_puct=1.25,
        fpu_reduction=0.08,
        max_blend=0.35,
        comb_blend=0.35,
        leaf_rollout_steps=16,
        rollout_stop_next_turn=True,
        rollout_extra_turns=1,
        min_gain=0.022,
        z_gate=1.20,
        strong_gain=0.070,
    ),
    "all_eb_pure": PuctConfig(
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.88,
        max_prob_gap=0.30,
        value_risk_gate=True,
        risk_safe_comb_prob=0.985,
        risk_safe_exit_hp=0.75,
        worlds=4,
        sims_per_world=24,
        max_depth=8,
        c_puct=1.25,
        fpu_reduction=0.08,
        max_blend=0.35,
        comb_blend=0.35,
        leaf_rollout_steps=0,
        min_gain=0.025,
        z_gate=1.25,
        strong_gain=0.075,
    ),
    "all_eb_turn": PuctConfig(
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.88,
        max_prob_gap=0.28,
        value_risk_gate=True,
        risk_safe_comb_prob=0.985,
        risk_safe_exit_hp=0.75,
        worlds=4,
        sims_per_world=18,
        max_depth=8,
        c_puct=1.25,
        fpu_reduction=0.08,
        max_blend=0.35,
        comb_blend=0.35,
        leaf_rollout_steps=16,
        rollout_stop_next_turn=True,
        rollout_extra_turns=1,
        min_gain=0.025,
        z_gate=1.25,
        strong_gain=0.075,
    ),
}


def make_seeds(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i:06X}" for i in range(count)]


def pair_batch(policy_runs: list[dict], puct_runs: list[dict], seeds: list[str]) -> list[dict]:
    if [g["run"]["seed"] for g in policy_runs] != seeds or [g["run"]["seed"] for g in puct_runs] != seeds:
        raise ValueError("Seed order mismatch between Policy and PUCT batches")
    rows = []
    for gp, gm in zip(policy_runs, puct_runs, strict=True):
        rp, rm = gp["run"], gm["run"]
        tel = gm["telemetry"]
        rows.append(
            dict(
                seed=rp["seed"],
                valid=rp["outcome"] in NORMAL_OUTCOMES and rm["outcome"] in NORMAL_OUTCOMES,
                Policy=rp["outcome"],
                Policy_reason=rp["reason"] or "",
                Policy_act=int(rp["act"]) + 1,
                Policy_floor=int(rp["floor"]),
                Policy_steps=int(rp["decisions"]),
                Policy_room=int(gp["last_room"]),
                Policy_final=bool(gp["boss_entries"][2]),
                PUCT=rm["outcome"],
                PUCT_reason=rm["reason"] or "",
                PUCT_act=int(rm["act"]) + 1,
                PUCT_floor=int(rm["floor"]),
                PUCT_steps=int(rm["decisions"]),
                PUCT_room=int(gm["last_room"]),
                PUCT_final=bool(gm["boss_entries"][2]),
                searches=int(tel["searches"]),
                risk_skipped=int(tel["risk_skipped"]),
                overrides=int(tel["overrides"]),
                worlds_run=int(tel["worlds_run"]),
                tree_sims=int(tel["tree_sims"]),
                tree_expands=int(tel["tree_expands"]),
                max_depth_seen=int(tel["max_depth_seen"]),
                rollout_steps=int(tel["rollout_steps"]),
                search_ms=float(tel["search_ms"]),
                overrides_by_room=dict(tel.get("overrides_by_room", {})),
            )
        )
    return rows


def summarize_puct(rows: list[dict], wall_policy_s: float, wall_puct_s: float) -> dict:
    valid = [r for r in rows if r["valid"]]
    n = len(valid)
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}

    def _deaths(arm: str) -> dict:
        c = Counter()
        for r in valid:
            if r[arm] == "lost":
                c[f"act{r[arm + '_act']}_{room_names.get(r[arm + '_room'], 'other')}"] += 1
        return dict(sorted(c.items()))

    ovr_by_room = Counter()
    for r in valid:
        ovr_by_room.update(r.get("overrides_by_room", {}))

    p_final_n = sum(r["Policy_final"] for r in valid)
    p_final_w = sum(1 for r in valid if r["Policy_final"] and r["Policy"] == "won")
    m_final_n = sum(r["PUCT_final"] for r in valid)
    m_final_w = sum(1 for r in valid if r["PUCT_final"] and r["PUCT"] == "won")

    half = len(rows) // 2
    return dict(
        full=paired_win_summary(rows, "Policy", "PUCT"),
        act2=paired_effect([int(r["PUCT_act"] >= 2) - int(r["Policy_act"] >= 2) for r in valid], len(rows)),
        act3=paired_effect([int(r["PUCT_act"] >= 3) - int(r["Policy_act"] >= 3) for r in valid], len(rows)),
        final_boss=dict(
            Policy_reached=p_final_n,
            Policy_won=p_final_w,
            Policy_rate_pp=(100.0 * p_final_w / p_final_n) if p_final_n else 0.0,
            PUCT_reached=m_final_n,
            PUCT_won=m_final_w,
            PUCT_rate_pp=(100.0 * m_final_w / m_final_n) if m_final_n else 0.0,
        ),
        outcomes=dict(
            Policy=dict(Counter(r["Policy"] for r in rows)),
            PUCT=dict(Counter(r["PUCT"] for r in rows)),
        ),
        deaths=dict(Policy=_deaths("Policy"), PUCT=_deaths("PUCT")),
        cost=dict(
            mean_searches=sum(r["searches"] for r in valid) / max(1, n),
            mean_risk_skipped=sum(r["risk_skipped"] for r in valid) / max(1, n),
            mean_overrides=sum(r["overrides"] for r in valid) / max(1, n),
            mean_tree_sims=sum(r["tree_sims"] for r in valid) / max(1, n),
            mean_tree_expands=sum(r["tree_expands"] for r in valid) / max(1, n),
            max_depth_seen=max((r["max_depth_seen"] for r in valid), default=0),
            mean_rollout_steps=sum(r["rollout_steps"] for r in valid) / max(1, n),
            mean_search_ms=sum(r["search_ms"] for r in valid) / max(1, n),
            overrides_by_room=dict(sorted(ovr_by_room.items())),
            wall_policy_s=round(wall_policy_s, 2),
            wall_puct_s=round(wall_puct_s, 2),
            wall_overhead_ratio=round(wall_puct_s / max(wall_policy_s, 1e-6), 2),
        ),
        halves=[
            paired_win_summary(rows[:half], "Policy", "PUCT"),
            paired_win_summary(rows[half:], "Policy", "PUCT"),
        ] if half > 0 else [],
        excluded=[r for r in rows if not r["valid"]],
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [k for k in rows[0].keys() if k != "overrides_by_room"] if rows else ["seed"]

    def _dump(tmp: Path):
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in fields})

    atomic_write_bytes(path, _dump)


def parse_args():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("calib", "a10", "a0"), required=True)
    p.add_argument("--preset", choices=tuple(PRESETS.keys()), required=True)
    p.add_argument("--policy", type=Path, default=R2_MODEL_PATH)
    p.add_argument("--value", type=Path, default=VALUE_MODEL_PATH)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--seeds", type=int, default=0, help="0 uses mode default (calib=64, a10/a0=512)")
    p.add_argument("--repeat", type=int, default=0, help="Reverse-order repeat seeds (0 uses calib=0, blind=64)")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--heartbeat-s", type=float, default=60.0)
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    cfg = PRESETS[cli.preset]
    n_seeds = cli.seeds if cli.seeds > 0 else (64 if cli.mode == "calib" else 512)
    n_repeat = cli.repeat if cli.repeat > 0 else (0 if cli.mode == "calib" else 64)
    asc = 0 if cli.mode == "a0" else 10
    prefix = {"calib": "LPPK", "a10": "LPPE", "a0": "LPPC"}[cli.mode]
    seeds = make_seeds(prefix, n_seeds)

    # Strictly disjoint against ALL historical v0.115.0 (incl. RQ2), R2, and Value-MPC seeds.
    assert_disjoint_seeds(
        mig.all_prior_v115_seeds(),
        r2_col.A10_TRAIN_SEEDS,
        r2_col.A10_VALID_SEEDS,
        r2_col.A10_EVAL_SEEDS,
        r2_col.A0_EVAL_SEEDS,
        vcol.A10_TRAIN_SEEDS,
        vcol.A10_VALID_SEEDS,
        vcol.A0_TRAIN_SEEDS,
        vcol.A0_VALID_SEEDS,
        vcol.MPC_CALIB_SEEDS,
        vcol.MPC_A10_EVAL_SEEDS,
        vcol.MPC_A0_EVAL_SEEDS,
        make_seeds("LPPK", 64),
        make_seeds("LPPE", 512),
        make_seeds("LPPC", 512),
    )

    _, rt_info = setup_v115_runtime(
        cli.device, envs=cli.envs, require_exact_engine_sha=not cli.allow_rebuilt_engine
    )
    pol_exp = R2_MODEL_SHA if cli.policy.resolve() == R2_MODEL_PATH.resolve() else None
    val_exp = VALUE_MODEL_SHA if cli.value.resolve() == VALUE_MODEL_PATH.resolve() else None
    policy, pol_ck = load_entity_checkpoint(cli.policy, expected_sha=pol_exp, vocab_sha=V115_VOCAB_SHA)
    vnet, val_ck = load_value_checkpoint(cli.value, expected_sha=val_exp, vocab_sha=V115_VOCAB_SHA)
    policy = policy.to(cli.device).eval()
    vnet = vnet.to(cli.device).eval()

    out_dir = cli.out_root / f"puct-{cli.mode}-{cli.preset}"
    policy_cache = cli.out_root / f"cache-policy-{cli.mode}-{n_seeds}.json"
    plan = dict(
        schema="puct-rq2-eval-v1",
        mode=cli.mode,
        preset=cli.preset,
        ascension=asc,
        game=rt_info["game"],
        vocab_sha256=rt_info["vocab_sha256"],
        engine_sha256=rt_info["engine_sha256"],
        policy=dict(path=str(cli.policy), sha256=file_sha256(cli.policy), arm=pol_ck.get("arm")),
        value=dict(path=str(cli.value), sha256=file_sha256(cli.value)),
        seeds=n_seeds,
        seed_first=seeds[0],
        seed_last=seeds[-1],
        repeat=n_repeat,
        cfg=asdict(cfg),
    )

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        if (out_dir / "summary.json").exists():
            s = read_json(out_dir / "summary.json")
            f = s["full"]
            print(
                f"[SKIP {cli.mode}/{cli.preset}] Policy={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
                f"PUCT={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) net={f['net']:+d} ({f['delta_pp']:+.2f} pp)",
                flush=True,
            )
            return

        total_steps = 2 * n_seeds + n_repeat
        with SearchEnginePool(cli.envs) as pool:
            # 1. Policy baseline (reused across calibration presets on identical seeds & policy SHA).
            cached = None
            if cli.mode == "calib" and policy_cache.exists():
                raw_c = read_json(policy_cache)
                if (
                    raw_c.get("policy_sha256") == plan["policy"]["sha256"]
                    and raw_c.get("seeds") == seeds
                    and raw_c.get("ascension") == asc
                ):
                    cached = raw_c
            if cached is not None:
                policy_runs = cached["runs"]
                wall_policy_s = float(cached["wall_s"])
                print(
                    f"[{cli.mode}/{cli.preset}] Reused cached Policy baseline ({len(policy_runs)} seeds, {wall_policy_s:.1f}s)",
                    flush=True,
                )
            else:
                write_progress(out_dir, "policy", 0, total_steps, "running")
                t0 = time.perf_counter()
                policy_runs = play_games_with_puct(
                    pool,
                    seeds,
                    policy,
                    None,
                    ascension=asc,
                    cfg=PuctConfig(enabled=False),
                    heartbeat_s=cli.heartbeat_s,
                    heartbeat_tag=f"{cli.mode}-Policy",
                )
                wall_policy_s = time.perf_counter() - t0
                if cli.mode == "calib":
                    write_json(
                        policy_cache,
                        dict(
                            policy_sha256=plan["policy"]["sha256"],
                            ascension=asc,
                            seeds=seeds,
                            wall_s=round(wall_policy_s, 2),
                            runs=policy_runs,
                        ),
                    )

            # 2. Same frozen policy weights + Multi-Step PIMC-PUCT!
            write_progress(out_dir, "puct", n_seeds, total_steps, "running")
            t1 = time.perf_counter()
            puct_runs = play_games_with_puct(
                pool,
                seeds,
                policy,
                vnet,
                ascension=asc,
                cfg=cfg,
                heartbeat_s=cli.heartbeat_s,
                heartbeat_tag=f"{cli.mode}-{cli.preset}",
            )
            wall_puct_s = time.perf_counter() - t1

            # 3. Optional reverse-order exact reproducibility audit.
            repeat_matches = 0
            if n_repeat > 0:
                write_progress(out_dir, "repeat", 2 * n_seeds, total_steps, "running")
                rep_seeds = list(reversed(seeds[:n_repeat]))
                rep_runs = play_games_with_puct(
                    pool,
                    rep_seeds,
                    policy,
                    vnet,
                    ascension=asc,
                    cfg=cfg,
                    heartbeat_s=cli.heartbeat_s,
                    heartbeat_tag=f"{cli.mode}-{cli.preset}-rep",
                )
                rep_by = {r["run"]["seed"]: r for r in rep_runs}
                for orig in puct_runs[:n_repeat]:
                    rr = rep_by[orig["run"]["seed"]]
                    if (
                        rr["run"] == orig["run"]
                        and rr["tape"] == orig["tape"]
                        and rr["telemetry"]["overrides"] == orig["telemetry"]["overrides"]
                    ):
                        repeat_matches += 1

        rows = pair_batch(policy_runs, puct_runs, seeds)
        summary = summarize_puct(rows, wall_policy_s, wall_puct_s)
        summary["mode"] = cli.mode
        summary["preset"] = cli.preset
        summary["ascension"] = asc
        summary["policy_sha256"] = plan["policy"]["sha256"]
        summary["value_sha256"] = plan["value"]["sha256"]
        summary["reverse_repeat_matches"] = repeat_matches
        summary["reverse_repeat_total"] = n_repeat

        write_csv(out_dir / "paired.csv", rows)
        write_json(out_dir / "summary.json", summary)
        write_progress(out_dir, "complete", total_steps, total_steps, "complete")

        f = summary["full"]
        fb = summary["final_boss"]
        c = summary["cost"]
        rep_txt = f" | repeat={repeat_matches}/{n_repeat}" if n_repeat > 0 else ""
        print(
            f"[RESULT {cli.mode.upper()} {cli.preset}] "
            f"Policy={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%, Boss3={fb['Policy_rate_pp']:.2f}%) -> "
            f"PUCT={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%, Boss3={fb['PUCT_rate_pp']:.2f}%) | "
            f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, +{f['gained']}/-{f['lost']}, p={f['exact_p_two_sided']:.3e}) | "
            f"srch={c['mean_searches']:.1f}/g ovr={c['mean_overrides']:.2f}/g maxD={c['max_depth_seen']} "
            f"wall={c['wall_puct_s']:.1f}s ({c['wall_overhead_ratio']:.1f}x){rep_txt}",
            flush=True,
        )


if __name__ == "__main__":
    main()
