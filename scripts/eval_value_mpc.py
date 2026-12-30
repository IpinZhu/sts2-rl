"""Stage 1C: Strictly-NoSL Value-Guided Stochastic MPC calibration & blind paired eval.

Compares frozen `Unified-A0A10-R2-128x4.pt` (`Policy`) against identical policy weights
augmented with strictly-NoSL `PublicValue-128x4.pt` Stochastic MPC (`MPC`):
  - `--mode calib`: 64 calibration A10 seeds (`VMPK`) for clean 4-arm ablation
                    (`ooc_deck`, `ooc_all`, `combat_val`, `unified_fast`, `unified_deep`)
  - `--mode a10`:   512 blind unseen A10 seeds (`VMPE`)
  - `--mode a0`:    512 blind unseen A0 seeds (`VMPC`)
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

from scripts import collect_value_corpus as vcol
from scripts import eval_rq2_search as rq2
from scripts import train_public_value_net as vtrain
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    TOLERANCE,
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
from sts2_rl.value_mpc import (
    ALL_OOC_KINDS,
    DECK_OOC_KINDS,
    NOSHOP_OOC_KINDS,
    ValueMpcConfig,
    play_games_with_value_mpc,
)
from sts2_rl.value_net import load_value_checkpoint


PRESETS: dict[str, ValueMpcConfig] = {
    "ooc_deck": ValueMpcConfig(
        ooc_enabled=True,
        ooc_kinds=DECK_OOC_KINDS,
        ooc_min_gain=0.020,
        combat_enabled=False,
    ),
    "ooc_all": ValueMpcConfig(
        ooc_enabled=True,
        ooc_kinds=ALL_OOC_KINDS,
        ooc_min_gain=0.020,
        combat_enabled=False,
    ),
    "ooc_noshop": ValueMpcConfig(
        ooc_enabled=True,
        ooc_kinds=NOSHOP_OOC_KINDS,
        ooc_min_gain=0.030,
        ooc_z_gate=1.35,
        combat_enabled=False,
    ),
    "ooc_act23": ValueMpcConfig(
        ooc_enabled=True,
        ooc_acts=(2, 3),
        ooc_kinds=NOSHOP_OOC_KINDS,
        ooc_min_gain=0.030,
        ooc_z_gate=1.35,
        combat_enabled=False,
    ),
    "act3_boss_val": ValueMpcConfig(
        ooc_enabled=False,
        combat_enabled=True,
        combat_rooms=("boss",),
        combat_acts=(3,),
        combat_max_prob=0.85,
        combat_max_gap=0.18,
        combat_worlds=8,
        combat_scout_worlds=2,
        combat_max_rollout_steps=80,
        combat_horizon_wc_weight=0.25,
        combat_min_gain=0.045,
        combat_z_gate=1.35,
        combat_rescue_min_gain=0.045,
        combat_strong_gain=0.12,
    ),
    "ooc_plus_act3boss": ValueMpcConfig(
        ooc_enabled=True,
        ooc_acts=(2, 3),
        ooc_kinds=NOSHOP_OOC_KINDS,
        ooc_min_gain=0.030,
        ooc_z_gate=1.35,
        combat_enabled=True,
        combat_rooms=("boss",),
        combat_acts=(3,),
        combat_max_prob=0.85,
        combat_max_gap=0.18,
        combat_worlds=8,
        combat_scout_worlds=2,
        combat_max_rollout_steps=80,
        combat_horizon_wc_weight=0.25,
        combat_min_gain=0.045,
        combat_z_gate=1.35,
        combat_rescue_min_gain=0.045,
        combat_strong_gain=0.12,
    ),
    "combat_val": ValueMpcConfig(
        ooc_enabled=False,
        combat_enabled=True,
        combat_worlds=6,
        combat_scout_worlds=2,
        combat_max_rollout_steps=40,
        combat_min_gain=0.025,
    ),
    "unified_fast": ValueMpcConfig(
        ooc_enabled=True,
        ooc_kinds=DECK_OOC_KINDS,
        ooc_min_gain=0.020,
        combat_enabled=True,
        combat_worlds=6,
        combat_scout_worlds=2,
        combat_max_rollout_steps=40,
        combat_min_gain=0.025,
    ),
    "unified_deep": ValueMpcConfig(
        ooc_enabled=True,
        ooc_kinds=ALL_OOC_KINDS,
        ooc_min_gain=0.020,
        combat_enabled=True,
        combat_worlds=8,
        combat_scout_worlds=2,
        combat_max_rollout_steps=60,
        combat_min_gain=0.022,
    ),
}


def pair_batch(batch: dict, seeds: list[str]) -> list[dict]:
    for arm in ("Policy", "MPC"):
        if [g["run"]["seed"] for g in batch[arm]] != seeds:
            raise ValueError(f"Seed order mismatch in {arm}")
    rows = []
    for i, seed in enumerate(seeds):
        gp = batch["Policy"][i]
        gm = batch["MPC"][i]
        rp, rm = gp["run"], gm["run"]
        tel = gm["telemetry"]
        rows.append(
            dict(
                seed=seed,
                valid=rp["outcome"] in NORMAL_OUTCOMES and rm["outcome"] in NORMAL_OUTCOMES,
                Policy=rp["outcome"],
                Policy_reason=rp["reason"] or "",
                Policy_act=int(rp["act"]) + 1,
                Policy_floor=int(rp["floor"]),
                Policy_steps=int(rp["decisions"]),
                Policy_room=int(gp["last_room"]),
                Policy_final=bool(gp["boss_entries"][2]),
                MPC=rm["outcome"],
                MPC_reason=rm["reason"] or "",
                MPC_act=int(rm["act"]) + 1,
                MPC_floor=int(rm["floor"]),
                MPC_steps=int(rm["decisions"]),
                MPC_room=int(gm["last_room"]),
                MPC_final=bool(gm["boss_entries"][2]),
                ooc_searches=int(tel["ooc_searches"]),
                ooc_overrides=int(tel["ooc_overrides"]),
                ooc_rollouts=int(tel["ooc_rollouts"]),
                ooc_ms=float(tel["ooc_ms"]),
                combat_searches=int(tel["combat_searches"]),
                combat_escalations=int(tel["combat_escalations"]),
                combat_overrides=int(tel["combat_overrides"]),
                combat_rollouts=int(tel["combat_rollouts"]),
                combat_steps=int(tel["combat_steps"]),
                combat_ms=float(tel["combat_ms"]),
                overrides_by_kind=dict(tel.get("overrides_by_kind", {})),
            )
        )
    return rows


def summarize_mpc(rows: list[dict], wall_policy_s: float, wall_mpc_s: float) -> dict:
    valid = [r for r in rows if r["valid"]]
    n = len(valid)
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}

    def _deaths(arm: str) -> dict:
        c = Counter()
        for r in valid:
            if r[arm] == "lost":
                c[f"act{r[arm + '_act']}_{room_names.get(r[arm + '_room'], 'other')}"] += 1
        return dict(sorted(c.items()))

    ovr_by_kind = Counter()
    for r in valid:
        ovr_by_kind.update(r.get("overrides_by_kind", {}))

    half = len(rows) // 2
    return dict(
        full=paired_win_summary(rows, "Policy", "MPC"),
        act2=paired_effect([int(r["MPC_act"] >= 2) - int(r["Policy_act"] >= 2) for r in valid], len(rows)),
        act3=paired_effect([int(r["MPC_act"] >= 3) - int(r["Policy_act"] >= 3) for r in valid], len(rows)),
        final_reached=dict(
            Policy=sum(r["Policy_final"] for r in valid),
            MPC=sum(r["MPC_final"] for r in valid),
        ),
        outcomes=dict(
            Policy=dict(Counter(r["Policy"] for r in rows)),
            MPC=dict(Counter(r["MPC"] for r in rows)),
        ),
        deaths=dict(Policy=_deaths("Policy"), MPC=_deaths("MPC")),
        cost=dict(
            mean_ooc_searches=sum(r["ooc_searches"] for r in valid) / max(1, n),
            mean_ooc_overrides=sum(r["ooc_overrides"] for r in valid) / max(1, n),
            mean_combat_searches=sum(r["combat_searches"] for r in valid) / max(1, n),
            mean_combat_escalations=sum(r["combat_escalations"] for r in valid) / max(1, n),
            mean_combat_overrides=sum(r["combat_overrides"] for r in valid) / max(1, n),
            mean_combat_steps=sum(r["combat_steps"] for r in valid) / max(1, n),
            overrides_by_kind=dict(sorted(ovr_by_kind.items())),
            wall_policy_s=wall_policy_s,
            wall_mpc_s=wall_mpc_s,
            wall_overhead_ratio=wall_mpc_s / max(wall_policy_s, 1e-6),
        ),
        halves=[
            paired_win_summary(rows[:half], "Policy", "MPC"),
            paired_win_summary(rows[half:], "Policy", "MPC"),
        ] if half > 0 else [],
        excluded=[r for r in rows if not r["valid"]],
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [k for k in rows[0].keys() if k != "overrides_by_kind"] if rows else ["seed"]
    def _dump(tmp: Path):
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in fields})
    atomic_write_bytes(path, _dump)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calib", "a10", "a0"), default="calib")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="unified_fast")
    parser.add_argument("--value-model", type=Path, default=vtrain.MODEL_PATH)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    _args, info = setup_v115_runtime("cuda", envs=opt.width, require_exact_engine_sha=not opt.allow_rebuilt_engine)
    policy, pol_ck = load_entity_checkpoint(
        vcol.POLICY_PATH,
        expected_sha=vcol.POLICY_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=vcol.POLICY_ARM,
    )
    vnet, val_ck = load_value_checkpoint(opt.value_model, vocab_sha=info["vocab_sha256"])
    val_sha = file_sha256(opt.value_model)
    policy = policy.to("cuda").eval()
    vnet = vnet.to("cuda").eval()

    if opt.mode == "calib":
        ascension, seeds, prefix, block_sz = 10, vcol.MPC_CALIB_SEEDS, "VMPK", 32
    elif opt.mode == "a10":
        ascension, seeds, prefix, block_sz = 10, vcol.MPC_A10_EVAL_SEEDS, "VMPE", 64
    else:
        ascension, seeds, prefix, block_sz = 0, vcol.MPC_A0_EVAL_SEEDS, "VMPC", 64
    if opt.count is not None:
        seeds = seeds[: int(opt.count)]

    seen = (
        vcol.all_prior_seeds_before_vmp()
        | set(vcol.A10_TRAIN_SEEDS)
        | set(vcol.A10_VALID_SEEDS)
        | set(vcol.A0_TRAIN_SEEDS)
        | set(vcol.A0_VALID_SEEDS)
        | set(val_ck.get("train_seeds", ()))
        | set(val_ck.get("validation_seeds", ()))
    )
    assert_disjoint_seeds(seen, seeds)

    mpc_cfg = PRESETS[opt.preset]
    pol_cfg = ValueMpcConfig(ooc_enabled=False, combat_enabled=False)
    out_dir = vcol.OUT_ROOT / f"mpc-{opt.mode}-{opt.preset}"
    plan = dict(
        schema="value-mpc-eval-v1",
        teacher_used=False,
        mode=opt.mode,
        ascension=ascension,
        preset=opt.preset,
        mpc_cfg=asdict(mpc_cfg),
        runtime=info,
        policy_sha256=vcol.POLICY_SHA,
        value_model_sha256=val_sha,
        tolerance=TOLERANCE,
        width=opt.width,
        block_size=block_sz,
        prefix=prefix,
        count=len(seeds),
        driver=file_sha256(Path(__file__)),
        mpc_code=file_sha256(ROOT / "sts2_rl/value_mpc.py"),
        value_code=file_sha256(ROOT / "sts2_rl/value_net.py"),
    )

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        hashes = {}
        rows = []
        wall_pol, wall_mpc = 0.0, 0.0
        write_progress(out_dir, f"mpc-{opt.mode}", 0, len(seeds))

        with SearchEnginePool(opt.width) as pool:
            for j in range(0, len(seeds), block_sz):
                block = seeds[j : j + block_sz]
                bpath = out_dir / f"{j:06d}.json"
                if bpath.exists():
                    batch = read_json(bpath)
                else:
                    t0 = time.monotonic()
                    pol_res = play_games_with_value_mpc(pool, block, policy, None, ascension=ascension, cfg=pol_cfg)
                    tp = time.monotonic() - t0
                    t1 = time.monotonic()
                    mpc_res = play_games_with_value_mpc(
                        pool, block, policy, vnet, ascension=ascension, cfg=mpc_cfg,
                        heartbeat_s=60.0, heartbeat_tag=f"{opt.mode}-{opt.preset}:{j:03d}",
                    )
                    tm = time.monotonic() - t1
                    batch = dict(Policy=pol_res, MPC=mpc_res, wall_policy_s=tp, wall_mpc_s=tm)
                    pair_batch(batch, block)
                    write_json(bpath, batch)
                wall_pol += float(batch["wall_policy_s"])
                wall_mpc += float(batch["wall_mpc_s"])
                rows.extend(pair_batch(batch, block))
                hashes[bpath.name] = file_sha256(bpath)
                write_progress(out_dir, f"mpc-{opt.mode}", len(rows), len(seeds))
                sm = summarize_mpc(rows, wall_pol, wall_mpc)
                f = sm["full"]
                c = sm["cost"]
                print(
                    f"[mpc {opt.mode} {opt.preset}] {len(rows):3d}/{len(seeds)} "
                    f"Pol={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
                    f"MPC={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) "
                    f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, +{f['gained']}/-{f['lost']}) "
                    f"oocOvr={c['mean_ooc_overrides']:.2f} cmbOvr={c['mean_combat_overrides']:.2f} ovh={c['wall_overhead_ratio']:.1f}x",
                    flush=True,
                )

        csv_path = out_dir / "pairs.csv"
        write_csv(csv_path, rows)
        summary = dict(
            status="complete",
            teacher_used=False,
            plan=plan,
            hashes=hashes,
            pairs_sha256=file_sha256(csv_path),
            **summarize_mpc(rows, wall_pol, wall_mpc),
        )
        write_json(out_dir / "summary.json", summary)
        write_progress(out_dir, "complete", len(seeds), len(seeds), status="complete")
        f = summary["full"]
        print(
            f"[FINAL {opt.mode} {opt.preset}] Pol={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
            f"MPC={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) | "
            f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, CI95=[{f['ci95_pp'][0]:+.2f}, {f['ci95_pp'][1]:+.2f}], "
            f"p={f['exact_p_two_sided']:.5g}, bounds={f['net_bounds']}) ovh={summary['cost']['wall_overhead_ratio']:.1f}x "
            f"ovrByKind={summary['cost']['overrides_by_kind']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
