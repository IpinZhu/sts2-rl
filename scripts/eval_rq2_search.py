"""RQ2 paired evaluation: frozen Unified-128x4 vs identical weights + bounded NoSL combat search.

Supports:
  - `--mode bench`: 64-seed A10 calibration & latency/budget scaling check (`LZRK000000`..`LZRK00003F`)
  - `--mode a10`:   512-seed paired A10 pilot (`LZR1000000`..`LZR10001FF`)
  - `--mode a0`:    512-seed paired A0 pilot (`LZR0000000`..`LZR0001FF`)
Reports paired whole-game win rate, stage progression, death breakdown, trigger rate,
override rate, rollouts per run, rollout steps per run, and wall-clock latency overhead.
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

from scripts import collect_unified_whole_game as whole
from scripts import confirm_unified_student as confirm
from scripts import eval_a10_probe as a10_probe
from scripts import eval_capacity_ablation as ablation
from scripts import train_unified_student as training
from sts2_rl.combat_search import SearchConfig, SearchEnginePool, play_games_with_search
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
    TOLERANCE,
    assert_disjoint_seeds,
    atomic_write_bytes,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    load_entity_checkpoint,
    managed_run,
    paired_effect,
    paired_win_summary,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)


OUT_ROOT = RUNS / "local-rq2-search-v1"
WIDTH = 32
BLOCK_SIZE = 64

BENCH_SEEDS = [f"LZRK{i:06X}" for i in range(64)]
A10_SEEDS = [f"LZR1{i:06X}" for i in range(512)]
A0_SEEDS = [f"LZR0{i:06X}" for i in range(512)]

PRESETS = {
    "scout_fast": SearchConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.85,
        max_prob_gap=0.18,
        top_k=3,
        min_cand_prob=0.14,
        worlds=6,
        scout_worlds=2,
        scout_hp_loss_frac=0.22,
        scout_exit_hp_frac=0.35,
        scout_final_low_hp=15,
        scout_on_potion_use=True,
        max_rollout_steps=120,
        min_gain=0.08,
        z_gate=1.50,
        rescue_min_gain=0.12,
        rescue_z_gate=1.15,
        strong_gain=0.30,
    ),
    "scout": SearchConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.85,
        max_prob_gap=0.25,
        top_k=3,
        min_cand_prob=0.10,
        worlds=8,
        scout_worlds=2,
        scout_hp_loss_frac=0.20,
        scout_exit_hp_frac=0.45,
        scout_final_low_hp=18,
        scout_on_potion_use=True,
        max_rollout_steps=120,
        min_gain=0.08,
        z_gate=1.50,
        rescue_min_gain=0.12,
        rescue_z_gate=1.15,
        strong_gain=0.30,
    ),
    "scout_boss_wide": SearchConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.92,
        max_prob_gap=0.50,
        top_k=3,
        min_cand_prob=0.08,
        worlds=8,
        scout_worlds=2,
        scout_hp_loss_frac=0.20,
        scout_exit_hp_frac=0.45,
        scout_final_low_hp=18,
        scout_on_potion_use=True,
        max_rollout_steps=120,
        min_gain=0.08,
        z_gate=1.50,
        rescue_min_gain=0.12,
        rescue_z_gate=1.15,
        strong_gain=0.30,
    ),
    "fast": SearchConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.80,
        max_prob_gap=0.10,
        top_k=3,
        min_cand_prob=0.15,
        worlds=4,
        scout_worlds=0,
        max_rollout_steps=24,
        min_gain=0.03,
        z_gate=0.75,
        strong_gain=0.25,
    ),
}


def check_all_disjoint(uni_ck: dict) -> None:
    assert_disjoint_seeds(
        set(uni_ck["train_seeds"]),
        set(uni_ck["validation_seeds"]),
        whole.PILOT_SEEDS,
        whole.CONFIRM_SEEDS,
        whole.STALL_SEEDS,
        a10_probe.SEEDS,
        ablation.SEEDS,
        BENCH_SEEDS,
        A10_SEEDS,
        A0_SEEDS,
    )
    assert_disjoint_seeds(historical_seed_set(), BENCH_SEEDS, A10_SEEDS, A0_SEEDS)


def pair_batch(batch: dict, seeds: list[str]) -> list[dict]:
    if [g["run"]["seed"] for g in batch["Policy"]] != seeds or [g["run"]["seed"] for g in batch["Search"]] != seeds:
        raise ValueError("Seed mismatch in RQ2 batch")
    rows = []
    for a, b, seed in zip(batch["Policy"], batch["Search"], seeds, strict=True):
        valid = a["run"]["outcome"] in NORMAL_OUTCOMES and b["run"]["outcome"] in NORMAL_OUTCOMES
        row = dict(seed=seed, valid=valid)
        for arm, g in (("Policy", a), ("Search", b)):
            r = g["run"]
            row[arm] = r["outcome"]
            row[arm + "_reason"] = r["reason"] or ""
            row[arm + "_act"] = int(r["act"]) + 1
            row[arm + "_floor"] = int(r["floor"])
            row[arm + "_steps"] = int(r["decisions"])
            row[arm + "_room"] = int(g["last_room"])
            row[arm + "_final"] = bool(g["boss_entries"][2])
        s_tel = b["search"]
        row["eligible_combat"] = int(s_tel["eligible_combat_decisions"])
        row["searches"] = int(s_tel["searches"])
        row["escalations"] = int(s_tel.get("escalations", s_tel["searches"]))
        row["overrides"] = int(s_tel["overrides"])
        row["rollouts"] = int(s_tel["rollouts"])
        row["rollout_steps"] = int(s_tel["rollout_steps"])
        row["search_ms"] = float(s_tel["search_ms"])
        rows.append(row)
    return rows


def summarize_rq2(rows: list[dict], *, wall_policy_s: float = 0.0, wall_search_s: float = 0.0) -> dict:
    valid = [r for r in rows if r["valid"]]
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}

    def stage_compare(min_act: int) -> dict:
        diffs = [int(r["Search_act"] >= min_act) - int(r["Policy_act"] >= min_act) for r in valid]
        out = paired_effect(diffs, len(rows))
        out["control"] = sum(r["Policy_act"] >= min_act for r in valid)
        out["treatment"] = sum(r["Search_act"] >= min_act for r in valid)
        return out

    def deaths(arm: str) -> dict:
        c = Counter()
        for r in valid:
            if r[arm] == "lost":
                c[f"act{r[arm + '_act']}_{room_names.get(r[arm + '_room'], 'other')}"] += 1
        return dict(sorted(c.items()))

    n_valid = max(1, len(valid))
    tot_dec = sum(r["Search_steps"] for r in valid)
    tot_elig = sum(r["eligible_combat"] for r in valid)
    tot_searches = sum(r["searches"] for r in valid)
    tot_esc = sum(r.get("escalations", r["searches"]) for r in valid)
    tot_overrides = sum(r["overrides"] for r in valid)
    tot_rollouts = sum(r["rollouts"] for r in valid)
    tot_rsteps = sum(r["rollout_steps"] for r in valid)
    tot_ms = sum(r["search_ms"] for r in valid)

    cost = dict(
        mean_decisions_per_game=tot_dec / n_valid,
        mean_eligible_per_game=tot_elig / n_valid,
        mean_searches_per_game=tot_searches / n_valid,
        mean_escalations_per_game=tot_esc / n_valid,
        escalation_rate_of_searches=tot_esc / max(1, tot_searches),
        trigger_rate_of_eligible=tot_searches / max(1, tot_elig),
        trigger_rate_of_all_decisions=tot_searches / max(1, tot_dec),
        mean_overrides_per_game=tot_overrides / n_valid,
        override_rate_of_searches=tot_overrides / max(1, tot_searches),
        mean_rollouts_per_game=tot_rollouts / n_valid,
        mean_rollout_steps_per_game=tot_rsteps / n_valid,
        mean_search_ms_per_game=tot_ms / n_valid,
        mean_ms_per_triggered_search=tot_ms / max(1, tot_searches),
        wall_policy_s=wall_policy_s,
        wall_search_s=wall_search_s,
        wall_overhead_ratio=(wall_search_s / wall_policy_s) if wall_policy_s > 0 else 0.0,
        amortized_extra_ms_per_search=((wall_search_s - wall_policy_s) * 1000.0 / max(1, tot_searches)) if wall_search_s > wall_policy_s else 0.0,
    )
    half = max(1, len(rows) // 2)
    return dict(
        full=paired_win_summary(rows, "Policy", "Search"),
        act2=stage_compare(2),
        act3=stage_compare(3),
        final_reached={k: sum(r[k + "_final"] for r in valid) for k in ("Policy", "Search")},
        outcomes={k: dict(Counter(r[k] for r in rows)) for k in ("Policy", "Search")},
        deaths={k: deaths(k) for k in ("Policy", "Search")},
        cost=cost,
        halves=[paired_win_summary(rows[i : i + half], "Policy", "Search") for i in range(0, len(rows), half)],
        excluded=[r for r in rows if not r["valid"]],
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


def run_cohort(
    out_dir: Path,
    seeds: list[str],
    model,
    ascension: int,
    search_cfg: SearchConfig,
    runtime_info: dict,
    tag: str,
) -> dict:
    plan = dict(
        schema="rq2-paired-eval-v1",
        tag=tag,
        ascension=ascension,
        runtime=runtime_info,
        unified_sha256=confirm.FROZEN_MODEL_SHA,
        search_cfg=asdict(search_cfg),
        tolerance=TOLERANCE,
        width=WIDTH,
        block_size=BLOCK_SIZE,
        count=len(seeds),
        first_seed=seeds[0],
        last_seed=seeds[-1],
        driver=file_sha256(Path(__file__)),
        search_code=file_sha256(ROOT / "sts2_rl/combat_search.py"),
    )
    rows = []
    hashes = {}
    wall_p = 0.0
    wall_s = 0.0
    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        write_progress(out_dir, tag, 0, len(seeds))
        with SearchEnginePool(WIDTH) as pool:
            for j in range(0, len(seeds), BLOCK_SIZE):
                block = seeds[j : j + BLOCK_SIZE]
                path = out_dir / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                    wall_p += float(batch.get("wall_policy_s", 0.0))
                    wall_s += float(batch.get("wall_search_s", 0.0))
                else:
                    t0 = time.perf_counter()
                    pol = play_games_with_search(
                        pool, block, model, ascension=ascension, search_cfg=SearchConfig(enabled=False),
                    )
                    dp = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    srch = play_games_with_search(
                        pool,
                        block,
                        model,
                        ascension=ascension,
                        search_cfg=search_cfg,
                        heartbeat_s=60.0,
                        heartbeat_tag=f"{tag}:{j:03d}",
                    )
                    ds = time.perf_counter() - t1
                    batch = dict(Policy=pol, Search=srch, wall_policy_s=dp, wall_search_s=ds)
                    pair_batch(batch, block)
                    write_json(path, batch)
                    wall_p += dp
                    wall_s += ds
                rows.extend(pair_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(out_dir, tag, len(rows), len(seeds))
                st = paired_win_summary(rows, "Policy", "Search")
                c = summarize_rq2(rows, wall_policy_s=wall_p, wall_search_s=wall_s)["cost"]
                print(
                    f"[rq2 {tag}] {len(rows):>3}/{len(seeds)} "
                    f"Policy={st['control']} ({st['control_rate_pp']:.2f}%) "
                    f"Search={st['treatment']} ({st['treatment_rate_pp']:.2f}%) "
                    f"delta={st['delta_pp']:+.2f}pp (net {st['net']:+d}, unk={st['unknown_pairs']}) "
                    f"srch/g={c['mean_searches_per_game']:.1f} esc/g={c['mean_escalations_per_game']:.1f} "
                    f"ovr/g={c['mean_overrides_per_game']:.1f} "
                    f"rsteps/g={c['mean_rollout_steps_per_game']:.0f} wall={wall_s:.0f}s",
                    flush=True,
                )
        csv_path = out_dir / "pairs.csv"
        write_csv(csv_path, rows)
        report = dict(
            status="complete",
            plan=plan,
            hashes=hashes,
            pairs_sha256=file_sha256(csv_path),
            **summarize_rq2(rows, wall_policy_s=wall_p, wall_search_s=wall_s),
        )
        write_json(out_dir / "summary.json", report)
        write_progress(out_dir, "complete", len(seeds), len(seeds), status="complete")
        print(f"[rq2 {tag} FINAL]", report["full"], flush=True)
        print(f"[rq2 {tag} COST]", report["cost"], flush=True)
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "a10", "a0"), required=True)
    parser.add_argument("--preset", choices=list(PRESETS), default="scout_fast")
    opt = parser.parse_args()

    nosl_audit = OUT_ROOT / "nosl-audit/summary.json"
    if not nosl_audit.exists() or read_json(nosl_audit).get("status") != "passed":
        raise SystemExit("Run scripts.audit_rq2_search_nosl first and ensure it passes.")

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    model, uni_ck = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=confirm.FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    model = model.to(args.student_device)
    check_all_disjoint(uni_ck)

    if opt.mode == "bench":
        run_cohort(
            OUT_ROOT / f"bench-a10-{opt.preset}",
            BENCH_SEEDS,
            model,
            ascension=10,
            search_cfg=PRESETS[opt.preset],
            runtime_info=runtime_info,
            tag=f"bench-{opt.preset}",
        )
    elif opt.mode == "a10":
        run_cohort(
            OUT_ROOT / f"pilot-a10-{opt.preset}",
            A10_SEEDS,
            model,
            ascension=10,
            search_cfg=PRESETS[opt.preset],
            runtime_info=runtime_info,
            tag=f"a10-{opt.preset}",
        )
    elif opt.mode == "a0":
        run_cohort(
            OUT_ROOT / f"pilot-a0-{opt.preset}",
            A0_SEEDS,
            model,
            ascension=0,
            search_cfg=PRESETS[opt.preset],
            runtime_info=runtime_info,
            tag=f"a0-{opt.preset}",
        )


if __name__ == "__main__":
    main()
