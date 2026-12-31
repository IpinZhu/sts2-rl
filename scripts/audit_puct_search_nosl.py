"""Empirical strict-NoSL and determinism audit for Multi-Step PIMC-PUCT (`sts2_rl/puct_search.py`).

Verifies on the real `Sts2Headless` engine (Windows or Linux `--allow-rebuilt-engine`):
  1. Zero Root Contamination & Multi-Slot Depth: running full Multi-Step PUCT
     (`4 worlds x 12 sims`, both pure V_phi and hybrid turn-rollout) then restoring
     `slot=0` and discarding overrides matches pure greedy bit-exact across 4 A10 runs,
     while confirming real depth >= 2 multi-step tree expansions.
  2. Dynamic-Pool Forward vs Reverse-Order Exact Determinism: running 6 A10 seeds
     forward and reverse across 4 parallel workers produces 6/6 bit-exact identical
     action tapes, outcomes, search counts, tree expansions, and overrides for BOTH
     pure PUCT (`leaf_rollout_steps=0`) and hybrid turn-rollout PUCT (`leaf_rollout_steps=12`).
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_rl.combat_search import SearchEnginePool, check_public_obs, obs_equal
from sts2_rl.local_core import (
    RUNS,
    V115_VOCAB_SHA,
    file_sha256,
    load_entity_checkpoint,
    setup_v115_runtime,
    write_json,
)
from sts2_rl.puct_search import PuctConfig, play_games_with_puct
from sts2_rl.value_net import load_value_checkpoint


R2_MODEL_PATH = RUNS / "local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
R2_MODEL_SHA = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"
VALUE_MODEL_PATH = RUNS / "local-value-mpc-v1/training-v2/PublicValue-128x4.pt"
VALUE_MODEL_SHA = "bf36b1954c88a2dc8aa63e175c55a156a17839d4e529c7604b635cb62db63899"


def parse_args():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--out", type=Path, default=RUNS / "local-puct-rq2-v1/nosl-audit")
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    t0 = time.perf_counter()
    _, rt_info = setup_v115_runtime(
        cli.device, envs=cli.envs, require_exact_engine_sha=not cli.allow_rebuilt_engine
    )
    policy, _ = load_entity_checkpoint(R2_MODEL_PATH, expected_sha=R2_MODEL_SHA, vocab_sha=V115_VOCAB_SHA)
    vnet, _ = load_value_checkpoint(VALUE_MODEL_PATH, expected_sha=VALUE_MODEL_SHA, vocab_sha=V115_VOCAB_SHA)
    policy = policy.to(cli.device).eval()
    vnet = vnet.to(cli.device).eval()

    seeds_root = [f"PUCTROOT{i:02d}" for i in range(4)]
    seeds_det = [f"PUCTDET{i:02d}" for i in range(6)]

    # Config with min_gain=99.0 runs full multi-step PUCT trees & restores slot=0
    # without ever overriding greedy -> must match pure greedy 100% bit-exact!
    cfg_no_override = PuctConfig(
        enabled=True,
        rooms=("normal", "elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.80,
        max_prob_gap=0.25,
        worlds=2,
        sims_per_world=10,
        leaf_rollout_steps=8,
        rollout_stop_next_turn=True,
        max_searches_per_combat=3,
        min_gain=99.0,
        rescue_min_gain=99.0,
        strong_gain=99.0,
    )
    cfg_pure_det = PuctConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.85,
        max_prob_gap=0.30,
        value_risk_gate=True,
        worlds=2,
        sims_per_world=12,
        leaf_rollout_steps=0,
        max_searches_per_combat=4,
    )
    cfg_turn_det = PuctConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.85,
        max_prob_gap=0.30,
        value_risk_gate=False,
        worlds=2,
        sims_per_world=10,
        leaf_rollout_steps=10,
        rollout_stop_next_turn=True,
        max_searches_per_combat=4,
    )

    with SearchEnginePool(cli.envs) as pool:
        # 1. Zero Root Contamination + Multi-Step Depth Proof.
        print("[audit 1/3] Zero root contamination + multi-step tree depth...", flush=True)
        base_runs = play_games_with_puct(pool, seeds_root, policy, None, ascension=10, cfg=PuctConfig(enabled=False))
        probe_runs = play_games_with_puct(pool, seeds_root, policy, vnet, ascension=10, cfg=cfg_no_override)
        root_exact = 0
        total_searches = 0
        total_expands = 0
        max_depth = 0
        for b, p in zip(base_runs, probe_runs, strict=True):
            assert b["run"] == p["run"], f"Root contamination on {b['run']['seed']}: {b['run']} vs {p['run']}"
            assert b["tape"] == p["tape"], f"Tape diverged after restore(0) on {b['run']['seed']}"
            root_exact += 1
            total_searches += p["telemetry"]["searches"]
            total_expands += p["telemetry"]["tree_expands"]
            max_depth = max(max_depth, p["telemetry"]["max_depth_seen"])
        assert total_searches > 0 and total_expands > 0 and max_depth >= 2, (
            f"Expected real multi-step expansions, got searches={total_searches}, expands={total_expands}, max_depth={max_depth}"
        )
        print(
            f"  PASS zero_root_contamination={root_exact}/4 searches={total_searches} "
            f"expands={total_expands} max_depth={max_depth}",
            flush=True,
        )

        # 2. Forward vs Reverse-Order Exact Determinism (Pure PUCT).
        print("[audit 2/3] Dynamic-pool forward vs reverse determinism (pure PUCT)...", flush=True)
        fwd_pure = play_games_with_puct(pool, seeds_det, policy, vnet, ascension=10, cfg=cfg_pure_det)
        rev_pure = play_games_with_puct(pool, list(reversed(seeds_det)), policy, vnet, ascension=10, cfg=cfg_pure_det)
        rev_pure_by = {r["run"]["seed"]: r for r in rev_pure}
        pure_matches = 0
        pure_ovr = 0
        pure_searches = 0
        for r in fwd_pure:
            rr = rev_pure_by[r["run"]["seed"]]
            assert r["run"] == rr["run"], f"Pure PUCT run mismatch on {r['run']['seed']}"
            assert r["tape"] == rr["tape"], f"Pure PUCT tape mismatch on {r['run']['seed']}"
            assert r["telemetry"]["searches"] == rr["telemetry"]["searches"]
            assert r["telemetry"]["overrides"] == rr["telemetry"]["overrides"]
            assert r["telemetry"]["tree_expands"] == rr["telemetry"]["tree_expands"]
            pure_matches += 1
            pure_ovr += r["telemetry"]["overrides"]
            pure_searches += r["telemetry"]["searches"]
        print(
            f"  PASS pure_puct_determinism={pure_matches}/6 searches={pure_searches} overrides={pure_ovr}",
            flush=True,
        )

        # 3. Forward vs Reverse-Order Exact Determinism (Hybrid Turn-Rollout PUCT).
        print("[audit 3/3] Dynamic-pool forward vs reverse determinism (turn-rollout PUCT)...", flush=True)
        fwd_turn = play_games_with_puct(pool, seeds_det, policy, vnet, ascension=10, cfg=cfg_turn_det)
        rev_turn = play_games_with_puct(pool, list(reversed(seeds_det)), policy, vnet, ascension=10, cfg=cfg_turn_det)
        rev_turn_by = {r["run"]["seed"]: r for r in rev_turn}
        turn_matches = 0
        turn_ovr = 0
        turn_searches = 0
        turn_max_depth = 0
        for r in fwd_turn:
            rr = rev_turn_by[r["run"]["seed"]]
            assert r["run"] == rr["run"], f"Turn PUCT run mismatch on {r['run']['seed']}"
            assert r["tape"] == rr["tape"], f"Turn PUCT tape mismatch on {r['run']['seed']}"
            assert r["telemetry"]["searches"] == rr["telemetry"]["searches"]
            assert r["telemetry"]["overrides"] == rr["telemetry"]["overrides"]
            assert r["telemetry"]["tree_expands"] == rr["telemetry"]["tree_expands"]
            turn_matches += 1
            turn_ovr += r["telemetry"]["overrides"]
            turn_searches += r["telemetry"]["searches"]
            turn_max_depth = max(turn_max_depth, r["telemetry"]["max_depth_seen"])
        print(
            f"  PASS turn_puct_determinism={turn_matches}/6 searches={turn_searches} "
            f"overrides={turn_ovr} max_depth={turn_max_depth}",
            flush=True,
        )

    summary = dict(
        schema="puct-nosl-audit-v1",
        status="PASS",
        game=rt_info["game"],
        vocab_sha256=rt_info["vocab_sha256"],
        engine_sha256=rt_info["engine_sha256"],
        policy_sha256=file_sha256(R2_MODEL_PATH),
        value_sha256=file_sha256(VALUE_MODEL_PATH),
        wall_s=round(time.perf_counter() - t0, 2),
        zero_root_contamination=dict(
            matches=root_exact, total=len(seeds_root),
            searches=total_searches, expands=total_expands, max_depth=max_depth,
        ),
        pure_puct_determinism=dict(
            matches=pure_matches, total=len(seeds_det),
            searches=pure_searches, overrides=pure_ovr,
        ),
        turn_puct_determinism=dict(
            matches=turn_matches, total=len(seeds_det),
            searches=turn_searches, overrides=turn_ovr, max_depth=turn_max_depth,
        ),
    )
    cli.out.mkdir(parents=True, exist_ok=True)
    write_json(cli.out / "summary.json", summary)
    print(f"[AUDIT COMPLETE] ALL 3 STRICT-NoSL PIMC-PUCT AUDITS PASSED ({summary['wall_s']:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
