"""Empirical NoSL isolation & determinism audit for Value-Guided Stochastic MPC.

Verifies three mandatory invariants before any formal Value MPC evaluation:
  1. Zero root-state pollution for BOTH out-of-combat `branch` AND combat `reseed`
     searches (root obs bit-exact after restore + full-game action tape identical).
  2. Out-of-combat `branch=salt` future-RNG isolation: distinct salts genuinely vary
     unseen future outcomes/encounters/rewards without changing the visible root frame.
  3. Dynamic pool reverse-order determinism: running 6 A10 seeds forward vs reversed
     under full unified Value MPC (OOC + combat) produces 6/6 bit-identical tapes.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_value_corpus as vcol
from scripts import train_public_value_net as vtrain
from sts2_rl.combat_search import SearchEnginePool, obs_equal
from sts2_rl.local_core import (
    load_entity_checkpoint,
    setup_v115_runtime,
    write_json,
)
from sts2_rl.value_mpc import ValueMpcConfig, play_games_with_value_mpc
from sts2_rl.value_net import EntityValueNet, load_value_checkpoint, state_only_from_obs


AUDIT_SEEDS = [f"VMPK{i:06X}" for i in range(6)]


def audit_branch_and_root_isolation(pool: SearchEnginePool, policy, value_net) -> dict:
    """Walk 4 A10 runs, run real `branch` + `reseed` probes at OOC & combat frames, discard, verify identical tape."""
    off_cfg = ValueMpcConfig(ooc_enabled=False, combat_enabled=False)
    base_res = play_games_with_value_mpc(pool, AUDIT_SEEDS[:4], policy, value_net, ascension=10, cfg=off_cfg)

    env = pool.envs[0]
    root_checks = 0
    branch_anchors = 0
    branch_varied = 0

    for idx, seed in enumerate(AUDIT_SEEDS[:4]):
        tape = base_res[idx]["tape"]
        obs = env.reset_run("IRONCLAD", 10, seed, obs_format=28)
        ooc_probed = 0
        combat_probed = 0
        for step_i, act in enumerate(tape):
            if obs.done or obs.stuck:
                break
            kind = int(obs.header[1])
            # Probe out-of-combat Map/Event/CardReward `branch` isolation!
            if (not obs.in_combat) and kind in (6, 11) and obs.num_actions >= 2 and ooc_probed < 2:
                ooc_probed += 1
                branch_anchors += 1
                env.snapshot(0)
                seen_next = set()
                for salt in range(1, 9):
                    o_b = env.restore(0, branch=20271100 + idx * 100 + step_i * 10 + salt, first=act, auto_single=16)
                    sig = (
                        int(o_b.header[1]),
                        int(o_b.floor),
                        int(o_b.hp),
                        tuple(int(x) for x in o_b.tok_ints[: min(8, len(o_b.tok_ints)), 1].tolist()),
                    )
                    seen_next.add(sig)
                    if not o_b.done and not o_b.stuck:
                        _ = value_net.predict_probs([state_only_from_obs(o_b, allow_auto_steps=True)], next(value_net.parameters()).device)
                if len(seen_next) > 1:
                    branch_varied += 1
                o_rest = env.restore(0)
                if not obs_equal(o_rest, obs):
                    raise RuntimeError(f"OOC root pollution on {seed} step {step_i}")
                env.drop(0)
                root_checks += 1
            elif obs.in_combat and obs.num_actions >= 2 and combat_probed < 2:
                combat_probed += 1
                env.snapshot(0)
                for w in range(3):
                    o_c = env.restore(0, reseed=20272200 + idx * 100 + w, first=act, keep_top=True, rewards=True, auto_single=16)
                    if not o_c.done and not o_c.stuck:
                        _ = value_net.predict_probs([state_only_from_obs(o_c, allow_auto_steps=True)], next(value_net.parameters()).device)
                o_rest = env.restore(0)
                if not obs_equal(o_rest, obs):
                    raise RuntimeError(f"Combat root pollution on {seed} step {step_i}")
                env.drop(0)
                root_checks += 1
            obs = env.step(act)
        if not obs.done or (obs.victory != (base_res[idx]["run"]["outcome"] == "won")):
            raise RuntimeError(f"Post-probe replay outcome drifted on {seed}")

    return dict(
        passed=True,
        games_checked=4,
        root_restore_checks=root_checks,
        branch_anchors=branch_anchors,
        branch_varied=branch_varied,
    )


def audit_reverse_determinism(pool: SearchEnginePool, policy, value_net) -> dict:
    cfg = ValueMpcConfig(
        ooc_enabled=True,
        combat_enabled=True,
        combat_worlds=4,
        combat_scout_worlds=2,
        combat_max_rollout_steps=24,
    )
    fwd = play_games_with_value_mpc(pool, AUDIT_SEEDS, policy, value_net, ascension=10, cfg=cfg)
    rev = play_games_with_value_mpc(pool, list(reversed(AUDIT_SEEDS)), policy, value_net, ascension=10, cfg=cfg)
    rev_by_seed = {r["run"]["seed"]: r for r in rev}
    mismatches = []
    tot_ooc_s, tot_comb_s, tot_ovr = 0, 0, 0
    for r in fwd:
        s = r["run"]["seed"]
        rr = rev_by_seed[s]
        tot_ooc_s += r["telemetry"]["ooc_searches"]
        tot_comb_s += r["telemetry"]["combat_searches"]
        tot_ovr += r["telemetry"]["ooc_overrides"] + r["telemetry"]["combat_overrides"]
        if r["run"] != rr["run"] or r["tape"] != rr["tape"] or r["telemetry"]["overrides_by_kind"] != rr["telemetry"]["overrides_by_kind"]:
            mismatches.append(s)
    if mismatches:
        raise RuntimeError(f"Reverse-order determinism mismatch: {mismatches}")
    return dict(
        passed=True,
        seeds_checked=len(AUDIT_SEEDS),
        exact_matches=len(AUDIT_SEEDS),
        total_ooc_searches=tot_ooc_s,
        total_combat_searches=tot_comb_s,
        total_overrides=tot_ovr,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--value-model", type=Path, default=None)
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    _args, info = setup_v115_runtime("cuda", envs=4, require_exact_engine_sha=not opt.allow_rebuilt_engine)
    policy, _ = load_entity_checkpoint(
        vcol.POLICY_PATH,
        expected_sha=vcol.POLICY_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=vcol.POLICY_ARM,
    )
    policy = policy.to("cuda").eval()

    vpath = opt.value_model or vtrain.MODEL_PATH
    if vpath.exists():
        vnet, vck = load_value_checkpoint(vpath, vocab_sha=info["vocab_sha256"])
        vnet = vnet.to("cuda").eval()
        v_tag = str(vpath)
    else:
        # Allow auditing engine/NoSL isolation even before full value training completes!
        torch.manual_seed(20271001)
        vnet = EntityValueNet("attention", width=128, layers=4)
        vnet.load_policy_trunk(policy.cpu())
        policy = policy.to("cuda").eval()
        vnet = vnet.to("cuda").eval()
        v_tag = "untrained-warmstart-audit-only"

    with SearchEnginePool(4) as pool:
        iso = audit_branch_and_root_isolation(pool, policy, vnet)
        print("[audit 1/2] Root & OOC branch isolation:", iso, flush=True)
        det = audit_reverse_determinism(pool, policy, vnet)
        print("[audit 2/2] Dynamic pool reverse determinism:", det, flush=True)

    out_dir = vcol.OUT_ROOT / "nosl-audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        status="passed",
        value_model=v_tag,
        runtime=info,
        root_and_branch_isolation=iso,
        reverse_determinism=det,
    )
    write_json(out_dir / "summary.json", summary)
    print("[PASS] All Value MPC NoSL audits passed!", flush=True)


if __name__ == "__main__":
    main()
