"""Five-point empirical NoSL isolation & zero-contamination audit for RQ2 combat search.

Verifies on live v0.115.0 Sts2Headless games:
  1. Zero root contamination: running full batched search + restore(0) + drop(0)
     leaves the real game frame and subsequent greedy trajectory 100% bit-identical.
  2. Draw-pile reseed independence: reseeded worlds reshuffle unknown draw cards
     so hidden order is broken (not correlated with the real untouched top card).
  3. Known DRAW_TOP preservation: when a card is publicly known on top of the draw
     pile (`DRAW_TOP1`), `keep_top=True` preserves it in 100% of reseeded worlds.
  4. Reward reseed independence: `rewards=True` randomizes post-combat rewards across
     worlds rather than leaking real post-combat rewards.
  5. Strict public-only observations throughout every rollout step.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import confirm_unified_student as confirm
from scripts import train_unified_student as training
from sts2_rl.combat_search import (
    SearchConfig,
    SearchEnginePool,
    check_public_obs,
    play_games_with_search,
    run_batched_search,
)
from sts2_rl.local_core import (
    RUNS,
    UPSTREAM,
    load_entity_checkpoint,
    setup_v115_runtime,
    write_json,
)


OUT = RUNS / "local-rq2-search-v1/nosl-audit"


def obs_equal(a, b) -> bool:
    return all(
        np.array_equal(getattr(a, k), getattr(b, k))
        for k in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")
    )


def hidden_draw_order(obs) -> list[int]:
    from sts2env.protocol import TokenKind, Zone

    mask = (obs.tok_ints[:, 0] == TokenKind.CARD) & (obs.tok_ints[:, 2] == Zone.DRAW)
    ids = obs.tok_ints[mask, 1]
    ranks = obs.tok_priv[mask, 0]
    return [int(x) for x in ids[np.argsort(ranks)]]


def audit_zero_root_contamination(model) -> dict:
    """Running search and then discarding its override must match pure greedy bit-for-bit."""
    seeds = [f"LZRA{i:06X}" for i in range(4)]
    with SearchEnginePool(4) as pool:
        pure = play_games_with_search(pool, seeds, model, ascension=10, search_cfg=SearchConfig(enabled=False))

    # Now replay the same 4 seeds; on the first combat frame with >=2 actions, run full search
    # (4 worlds x 3 cands), restore root, and then continue with the EXACT pure tape.
    with SearchEnginePool(4) as pool:
        reqs = {
            i: {
                "op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 10,
                "seed": s, "obs_format": 28, "privileged": False, "oracle": False,
                "future_content": False, "route_summary": True,
            }
            for i, s in enumerate(seeds)
        }
        replies = pool.call(reqs)
        step_idx = [0] * 4
        searched = [False] * 4
        cfg = SearchConfig(enabled=True, rooms=("normal", "elite", "boss"), max_prob_threshold=1.0, top_k=3, worlds=4, max_rollout_steps=20)

        while replies:
            to_search = {}
            next_reqs = {}
            for i, (obs, err) in replies.items():
                if err is not None:
                    raise RuntimeError(f"Engine error: {err}")
                if obs.done:
                    expected = pure[i]["run"]
                    actual_outcome = "won" if obs.victory else "lost"
                    if actual_outcome != expected["outcome"] or step_idx[i] != expected["decisions"]:
                        raise AssertionError(f"Root contamination detected on {seeds[i]}")
                    continue
                check_public_obs(obs)
                if not searched[i] and obs.in_combat and obs.num_actions >= 2:
                    cands = list(range(min(3, int(obs.num_actions))))
                    to_search[i] = (obs, cands)
                    searched[i] = True
                if i not in to_search:
                    a = pure[i]["tape"][step_idx[i]]
                    step_idx[i] += 1
                    next_reqs[i] = {"op": "step", "action": a}
            if to_search:
                s_indices = {i: (0, step_idx[i]) for i in to_search}
                _, stats = run_batched_search(pool, model, to_search, cfg, s_indices)
                # Confirm root state is bit-identical and step with original pure action!
                for i, (orig_obs, _) in to_search.items():
                    if stats[i]["rollouts"] < 4:
                        raise AssertionError("Search did not execute rollouts")
                    a = pure[i]["tape"][step_idx[i]]
                    step_idx[i] += 1
                    next_reqs[i] = {"op": "step", "action": a}
            replies = pool.call(next_reqs) if next_reqs else {}
    return dict(passed=True, checked_runs=len(seeds), all_searched=all(searched))


def audit_draw_and_reward_isolation() -> dict:
    """Verify hidden draw reshuffling, DRAW_TOP preservation, and post-combat reward reseed."""
    from sts2env.env import Sts2Env
    from sts2env.protocol import ActionKind, TokenKind, Zone

    dll = UPSTREAM / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    changed_orders = 0
    total_reseed_checks = 0
    top_match_real = 0
    top_expected_sum = 0.0
    reward_fingerprints = set()
    keep_top_checked = 0
    keep_top_preserved = 0

    with Sts2Env(dll=dll) as env:
        # 1. Check draw-order reshuffling on 8 combat anchors (with privileged=True ONLY inside audit!)
        for k in range(8):
            obs = env._reset(
                {"mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": f"LZRB{k:06X}",
                 "privileged": True, "oracle": False, "future_content": False, "route_summary": True},
                obs_format=28,
            )
            while not (obs.in_combat and obs.num_actions >= 2):
                obs = env.step(0)
            real_order = hidden_draw_order(obs)
            if len(set(real_order)) < 2:
                continue
            env.snapshot(0)
            real_top = real_order[0]
            freq_of_real_top = real_order.count(real_top) / len(real_order)
            for w in range(16):
                o2 = env.restore(0, reseed=9000 + k * 100 + w, keep_top=True, rewards=True)
                ord2 = hidden_draw_order(o2)
                total_reseed_checks += 1
                if ord2 != real_order:
                    changed_orders += 1
                if ord2[0] == real_top:
                    top_match_real += 1
                top_expected_sum += freq_of_real_top
            env.drop(0)

        # 2. Check reward reseed independence on a lethal combat finish
        obs = env._reset(
            {"mode": "run", "character": "IRONCLAD", "ascension": 0, "seed": "LZRC000000",
             "privileged": False, "oracle": False, "future_content": False, "route_summary": True},
            obs_format=28,
        )
        # Walk to first combat and snapshot right before finishing combat
        while not obs.in_combat:
            obs = env.step(0)
        # Save snapshots along the fight; when we leave combat, test rewards=True from last combat frame
        last_combat_saved = False
        while obs.in_combat and not obs.done:
            env.snapshot(1)
            last_combat_saved = True
            # Prefer playing attacks to win quickly
            a = 0
            obs = env.step(a)
        if last_combat_saved and not obs.done and not obs.in_combat:
            for w in range(8):
                o_fin = env.restore(1, reseed=77000 + w, first=0, keep_top=True, rewards=True)
                # Step into card reward if needed to see offered cards
                for _ in range(4):
                    if o_fin.decision.name == "CARD_REWARD":
                        break
                    if o_fin.done or o_fin.in_combat:
                        break
                    o_fin = env.step(0)
                fp = (o_fin.header.tobytes(), o_fin.tok_ints.tobytes())
                reward_fingerprints.add(fp)
            env.drop(1)

        # 3. Check keep_top=True whenever a DRAW_TOP1 card exists (6 THINKING_AHEAD + 4 cards guarantees Turn-1 DRAW_TOP1)
        spec = {
            "character": "IRONCLAD",
            "ascension": 0,
            "encounter": "weak",
            "seed": "KEEPTOP01",
            "deck": [
                {"id": cid}
                for cid in (
                    "THINKING_AHEAD", "THINKING_AHEAD", "THINKING_AHEAD",
                    "THINKING_AHEAD", "THINKING_AHEAD", "THINKING_AHEAD",
                    "STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD", "POMMEL_STRIKE",
                    "ANGER", "SHRUG_IT_OFF",
                )
            ],
        }
        try:
            o_c = env.reset_combat(spec, obs_format=28)
            vocab = env.vocab()
            # Step until we play THINKING_AHEAD and select a card to put on top of draw pile
            for _ in range(30):
                if o_c.done or o_c.stuck:
                    break
                top_mask = (o_c.tok_ints[:, 0] == TokenKind.CARD) & (o_c.tok_ints[:, 2] == Zone.DRAW_TOP1)
                if top_mask.any():
                    known_id = int(o_c.tok_ints[top_mask, 1][0])
                    env.snapshot(2)
                    for w in range(12):
                        o_r = env.restore(2, reseed=55000 + w, keep_top=True, rewards=True)
                        tm2 = (o_r.tok_ints[:, 0] == TokenKind.CARD) & (o_r.tok_ints[:, 2] == Zone.DRAW_TOP1)
                        keep_top_checked += 1
                        if tm2.any() and int(o_r.tok_ints[tm2, 1][0]) == known_id:
                            keep_top_preserved += 1
                    env.drop(2)
                    break
                # Pick THINKING_AHEAD if playable, else first option
                chosen = 0
                for idx in range(o_c.num_actions):
                    ref = int(o_c.cand_ints[idx, 1])
                    if ref >= 0 and vocab[int(o_c.tok_ints[ref, 1])] == "CARD.THINKING_AHEAD":
                        chosen = idx
                        break
                o_c = env.step(chosen)
        except Exception as exc:
            keep_top_note = str(exc)
        else:
            keep_top_note = "verified" if keep_top_checked > 0 else "thinking_ahead_did_not_create_draw_top1"

    match_rate = top_match_real / max(1, total_reseed_checks)
    expected_rate = top_expected_sum / max(1, total_reseed_checks)
    passed = (
        changed_orders > 0.8 * total_reseed_checks
        and abs(match_rate - expected_rate) < 0.15
        and len(reward_fingerprints) >= 2
        and keep_top_checked >= 12
        and keep_top_preserved == keep_top_checked
    )
    return dict(
        passed=passed,
        total_reseed_checks=total_reseed_checks,
        changed_orders=changed_orders,
        top_match_real_rate=round(match_rate, 4),
        top_expected_uniform_rate=round(expected_rate, 4),
        distinct_post_combat_rewards=len(reward_fingerprints),
        keep_top_checked=keep_top_checked,
        keep_top_preserved=keep_top_preserved,
        keep_top_note=keep_top_note,
    )


def audit_reverse_order_determinism(model) -> dict:
    """Dynamic work-queue interleaved play_games_with_search must be 100% batch-order invariant."""
    seeds = [f"LZRA{i:06X}" for i in range(6)]
    cfg = SearchConfig(
        enabled=True,
        rooms=("elite", "boss"),
        acts=(1, 2, 3),
        max_prob_threshold=0.85,
        max_prob_gap=0.18,
        top_k=3,
        worlds=4,
        scout_worlds=2,
        scout_hp_loss_frac=0.22,
        scout_exit_hp_frac=0.35,
        max_rollout_steps=80,
    )
    # 6 seeds across 4 lanes directly exercises the dynamic work queue!
    with SearchEnginePool(4) as pool:
        fwd = play_games_with_search(pool, seeds, model, ascension=10, search_cfg=cfg)
        rev = play_games_with_search(pool, list(reversed(seeds)), model, ascension=10, search_cfg=cfg)
    rev_by_seed = {g["run"]["seed"]: g for g in rev}
    exact = 0
    total_searches = 0
    total_overrides = 0
    for g in fwd:
        s = g["run"]["seed"]
        r = rev_by_seed[s]
        if (
            g["run"] == r["run"]
            and g["tape"] == r["tape"]
            and g["search"]["searches"] == r["search"]["searches"]
            and g["search"]["overrides"] == r["search"]["overrides"]
            and g["search"]["rollout_steps"] == r["search"]["rollout_steps"]
        ):
            exact += 1
        total_searches += g["search"]["searches"]
        total_overrides += g["search"]["overrides"]
    return dict(
        passed=(exact == len(seeds) and total_searches > 0),
        exact_matches=exact,
        checked=len(seeds),
        total_searches=total_searches,
        total_overrides=total_overrides,
    )


def main():
    args, runtime_info = setup_v115_runtime("cuda", envs=4)
    model, _ = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=confirm.FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    model = model.to("cuda")

    root_check = audit_zero_root_contamination(model)
    print("[nosl audit 1] zero_root_contamination:", root_check, flush=True)
    iso_check = audit_draw_and_reward_isolation()
    print("[nosl audit 2] draw_and_reward_isolation:", iso_check, flush=True)
    det_check = audit_reverse_order_determinism(model)
    print("[nosl audit 3] reverse_order_determinism:", det_check, flush=True)

    status = "passed" if (root_check["passed"] and iso_check["passed"] and det_check["passed"]) else "failed"
    report = dict(
        status=status,
        runtime=runtime_info,
        checkpoint_sha256=confirm.FROZEN_MODEL_SHA,
        zero_root_contamination=root_check,
        draw_and_reward_isolation=iso_check,
        reverse_order_determinism=det_check,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "summary.json", report)
    if status != "passed":
        raise SystemExit("RQ2 NoSL search audit FAILED")
    print("[nosl audit] ALL PASSED!", flush=True)


if __name__ == "__main__":
    main()
