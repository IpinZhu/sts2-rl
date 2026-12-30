"""Stage 1C: Strictly-NoSL Value-Guided Stochastic MPC (`Combat` + `Out-of-Combat`).

Uses frozen policy `EntityStudent` (`R2`) + teacher-free strictly-NoSL `EntityValueNet`
(`V_phi(o_t) = P(win_run | o_t)`) in ONE unified whole-run win-probability currency:
  1. Out-of-Combat Value Lookahead (`CardSelect`, `CardReward`, `Bundle`, `RestSite`,
     `Shop`, `Treasure`, and optionally `Event` / `Map`):
     Uses `snapshot(0)` -> `restore(0, branch=s_w, first=a, auto_single=16)` (fair
     future RNG reset preserving everything visible), optionally resolves 1-2 immediate
     sub-screen steps (e.g., Campfire Smith -> CardSelect, Shop Remove -> CardSelect),
     and evaluates `V_phi(o_post)` in ~2-4 ms.
  2. Value-Guided Multi-World Combat Search (`Elites` + `Act 1/2/3 Bosses`):
     Uses `snapshot(0)` -> `restore(0, reseed=s_w, first=a, keep_top=True, rewards=True,
     auto_single=16)` with two-stage scout/expand, evaluating BOTH combat-exit leaves
     and truncated horizon leaves (`max_rollout_steps=36`) directly with `V_phi(o_leaf)`
     — eliminating hand-crafted heuristics and horizon cliffs while running 3-4x faster.

Every search asserts bit-exact `obs_equal` upon `restore(0)` and enforces strict NoSL
public-observation checks on every single rollout frame.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time

import numpy as np
import torch

from .combat_search import (
    SIM_GUARD_CFG,
    SearchEnginePool,
    _episode_outcome,
    _group_tactical_probs,
    _score_and_greedy,
    _softmax,
    check_public_obs,
    derive_world_seeds,
    is_final_boss_fight,
    obs_equal,
    potion_count,
    room_kind_name,
    root_combat_meta,
    to_public_position,
)
from .entity_student import EntityStudent
from .local_core import TOLERANCE, decide_band, is_boss_combat, score_positions
from .stall_guard import CombatStallGuard
from .value_net import EntityValueNet, state_only_from_obs


# DecisionKind integer codes from Sts2Headless/Engine/Decision.cs (Format-28 header[1]).
KIND_NAMES = {
    0: "Stuck",
    1: "Combat",
    2: "CardSelect",
    3: "CardReward",
    4: "Bundle",
    5: "Rewards",
    6: "Event",
    7: "RestSite",
    8: "Shop",
    9: "Treasure",
    10: "Minigame",
    11: "Map",
    12: "GameOver",
}

DECK_OOC_KINDS = (2, 3, 4, 7, 8, 9)           # CardSelect, CardReward, Bundle, RestSite, Shop, Treasure
ALL_OOC_KINDS = (2, 3, 4, 6, 7, 8, 9, 11)     # + Event, Map
NOSHOP_OOC_KINDS = (2, 3, 4, 6, 7, 9, 11)     # Excludes Shop (avoids Shop vs Map cross-screen V offset)
SUBSCREEN_KINDS = (2, 3, 4, 5, 9)             # Sub-screens that immediately resolve an OOC choice


@dataclass(frozen=True)
class ValueMpcConfig:
    """Unified configuration for strictly-NoSL Value-Guided Stochastic MPC."""

    # --- Out-of-Combat Value Lookahead ---
    ooc_enabled: bool = True
    ooc_acts: tuple[int, ...] = (1, 2, 3)
    ooc_kinds: tuple[int, ...] = DECK_OOC_KINDS
    ooc_stochastic_kinds: tuple[int, ...] = (6, 11)  # Event / Map use more branch worlds
    ooc_max_prob: float = 0.88
    ooc_max_gap: float = 0.35
    ooc_top_k: int = 4
    ooc_min_cand_prob: float = 0.08
    ooc_worlds: int = 1                # Deterministic deck/shop/rest transitions need only 1 branch
    ooc_stochastic_worlds: int = 4     # Stochastic Event/Map transitions average over 4 branches
    ooc_resolve_steps: int = 2         # Max greedy sub-screen steps (e.g. Smith -> CardSelect -> done)
    ooc_min_gain: float = 0.020        # Min calibrated P(win_run) gain (+2.0 pp) to override greedy
    ooc_z_gate: float = 1.25           # Paired t-stat gate when worlds >= 3
    ooc_strong_gain: float = 0.060     # Strong gain bypassing z-gate
    ooc_prior_weight: float = 0.005    # Gentle log-prior tie-breaker favoring policy on equal V

    # --- Value-Guided Multi-World Combat MPC ---
    combat_enabled: bool = True
    combat_rooms: tuple[str, ...] = ("elite", "boss")
    combat_acts: tuple[int, ...] = (1, 2, 3)
    combat_max_prob: float = 0.85
    combat_max_gap: float = 0.22
    combat_top_k: int = 3
    combat_min_cand_prob: float = 0.12
    combat_worlds: int = 6
    combat_scout_worlds: int = 2       # 2-world greedy scout before expanding alternatives
    combat_scout_v_drop: float = 0.035 # Escalate if greedy scout V drops >= 3.5 pp below root V
    combat_scout_hp_loss_frac: float = 0.20
    combat_scout_on_potion: bool = True
    combat_max_rollout_steps: int = 40 # Truncated rollout evaluated smoothly by V_phi(o_horizon)!
    combat_horizon_wc_weight: float = 0.0  # Optional weight on V_phi[1] (win_combat, AUROC 0.92-0.94) at combat horizon
    combat_min_gain: float = 0.025     # Min calibrated P(win_run) gain (+2.5 pp)
    combat_z_gate: float = 1.25
    combat_rescue_min_gain: float = 0.030
    combat_rescue_z_gate: float = 1.00
    combat_strong_gain: float = 0.080
    combat_prior_weight: float = 0.004

    # --- Shared safety & RNG ---
    auto_single_cap: int = 16
    max_searches_per_combat: int = 60
    seed_base: int = 20271001


def _shortlist_mpc(
    obs,
    logits: np.ndarray,
    greedy_action: int,
    *,
    max_prob: float,
    max_gap: float,
    top_k: int,
    min_cand_prob: float,
) -> tuple[list[int], dict[int, float]]:
    """Return `(shortlisted_actions, action_log_priors)` with `greedy_action` first."""
    n = int(obs.num_actions)
    row = logits[:n]
    probs = _softmax(row)
    log_priors = {a: float(math.log(max(float(probs[a]), 1e-8))) for a in range(n)}
    if n < 2:
        return [greedy_action], log_priors
    g_prob, others = _group_tactical_probs(obs, probs, greedy_action)
    if not others:
        return [greedy_action], log_priors
    gap = g_prob - others[0][0]
    if g_prob >= max_prob or gap >= max_gap:
        return [greedy_action], log_priors
    cands = [greedy_action]
    for gp, rep_a in others:
        if len(cands) >= top_k:
            break
        if len(cands) < 2 or gp >= min_cand_prob:
            cands.append(int(rep_a))
    return cands, log_priors


def needs_mpc_boundary_rescore(obs, logits: np.ndarray, greedy_action: int, cfg: ValueMpcConfig, margin: float = 1e-3) -> bool:
    n = int(obs.num_actions)
    if n < 2:
        return False
    if obs.in_combat:
        if not cfg.combat_enabled:
            return False
        max_p, max_g, top_k, min_cp = cfg.combat_max_prob, cfg.combat_max_gap, cfg.combat_top_k, cfg.combat_min_cand_prob
    else:
        if not cfg.ooc_enabled or int(obs.header[1]) not in cfg.ooc_kinds:
            return False
        max_p, max_g, top_k, min_cp = cfg.ooc_max_prob, cfg.ooc_max_gap, cfg.ooc_top_k, cfg.ooc_min_cand_prob
    probs = _softmax(logits[:n])
    g_prob, others = _group_tactical_probs(obs, probs, greedy_action)
    if not others:
        return False
    gap = g_prob - others[0][0]
    if abs(g_prob - max_p) < margin or abs(gap - max_g) < margin:
        return True
    if g_prob < max_p + margin and gap < max_g + margin:
        if any(abs(gp - min_cp) < margin for gp, _ in others[1:]):
            return True
        k_other = top_k - 1
        if len(others) > k_other and k_other >= 1 and abs(others[k_other - 1][0] - others[k_other][0]) < margin:
            return True
    return False


def should_trigger_mpc(obs, logits: np.ndarray, greedy_action: int, cfg: ValueMpcConfig) -> tuple[str | None, list[int], dict[int, float]]:
    """Return `(domain, shortlisted_cands, log_priors)` where domain is `'combat'`, `'ooc'`, or `None`."""
    if obs.num_actions < 2:
        return None, [greedy_action], {}
    if obs.in_combat:
        if not cfg.combat_enabled:
            return None, [greedy_action], {}
        if (int(obs.act) + 1) not in cfg.combat_acts or room_kind_name(obs) not in cfg.combat_rooms:
            return None, [greedy_action], {}
        cands, lp = _shortlist_mpc(
            obs, logits, greedy_action,
            max_prob=cfg.combat_max_prob,
            max_gap=cfg.combat_max_gap,
            top_k=cfg.combat_top_k,
            min_cand_prob=cfg.combat_min_cand_prob,
        )
        return ("combat", cands, lp) if len(cands) > 1 else (None, cands, lp)

    if not cfg.ooc_enabled or int(obs.header[1]) not in cfg.ooc_kinds or (int(obs.act) + 1) not in cfg.ooc_acts:
        return None, [greedy_action], {}
    cands, lp = _shortlist_mpc(
        obs, logits, greedy_action,
        max_prob=cfg.ooc_max_prob,
        max_gap=cfg.ooc_max_gap,
        top_k=cfg.ooc_top_k,
        min_cand_prob=cfg.ooc_min_cand_prob,
    )
    return ("ooc", cands, lp) if len(cands) > 1 else (None, cands, lp)


def evaluate_value_leaf(
    obs,
    v_probs_row: np.ndarray | None,
    root_meta: dict,
    *,
    domain: str,
    errored: bool = False,
    horizon_wc_weight: float = 0.0,
) -> tuple[float, int]:
    """Score a terminal, combat-exit, combat-horizon, or OOC leaf in `[0, 1]` `P(win_run)` units.

    Returns `(score, flag)`:
      - `flag =  1`: confirmed victory / clean combat win / clean OOC state
      - `flag =  0`: confirmed run death
      - `flag = -1`: unfinished combat horizon or errored rollout
    """
    if errored or obs is None or obs.stuck:
        return 0.0, -1
    if obs.done:
        return (1.0, 1) if obs.victory else (0.0, 0)
    if domain == "combat":
        left_combat = (
            (not obs.in_combat)
            or int(obs.floor) != root_meta["floor"]
            or int(obs.act) != root_meta["act"]
        )
        if left_combat:
            if root_meta["final_boss"]:
                return 1.0, 1
            p_win = float(v_probs_row[0]) if v_probs_row is not None else 0.5
            return max(0.0, min(1.0, p_win)), 1
        # Unfinished combat horizon -> smooth calibrated V_phi(o_horizon)!
        if v_probs_row is not None:
            p_run = float(v_probs_row[0])
            p_cmb = float(v_probs_row[1])
            p_win = (1.0 - horizon_wc_weight) * p_run + horizon_wc_weight * (p_run * p_cmb)
        else:
            p_win = 0.5
        return max(0.0, min(1.0, p_win)), -1

    # Out-of-combat resolved state.
    p_win = float(v_probs_row[0]) if v_probs_row is not None else 0.5
    return max(0.0, min(1.0, p_win)), 1


def is_combat_scout_risky(
    obs,
    leaf_val: float,
    win_flag: int,
    root_v: float,
    root_meta: dict,
    cfg: ValueMpcConfig,
) -> bool:
    if win_flag == 0 or obs is None:
        return True
    if root_v - leaf_val >= cfg.combat_scout_v_drop:
        return True
    if win_flag == -1:
        # Horizon reached still inside fight: escalate if HP dropped noticeably or value dipped.
        hp_loss_frac = float(root_meta["hp"] - int(obs.hp)) / root_meta["max_hp"]
        return hp_loss_frac >= cfg.combat_scout_hp_loss_frac or (root_v - leaf_val >= 0.015)
    # Won combat: check HP loss / potion consumption (ignored on final boss).
    if root_meta["final_boss"]:
        return int(obs.hp) < 15
    hp_loss_frac = float(root_meta["hp"] - int(obs.hp)) / root_meta["max_hp"]
    if hp_loss_frac >= cfg.combat_scout_hp_loss_frac:
        return True
    if cfg.combat_scout_on_potion and potion_count(obs) < root_meta["potions"]:
        return True
    return False


def choose_from_value_rollouts(
    candidates: list[int],
    scores_by_cand: dict[int, list[float]],
    flags_by_cand: dict[int, list[int]],
    log_priors: dict[int, float],
    *,
    domain: str,
    cfg: ValueMpcConfig,
) -> tuple[int, dict]:
    """Conservative paired CRN choice rule in calibrated `[0, 1]` `P(win_run)` units."""
    base_cand = candidates[0]
    base_scores = np.asarray(scores_by_cand[base_cand], dtype=np.float64)
    base_flags = np.asarray(flags_by_cand[base_cand], dtype=np.int32)
    w_count = len(base_scores)
    base_losses = int((base_flags == 0).sum())
    base_lp = log_priors.get(base_cand, 0.0)

    min_gain = cfg.combat_min_gain if domain == "combat" else cfg.ooc_min_gain
    z_gate = cfg.combat_z_gate if domain == "combat" else cfg.ooc_z_gate
    strong_gain = cfg.combat_strong_gain if domain == "combat" else cfg.ooc_strong_gain
    prior_w = cfg.combat_prior_weight if domain == "combat" else cfg.ooc_prior_weight

    best_cand = base_cand
    best_eff_gain = 0.0
    best_stat = dict(
        base=base_cand,
        chosen=base_cand,
        overridden=False,
        mean_diff=0.0,
        eff_gain=0.0,
        t_stat=0.0,
        base_mean=float(base_scores.mean()) if w_count else 0.0,
        best_mean=float(base_scores.mean()) if w_count else 0.0,
        base_losses=base_losses,
        best_losses=base_losses,
    )
    if w_count == 0 or len(candidates) < 2:
        return base_cand, best_stat

    for cand in candidates[1:]:
        s = np.asarray(scores_by_cand[cand], dtype=np.float64)
        f = np.asarray(flags_by_cand[cand], dtype=np.int32)
        if len(s) != w_count:
            continue
        cand_losses = int((f == 0).sum())
        # Strict safety: never override into strictly more confirmed deaths.
        if cand_losses > base_losses:
            continue
        diffs = s - base_scores
        mean_d = float(diffs.mean())
        prior_adj = prior_w * (log_priors.get(cand, base_lp) - base_lp)
        eff_gain = mean_d + prior_adj
        if eff_gain <= best_eff_gain:
            continue

        std_d = float(diffs.std(ddof=1)) if w_count > 1 else 0.0
        se_d = std_d / math.sqrt(w_count) if w_count > 1 else 0.0
        t_stat = (mean_d / se_d) if se_d > 1e-12 else (math.inf if mean_d > 0 else 0.0)

        is_rescue = (domain == "combat") and (cand_losses < base_losses)
        if is_rescue:
            if eff_gain < cfg.combat_rescue_min_gain:
                continue
            saved = base_losses - cand_losses
            if w_count >= 3 and saved < 2 and t_stat < cfg.combat_rescue_z_gate and mean_d < strong_gain:
                continue
        else:
            if eff_gain < min_gain:
                continue
            if w_count >= 3 and t_stat < z_gate and mean_d < strong_gain:
                continue

        best_eff_gain = eff_gain
        best_cand = cand
        best_stat = dict(
            base=base_cand,
            chosen=cand,
            overridden=True,
            mean_diff=mean_d,
            eff_gain=eff_gain,
            t_stat=float(t_stat) if math.isfinite(t_stat) else 999.0,
            base_mean=float(base_scores.mean()),
            best_mean=float(s.mean()),
            base_losses=base_losses,
            best_losses=cand_losses,
        )

    return best_cand, best_stat


@torch.inference_mode()
def play_games_with_value_mpc(
    pool: SearchEnginePool,
    seeds: list[str],
    policy: EntityStudent,
    value_net: EntityValueNet | None,
    *,
    ascension: int = 10,
    cfg: ValueMpcConfig | None = None,
    tolerance: float = TOLERANCE,
    heartbeat_s: float = 0.0,
    heartbeat_tag: str = "",
) -> list[dict]:
    """Run full games with interleaved strictly-NoSL Value-Guided Stochastic MPC.

    Shares batched GPU policy and value calls across all active lanes per tick, uses
    per-episode deterministic world seeds + boundary re-scoring for 100% batch-order
    invariance, and asserts bit-exact root restoration on every snapshot.
    """
    cfg = cfg or ValueMpcConfig(ooc_enabled=False, combat_enabled=False)
    any_mpc = bool(cfg.ooc_enabled or cfg.combat_enabled)
    if any_mpc and value_net is None:
        raise ValueError("EntityValueNet is required when Value MPC is enabled")
    device = next(policy.parameters()).device
    v_device = next(value_net.parameters()).device if value_net is not None else device

    n_total = len(seeds)
    if n_total == 0:
        return []
    n_lanes = min(len(pool.envs), n_total)
    results: list[dict | None] = [None] * n_total
    next_seed_idx = 0

    def _make_reset_cmd(seed: str) -> dict:
        return {
            "op": "reset",
            "mode": "run",
            "character": "IRONCLAD",
            "ascension": int(ascension),
            "seed": seed,
            "obs_format": 28,
            "privileged": False,
            "oracle": False,
            "future_content": False,
            "route_summary": True,
        }

    def _new_ep(s_idx: int) -> dict:
        return dict(
            seed_idx=s_idx,
            seed=seeds[s_idx],
            decisions=0,
            act_reached=0,
            floor_reached=0,
            boss_entries=[False, False, False],
            last_room=0,
            tape=[],
            telemetry=dict(
                ooc_searches=0,
                ooc_overrides=0,
                ooc_rollouts=0,
                ooc_steps=0,
                ooc_ms=0.0,
                combat_searches=0,
                combat_escalations=0,
                combat_overrides=0,
                combat_rollouts=0,
                combat_steps=0,
                combat_ms=0.0,
                overrides_by_kind=Counter(),
            ),
            combat_search_counts=Counter(),
            state="NORMAL",
            ctx=None,
        )

    lane_ep: list[dict] = []
    commands: dict[int, dict] = {}
    for i in range(n_lanes):
        ep = _new_ep(next_seed_idx)
        next_seed_idx += 1
        lane_ep.append(ep)
        commands[i] = _make_reset_cmd(ep["seed"])

    def _start_next_rollout(ctx: dict) -> dict:
        w_idx, cand = ctx["queue"].pop(0)
        ctx["current_cand"] = cand
        ctx["steps_done"] = 0
        ctx["rollouts"] += 1
        if ctx["domain"] == "combat":
            ctx["sim_guard"] = CombatStallGuard(SIM_GUARD_CFG)
            return {
                "op": "restore",
                "slot": 0,
                "reseed": ctx["world_seeds"][w_idx],
                "first": int(cand),
                "keep_top": True,
                "rewards": True,
                "auto_single": int(cfg.auto_single_cap),
            }
        # Out-of-combat fair future reset via `branch`!
        return {
            "op": "restore",
            "slot": 0,
            "branch": ctx["world_seeds"][w_idx],
            "first": int(cand),
            "auto_single": int(cfg.auto_single_cap),
        }

    def _finish_ep(lane_idx: int, status: str, reason: str | None) -> None:
        nonlocal next_seed_idx, done_count
        ep = lane_ep[lane_idx]
        tel = dict(ep["telemetry"])
        tel["overrides_by_kind"] = dict(sorted(tel["overrides_by_kind"].items()))
        results[ep["seed_idx"]] = dict(
            run=dict(
                seed=ep["seed"],
                outcome=status,
                reason=reason,
                act=ep["act_reached"],
                floor=ep["floor_reached"],
                decisions=ep["decisions"],
            ),
            tape=ep["tape"],
            boss_entries=ep["boss_entries"],
            last_room=ep["last_room"],
            telemetry=tel,
        )
        done_count += 1
        if status == "engine_failed":
            pool.replace(lane_idx)
        if next_seed_idx < n_total:
            nep = _new_ep(next_seed_idx)
            next_seed_idx += 1
            lane_ep[lane_idx] = nep
            next_commands[lane_idx] = _make_reset_cmd(nep["seed"])

    t_start = time.perf_counter()
    last_hb = t_start
    done_count = 0

    while commands:
        replies = pool.call(commands)
        next_commands: dict[int, dict] = {}

        need_policy_normal: list[tuple[int, object]] = []
        need_policy_rollout: list[tuple[int, object]] = []
        need_value_leaves: list[tuple[int, object | None, bool]] = []  # (lane, obs, errored)
        need_root_value: list[tuple[int, object]] = []

        for i, (obs, err) in replies.items():
            ep = lane_ep[i]
            st = ep["state"]

            if st == "NORMAL":
                if obs is not None:
                    ep["act_reached"] = max(ep["act_reached"], int(obs.act))
                    ep["floor_reached"] = max(ep["floor_reached"], int(obs.floor))
                status, reason = _episode_outcome(obs, err, ep["decisions"], 6000)
                if ep["decisions"] == 0 and status is not None:
                    status, reason = "engine_failed", reason or "invalid reset"
                if status is not None:
                    _finish_ep(i, status, reason)
                    continue
                check_public_obs(obs, allow_auto_steps=False)
                ep["last_room"] = int(round(float(obs.tok_feats[0, 14]))) if obs.in_combat else 0
                if is_boss_combat(obs) and 0 <= int(obs.act) < 3:
                    ep["boss_entries"][int(obs.act)] = True
                if obs.num_actions == 1:
                    ep["tape"].append(0)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": 0}
                else:
                    need_policy_normal.append((i, obs))

            elif st == "WAIT_SNAP":
                ctx = ep["ctx"]
                if err is not None:
                    # Snapshot failed cleanly -> fall back to greedy action without crashing run.
                    act = ctx["candidates"][0]
                    ep["state"] = "NORMAL"
                    ep["ctx"] = None
                    ep["tape"].append(act)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": act}
                else:
                    ep["state"] = "ROLLOUT"
                    next_commands[i] = _start_next_rollout(ctx)

            elif st == "ROLLOUT":
                ctx = ep["ctx"]
                dom = ctx["domain"]
                auto_n = int((obs.extra or {}).get("auto_steps", 0)) if (err is None and obs is not None) else 0
                ctx["rollout_steps"] += 1
                ctx["steps_done"] += 1 + auto_n

                if dom == "combat":
                    rm = ctx["root_meta"]
                    done_roll = (
                        err is not None
                        or obs is None
                        or obs.stuck
                        or obs.done
                        or (not obs.in_combat)
                        or int(obs.floor) != rm["floor"]
                        or int(obs.act) != rm["act"]
                        or ctx["steps_done"] >= cfg.combat_max_rollout_steps
                    )
                else:
                    # Out-of-combat: stop immediately once resolved to a clean non-subscreen state,
                    # entered combat, finished run, or reached `ooc_resolve_steps`.
                    kind_now = int(obs.header[1]) if (err is None and obs is not None and not obs.done and not obs.stuck) else -1
                    need_resolve = (
                        err is None
                        and obs is not None
                        and not obs.done
                        and not obs.stuck
                        and not obs.in_combat
                        and kind_now in SUBSCREEN_KINDS
                        and kind_now != ctx["root_kind"]
                        and ctx["ooc_hops"] < cfg.ooc_resolve_steps
                    )
                    done_roll = not need_resolve

                if done_roll:
                    need_value_leaves.append((i, obs, err is not None))
                else:
                    check_public_obs(obs, allow_auto_steps=True)
                    if dom == "combat":
                        ctx["sim_guard"].observe(obs)
                        if obs.num_actions == 1:
                            ctx["sim_guard"].record_action(obs, 0, raw_choice=0, trigger=None)
                            next_commands[i] = {"op": "step", "action": 0, "auto_single": int(cfg.auto_single_cap)}
                        else:
                            need_policy_rollout.append((i, obs))
                    else:
                        ctx["ooc_hops"] += 1
                        if obs.num_actions == 1:
                            next_commands[i] = {"op": "step", "action": 0, "auto_single": int(cfg.auto_single_cap)}
                        else:
                            need_policy_rollout.append((i, obs))

            elif st == "WAIT_RESTORE":
                ctx = ep["ctx"]
                if err is not None or obs is None or not obs_equal(obs, ctx["root_obs"]):
                    _finish_ep(i, "engine_failed", f"root restore mismatch: {err}")
                    continue
                ep["state"] = "WAIT_DROP"
                next_commands[i] = {"op": "drop", "slot": 0}

            elif st == "WAIT_DROP":
                ctx = ep["ctx"]
                act = ctx["chosen_action"]
                ep["state"] = "NORMAL"
                ep["ctx"] = None
                ep["tape"].append(act)
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": act}

        # 1. Batch-evaluate all completed rollout leaves with `value_net` in ONE GPU call!
        if need_value_leaves:
            to_eval_idx = []
            to_eval_states = []
            for idx_l, (lane_i, obs_l, errored_l) in enumerate(need_value_leaves):
                ctx = lane_ep[lane_i]["ctx"]
                if (not errored_l) and obs_l is not None and (not obs_l.done) and (not obs_l.stuck):
                    # Skip value call on final-boss combat win (exact 1.0).
                    if ctx["domain"] == "combat" and ctx["root_meta"]["final_boss"] and (
                        (not obs_l.in_combat)
                        or int(obs_l.floor) != ctx["root_meta"]["floor"]
                        or int(obs_l.act) != ctx["root_meta"]["act"]
                    ):
                        continue
                    to_eval_idx.append(idx_l)
                    to_eval_states.append(state_only_from_obs(obs_l, allow_auto_steps=True))

            v_map: dict[int, np.ndarray] = {}
            if to_eval_states:
                probs_mat = value_net.predict_probs(to_eval_states, v_device)
                for k_pos, idx_l in enumerate(to_eval_idx):
                    v_map[idx_l] = probs_mat[k_pos]

            for idx_l, (lane_i, obs_l, errored_l) in enumerate(need_value_leaves):
                ep = lane_ep[lane_i]
                ctx = ep["ctx"]
                dom = ctx["domain"]
                val, flag = evaluate_value_leaf(
                    obs_l,
                    v_map.get(idx_l),
                    ctx["root_meta"],
                    domain=dom,
                    errored=errored_l,
                    horizon_wc_weight=cfg.combat_horizon_wc_weight,
                )
                cand = ctx["current_cand"]
                ctx["scores"][cand].append(val)
                ctx["flags"][cand].append(flag)
                ctx["ooc_hops"] = 0

                # Stage-1 combat scout check: escalate to alternatives if any scout world looks risky.
                if dom == "combat" and ctx["phase"] == "scout":
                    if is_combat_scout_risky(obs_l, val, flag, ctx["root_v"], ctx["root_meta"], cfg):
                        ctx["scout_risky"] = True
                    if not ctx["queue"]:
                        if ctx["scout_risky"]:
                            ctx["phase"] = "expand"
                            ep["telemetry"]["combat_escalations"] += 1
                            # Re-use already computed scout worlds for greedy; run alternatives on 0..W-1
                            # and remaining worlds scout_w..W-1 for greedy.
                            sw = ctx["scout_w"]
                            for w_idx in range(sw):
                                for c in ctx["candidates"][1:]:
                                    ctx["queue"].append((w_idx, c))
                            for w_idx in range(sw, ctx["worlds"]):
                                for c in ctx["candidates"]:
                                    ctx["queue"].append((w_idx, c))

                if ctx["queue"]:
                    next_commands[lane_i] = _start_next_rollout(ctx)
                else:
                    elapsed_ms = (time.perf_counter() - ctx["t0"]) * 1000.0
                    if dom == "combat" and ctx["phase"] == "scout":
                        chosen = ctx["candidates"][0]
                        overridden = False
                    else:
                        chosen, stat = choose_from_value_rollouts(
                            ctx["candidates"],
                            ctx["scores"],
                            ctx["flags"],
                            ctx["log_priors"],
                            domain=dom,
                            cfg=cfg,
                        )
                        overridden = bool(stat["overridden"])
                    ctx["chosen_action"] = chosen
                    tel = ep["telemetry"]
                    if dom == "combat":
                        tel["combat_rollouts"] += ctx["rollouts"]
                        tel["combat_steps"] += ctx["rollout_steps"]
                        tel["combat_ms"] += elapsed_ms
                        if overridden:
                            tel["combat_overrides"] += 1
                            tel["overrides_by_kind"][f"combat_{ctx['room_name']}"] += 1
                    else:
                        tel["ooc_rollouts"] += ctx["rollouts"]
                        tel["ooc_steps"] += ctx["rollout_steps"]
                        tel["ooc_ms"] += elapsed_ms
                        if overridden:
                            tel["ooc_overrides"] += 1
                            tel["overrides_by_kind"][KIND_NAMES.get(ctx["root_kind"], f"kind_{ctx['root_kind']}")] += 1
                    ep["state"] = "WAIT_RESTORE"
                    next_commands[lane_i] = {"op": "restore", "slot": 0}

        # 2. Shared batched GPU policy call across all NORMAL + ROLLOUT lanes!
        if need_policy_normal or need_policy_rollout:
            all_items = [(i, obs, False) for i, obs in need_policy_normal] + [
                (i, obs, True) for i, obs in need_policy_rollout
            ]
            positions = [to_public_position(obs, allow_auto_steps=is_r) for _i, obs, is_r in all_items]
            logits_mat, raw_choices = _score_and_greedy(policy, positions, tolerance)

            for b_idx, (lane_i, obs, is_roll) in enumerate(all_items):
                ep = lane_ep[lane_i]
                n_act = int(obs.num_actions)
                row = logits_mat[b_idx, :n_act]
                greedy_a = int(raw_choices[b_idx])

                if not is_roll:
                    if any_mpc and needs_mpc_boundary_rescore(obs, row, greedy_a, cfg):
                        one = score_positions(policy, [positions[b_idx]], device)[0, :n_act]
                        row = one
                        greedy_a = int(decide_band(one[None, :], tolerance)[0][0])

                    dom, cands, log_priors = should_trigger_mpc(obs, row, greedy_a, cfg)
                    if dom == "combat":
                        c_key = (int(obs.act), int(obs.floor))
                        if ep["combat_search_counts"][c_key] >= cfg.max_searches_per_combat:
                            dom = None
                        else:
                            ep["combat_search_counts"][c_key] += 1

                    if dom is None:
                        ep["tape"].append(greedy_a)
                        ep["decisions"] += 1
                        next_commands[lane_i] = {"op": "step", "action": greedy_a}
                    else:
                        tel = ep["telemetry"]
                        if dom == "combat":
                            s_idx = tel["combat_searches"]
                            tel["combat_searches"] += 1
                            worlds = int(cfg.combat_worlds)
                            scout_w = min(int(cfg.combat_scout_worlds), worlds)
                            queue = (
                                [(w, cands[0]) for w in range(scout_w)]
                                if scout_w > 0
                                else [(w, c) for w in range(worlds) for c in cands]
                            )
                            phase = "scout" if scout_w > 0 else "expand"
                            rm = root_combat_meta(obs)
                            room_nm = room_kind_name(obs)
                        else:
                            s_idx = 100_000 + tel["ooc_searches"]
                            tel["ooc_searches"] += 1
                            r_kind = int(obs.header[1])
                            worlds = int(cfg.ooc_stochastic_worlds if r_kind in cfg.ooc_stochastic_kinds else cfg.ooc_worlds)
                            scout_w = 0
                            queue = [(w, c) for w in range(worlds) for c in cands]
                            phase = "expand"
                            rm = dict(floor=int(obs.floor), act=int(obs.act), final_boss=False)
                            room_nm = "noncombat"

                        ep["ctx"] = dict(
                            domain=dom,
                            root_obs=obs,
                            root_kind=int(obs.header[1]),
                            room_name=room_nm,
                            root_meta=rm,
                            root_v=0.5,
                            candidates=cands,
                            log_priors=log_priors,
                            world_seeds=derive_world_seeds(cfg.seed_base, s_idx, ep["decisions"], worlds),
                            worlds=worlds,
                            scout_w=scout_w,
                            phase=phase,
                            scout_risky=False,
                            queue=queue,
                            scores={c: [] for c in cands},
                            flags={c: [] for c in cands},
                            rollouts=0,
                            rollout_steps=0,
                            ooc_hops=0,
                            t0=time.perf_counter(),
                        )
                        if dom == "combat" and phase == "scout":
                            need_root_value.append((lane_i, obs))
                        ep["state"] = "WAIT_SNAP"
                        next_commands[lane_i] = {"op": "snapshot", "slot": 0}
                else:
                    ctx = ep["ctx"]
                    if ctx["domain"] == "combat":
                        adj, mode = ctx["sim_guard"].filter_scores(obs, row)
                        if mode is not None:
                            one = score_positions(policy, [positions[b_idx]], device)[0, :n_act]
                            adj_one, _ = ctx["sim_guard"].filter_scores(obs, one)
                            act = int(decide_band(adj_one[None, :], tolerance)[0][0])
                        else:
                            act = greedy_a
                        ctx["sim_guard"].record_action(obs, act, raw_choice=greedy_a, trigger=mode)
                        next_commands[lane_i] = {"op": "step", "action": act, "auto_single": int(cfg.auto_single_cap)}
                    else:
                        next_commands[lane_i] = {"op": "step", "action": greedy_a, "auto_single": int(cfg.auto_single_cap)}

        # Batch-score root V_phi(o_root) for combat scout risk gates.
        if need_root_value:
            r_states = [state_only_from_obs(o) for _i, o in need_root_value]
            rv_mat = value_net.predict_probs(r_states, v_device)
            for idx_r, (lane_i, _o) in enumerate(need_root_value):
                lane_ep[lane_i]["ctx"]["root_v"] = float(rv_mat[idx_r, 0])

        commands = next_commands
        if heartbeat_s > 0 and (time.perf_counter() - last_hb) >= heartbeat_s:
            last_hb = time.perf_counter()
            print(f"[hb {heartbeat_tag}] done={done_count}/{n_total} elapsed={last_hb - t_start:.0f}s", flush=True)

    return [r for r in results if r is not None]
