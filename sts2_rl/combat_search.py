"""Strictly NoSL bounded online combat search for RQ2 (frozen-weight comparison).

Uses the exact same frozen `EntityStudent` policy weights as pure-policy inference.
At uncertainty-triggered combat states:
  1. Captures an in-memory engine snapshot (`slot=0`) without mutating real state.
  2. Shortlists top-K legal candidates under the frozen policy softmax distribution.
  3. Runs Common-Random-Numbers (CRN) determinized rollouts across `W` worlds via
     `restore(0, reseed=s_w, first=a, keep_top=True, rewards=True, auto_single=True)`,
     rolling forward with the same frozen policy up to combat end or step horizon.
     World seeds `s_w` depend ONLY on fixed `seed_base` and public episode counters
     (never on the real game seed or sibling lanes in the batch).
  4. Restores the untouched root (`restore(0)` with bit-exact equality assertion +
     `drop(0)`) and overrides greedy only when paired CRN rollouts clear a conservative
     decision threshold.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .entity_student import EntityStudent, PublicPosition, public_position
from .local_core import (
    TOLERANCE,
    UPSTREAM,
    decide_band,
    is_boss_combat,
    score_positions,
)
from .stall_guard import CombatStallGuard, GuardConfig


TOKEN_CREATURE = 2
TOKEN_POTION = 6
ZONE_ENEMY = 2
ROOM_NAMES = {1: "normal", 2: "elite", 3: "boss"}
SIM_GUARD_CFG = GuardConfig(same_turn_limit=12, same_turn_force_end_limit=24, stagnant_turn_limit=8)


@dataclass(frozen=True)
class SearchConfig:
    """Explicit RQ2 trigger, two-stage scout/expand budget, and leaf-evaluation configuration."""

    enabled: bool = True
    rooms: tuple[str, ...] = ("elite", "boss")
    acts: tuple[int, ...] = (1, 2, 3)  # 1-indexed acts
    max_prob_threshold: float = 0.85   # Trigger only when greedy tactical-group prob < tau
    max_prob_gap: float = 0.25         # Trigger only when (p_greedy_group - p_best_alt_group) < gap
    top_k: int = 3                     # Max shortlisted distinct tactical candidates (greedy first)
    min_cand_prob: float = 0.10        # Min group softmax prob for 3rd+ distinct candidates
    worlds: int = 8                    # Determinized CRN worlds per candidate in full evaluation
    scout_worlds: int = 0              # If >0, run greedy-only risk scout before expanding alternatives
    scout_hp_loss_frac: float = 0.20   # Escalate scout if greedy loses >= frac of max_hp
    scout_exit_hp_frac: float = 0.45   # Escalate scout if greedy exits below frac of max_hp
    scout_final_low_hp: int = 18       # Escalate scout on final boss if winning HP < threshold
    scout_on_potion_use: bool = True   # Escalate scout if greedy consumes a potion in non-final fight
    max_rollout_steps: int = 120       # Max combat decisions (incl. auto_steps) per rollout
    auto_single_cap: int = 16          # Cap C# auto_single steps per IPC call to prevent 100k-step hangs
    max_searches_per_combat: int = 80  # Safety cap preventing a stalled combat from burning unbounded rollouts
    min_gain: float = 0.08             # Min paired value gain to override greedy on equal survival
    z_gate: float = 1.50               # Paired t-stat floor on equal survival
    rescue_min_gain: float = 0.12      # Min paired value gain when candidate reduces confirmed deaths
    rescue_z_gate: float = 1.15        # Paired t-stat floor for 1-world survival rescue
    strong_gain: float = 0.30          # Large gain bypassing t-stat floor
    w_hp: float = 0.45                 # Weight on exit HP fraction in non-final fights
    w_low_hp: float = 0.40             # Extra penalty below 35% HP in non-final fights
    w_potion: float = 0.08             # Value per potion preserved in non-final fights
    seed_base: int = 20270301          # Independent search RNG base (never uses real game seed)


def check_public_obs(obs, *, allow_auto_steps: bool = False) -> None:
    extra = obs.extra
    bad_extra = False
    if extra is not None:
        if not allow_auto_steps:
            bad_extra = bool(extra)
        else:
            bad_extra = bool(set(extra.keys()) - {"auto_steps"}) or (
                "auto_steps" in extra and not isinstance(extra["auto_steps"], (int, np.integer))
            )
    if (
        int(obs.header[0]) != 28
        or obs.num_actions <= 0
        or obs.done
        or obs.stuck
        or bad_extra
        or np.any(obs.tok_priv)
        or np.isin(obs.tok_ints[:, 0], (17, 20)).any()
    ):
        raise ValueError("Nonpublic or invalid observation encountered during search")


def to_public_position(obs, *, allow_auto_steps: bool = True) -> PublicPosition:
    """Convert a strictly public rollout obs (allowing only `extra={'auto_steps': int}`) to PublicPosition.

    Leaves frozen `sts2_rl/entity_student.py` completely unmodified while preserving
    all NoSL public-observation invariants.
    """
    check_public_obs(obs, allow_auto_steps=allow_auto_steps)
    fields = [
        torch.from_numpy(np.array(getattr(obs, field), copy=True))
        for field in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")
    ]
    return PublicPosition(*fields)


def obs_equal(a, b) -> bool:
    return all(
        np.array_equal(getattr(a, k), getattr(b, k))
        for k in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")
    )


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def derive_world_seeds(seed_base: int, search_idx: int, decision_idx: int, worlds: int) -> list[int]:
    """Derive deterministic, batch-order-invariant, game-seed-independent uint32 world seeds."""
    h0 = _splitmix64(int(seed_base) & 0xFFFFFFFFFFFFFFFF)
    h1 = _splitmix64(h0 ^ ((int(search_idx) + 1) * 0xD1B54A32D192ED03))
    h2 = _splitmix64(h1 ^ ((int(decision_idx) + 1) * 0x94D049BB133111EB))
    return [int(_splitmix64(h2 ^ (w + 1)) & 0xFFFFFFFF) for w in range(worlds)]


def room_kind_name(obs) -> str:
    if not obs.in_combat:
        return "noncombat"
    return ROOM_NAMES.get(int(round(float(obs.tok_feats[0, 14]))), "other")


def enemy_hp_total(obs) -> int:
    mask = (obs.tok_ints[:, 0] == TOKEN_CREATURE) & (obs.tok_ints[:, 2] == ZONE_ENEMY)
    if not mask.any():
        return 0
    return int(sum(max(0, int(round(float(v)))) for v in obs.tok_feats[mask, 0]))


def potion_count(obs) -> int:
    return int((obs.tok_ints[:, 0] == TOKEN_POTION).sum())


def is_final_boss_fight(obs) -> bool:
    """True only when winning this combat ends the entire run (Act 3 last boss).

    On A0 Act 3, header[25] (bosses left to defeat in this act) is 1.
    On A10 Act 3 Boss #1, header[25] is 2 (another boss follows, so HP & potions still matter);
    on A10 Act 3 Boss #2, header[25] is 1.
    """
    return bool(obs.in_combat) and int(obs.act) == 2 and is_boss_combat(obs) and int(obs.header[25]) <= 1


def root_combat_meta(obs) -> dict:
    return dict(
        hp=int(obs.hp),
        max_hp=max(1, int(obs.max_hp)),
        potions=potion_count(obs),
        enemy_hp=max(1, enemy_hp_total(obs)),
        final_boss=is_final_boss_fight(obs),
        floor=int(obs.floor),
        act=int(obs.act),
    )


def evaluate_rollout_leaf(obs, root_meta: dict, cfg: SearchConfig, *, errored: bool = False) -> tuple[float, int]:
    """Score a combat rollout terminal or horizon leaf using strictly public fields.

    Returns `(score, win_flag)` where `win_flag` is `1` for confirmed combat victory,
    `0` for confirmed defeat, and `-1` for unfinished/errored horizon leaf.
    """
    if errored or obs is None or obs.stuck:
        return 0.0, -1
    if obs.done:
        if obs.victory:
            return (1.0 if root_meta["final_boss"] else 1.0 + cfg.w_hp), 1
        return 0.0, 0
    # Left combat alive (combat won, transitioned to rewards/next floor).
    if not obs.in_combat or int(obs.floor) != root_meta["floor"] or int(obs.act) != root_meta["act"]:
        if root_meta["final_boss"]:
            return 1.0, 1
        hp_frac = max(0.0, min(1.0, float(obs.hp) / root_meta["max_hp"]))
        low_pen = cfg.w_low_hp * max(0.0, 0.35 - hp_frac)
        pot_delta = potion_count(obs) - root_meta["potions"]
        # Ensure any clean combat win stays strictly above unfinished horizon scores (>0.85).
        score = max(0.86, 1.0 + cfg.w_hp * hp_frac - low_pen + cfg.w_potion * pot_delta)
        return float(score), 1

    # Still inside the same combat at rollout horizon.
    hp_frac = max(0.0, min(1.0, float(obs.hp) / root_meta["max_hp"]))
    rem_enemy = enemy_hp_total(obs)
    dmg_frac = max(0.0, min(1.0, 1.0 - rem_enemy / root_meta["enemy_hp"]))
    pot_delta = potion_count(obs) - root_meta["potions"]
    if root_meta["final_boss"]:
        score = 0.10 + 0.38 * hp_frac + 0.37 * dmg_frac
    else:
        score = 0.10 + 0.40 * hp_frac + 0.32 * dmg_frac + 0.5 * cfg.w_potion * pot_delta
    return float(max(0.05, min(0.84, score))), -1


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def action_equiv_key(obs, idx: int) -> tuple:
    """Public equivalence key merging identical duplicate card/potion plays on the exact same target."""
    ci = obs.cand_ints[idx]
    ref_a = int(ci[1])
    ref_b = int(ci[2])
    n_tok = len(obs.tok_ints)
    if 0 <= ref_a < n_tok:
        src_key = (tuple(int(x) for x in obs.tok_ints[ref_a]), obs.tok_feats[ref_a].tobytes())
    else:
        src_key = None
    return (int(ci[0]), ref_b, int(ci[3]), int(ci[4]), obs.cand_feats[idx].tobytes(), src_key)


def _group_tactical_probs(
    obs,
    probs: np.ndarray,
    greedy_action: int,
) -> tuple[float, list[tuple[float, int]]]:
    """Aggregate softmax probability across publicly identical actions.

    Returns `(greedy_group_prob, sorted_other_groups)` where each entry in
    `sorted_other_groups` is `(group_prob, representative_action_idx)`.
    """
    if obs is None:
        g_prob = float(probs[greedy_action])
        others = [(float(probs[a]), int(a)) for a in range(len(probs)) if a != greedy_action]
        others.sort(key=lambda t: (-t[0], t[1]))
        return g_prob, others

    greedy_key = action_equiv_key(obs, greedy_action)
    group_prob: dict[tuple, float] = {}
    group_best: dict[tuple, tuple[float, int]] = {}
    for a in range(len(probs)):
        p = float(probs[a])
        key = action_equiv_key(obs, a)
        group_prob[key] = group_prob.get(key, 0.0) + p
        if key == greedy_key:
            group_best[key] = (p, greedy_action)
        else:
            prev = group_best.get(key)
            if prev is None or p > prev[0]:
                group_best[key] = (p, int(a))
    g_prob = float(group_prob[greedy_key])
    others = [
        (float(gp), int(group_best[k][1]))
        for k, gp in group_prob.items()
        if k != greedy_key
    ]
    others.sort(key=lambda t: (-t[0], t[1]))
    return g_prob, others


def needs_search_boundary_rescore(
    obs,
    logits: np.ndarray,
    greedy_action: int,
    cfg: SearchConfig,
    margin: float = 1e-3,
) -> bool:
    """Detect borderline trigger/shortlist probabilities so batch-1 re-scoring ensures batch invariance."""
    if len(logits) < 2:
        return False
    probs = _softmax(logits)
    g_prob, others = _group_tactical_probs(obs, probs, greedy_action)
    if not others:
        return False
    gap = g_prob - others[0][0]
    if abs(g_prob - cfg.max_prob_threshold) < margin or abs(gap - cfg.max_prob_gap) < margin:
        return True
    if g_prob < cfg.max_prob_threshold + margin and gap < cfg.max_prob_gap + margin:
        if any(abs(gp - cfg.min_cand_prob) < margin for gp, _ in others[1:]):
            return True
        k_other = cfg.top_k - 1
        if len(others) > k_other and k_other >= 1:
            if abs(others[k_other - 1][0] - others[k_other][0]) < margin:
                return True
    return False


def shortlist_candidates(
    logits: np.ndarray,
    greedy_action: int,
    cfg: SearchConfig,
    obs=None,
) -> tuple[list[int], float]:
    """Return `(candidates, greedy_group_prob)` with `greedy_action` always at index 0.

    When `obs` is supplied, publicly duplicate actions (e.g. two identical Strikes targeting
    the same enemy) are collapsed into a single tactical group before testing uncertainty
    and building the top-K shortlist.
    """
    probs = _softmax(logits)
    if len(logits) < 2:
        return [greedy_action], 1.0
    g_prob, others = _group_tactical_probs(obs, probs, greedy_action)
    if not others:
        return [greedy_action], g_prob
    gap = g_prob - others[0][0]
    if g_prob >= cfg.max_prob_threshold or gap >= cfg.max_prob_gap:
        return [greedy_action], g_prob

    cands = [greedy_action]
    for gp, rep_a in others:
        if len(cands) >= cfg.top_k:
            break
        if len(cands) < 2 or gp >= cfg.min_cand_prob:
            cands.append(int(rep_a))
    return cands, g_prob


def should_trigger_search(obs, logits: np.ndarray, greedy_action: int, cfg: SearchConfig) -> tuple[list[int], float]:
    if not cfg.enabled or not obs.in_combat or obs.num_actions < 2:
        return [greedy_action], 1.0
    if (int(obs.act) + 1) not in cfg.acts or room_kind_name(obs) not in cfg.rooms:
        return [greedy_action], 1.0
    return shortlist_candidates(logits[: int(obs.num_actions)], greedy_action, cfg, obs=obs)


def is_scout_outcome_risky(obs, root_meta: dict, win_flag: int, cfg: SearchConfig) -> bool:
    """Decide whether a Stage-1 greedy scout rollout warrants expanding to Stage-2 CRN search."""
    if win_flag != 1 or obs is None:
        return True
    exit_hp = int(obs.hp)
    if root_meta["final_boss"]:
        return exit_hp < cfg.scout_final_low_hp
    max_hp = root_meta["max_hp"]
    hp_loss = root_meta["hp"] - exit_hp
    hp_loss_frac = float(hp_loss) / max_hp
    exit_hp_frac = float(exit_hp) / max_hp
    if hp_loss_frac >= cfg.scout_hp_loss_frac:
        return True
    if hp_loss > 0 and exit_hp_frac < cfg.scout_exit_hp_frac:
        return True
    if cfg.scout_on_potion_use and potion_count(obs) < root_meta["potions"]:
        return True
    return False


def choose_from_crn_rollouts(
    candidates: list[int],
    scores_by_cand: dict[int, list[float]],
    wins_by_cand: dict[int, list[int]],
    cfg: SearchConfig,
) -> tuple[int, dict]:
    """Conservative paired CRN decision rule anchored on `candidates[0]` (greedy).

    Separates survival-rescue overrides (strictly fewer confirmed deaths) from
    equal-survival resource-preservation overrides (higher HP/potions) and blocks
    horizon-truncation artifacts.
    """
    base_cand = candidates[0]
    base_scores = np.asarray(scores_by_cand[base_cand], dtype=np.float64)
    base_wins = np.asarray(wins_by_cand[base_cand], dtype=np.int32)
    w_count = len(base_scores)
    base_win_n = int((base_wins == 1).sum())
    base_loss_n = int((base_wins == 0).sum())
    best_cand = base_cand
    best_mean_diff = 0.0
    best_stat = dict(
        base=base_cand,
        chosen=base_cand,
        overridden=False,
        mean_diff=0.0,
        t_stat=0.0,
        base_mean=float(base_scores.mean()) if w_count else 0.0,
        best_mean=float(base_scores.mean()) if w_count else 0.0,
        base_wins=base_win_n,
        best_wins=base_win_n,
        base_losses=base_loss_n,
        best_losses=base_loss_n,
    )
    if w_count == 0 or len(candidates) < 2:
        return base_cand, best_stat

    for cand in candidates[1:]:
        s = np.asarray(scores_by_cand[cand], dtype=np.float64)
        w = np.asarray(wins_by_cand[cand], dtype=np.int32)
        if len(s) != w_count:
            continue
        diffs = s - base_scores
        mean_d = float(diffs.mean())
        cand_win_n = int((w == 1).sum())
        cand_loss_n = int((w == 0).sum())
        if mean_d <= best_mean_diff:
            continue
        # Never override into a candidate with strictly more confirmed deaths or fewer wins.
        if cand_loss_n > base_loss_n or cand_win_n < base_win_n:
            continue
        std_d = float(diffs.std(ddof=1)) if w_count > 1 else 0.0
        se_d = std_d / math.sqrt(w_count) if w_count > 1 else 0.0
        t_stat = (mean_d / se_d) if se_d > 1e-12 else (math.inf if mean_d > 0 else 0.0)

        is_rescue = cand_loss_n < base_loss_n
        if is_rescue:
            if mean_d < cfg.rescue_min_gain:
                continue
            saved_deaths = base_loss_n - cand_loss_n
            if w_count >= 3 and saved_deaths < 2 and t_stat < cfg.rescue_z_gate and mean_d < cfg.strong_gain:
                continue
        else:
            # Equal survival: guard against horizon-cliff bias if base had unfinished rollouts.
            if int((base_wins == -1).sum()) > int((w == -1).sum()):
                continue
            if mean_d < cfg.min_gain:
                continue
            if w_count >= 3 and t_stat < cfg.z_gate and mean_d < cfg.strong_gain:
                continue

        best_mean_diff = mean_d
        best_cand = cand
        best_stat = dict(
            base=base_cand,
            chosen=cand,
            overridden=True,
            mean_diff=mean_d,
            t_stat=float(t_stat) if math.isfinite(t_stat) else 999.0,
            base_mean=float(base_scores.mean()),
            best_mean=float(s.mean()),
            base_wins=base_win_n,
            best_wins=cand_win_n,
            base_losses=base_loss_n,
            best_losses=cand_loss_n,
        )
    return best_cand, best_stat


class SearchEnginePool:
    """Multi-process C# Sts2Headless pool supporting in-memory snapshot/restore with hard call timeouts."""

    def __init__(self, count: int, dll: Path | None = None, *, timeout: float = 45.0):
        from sts2env.env import Sts2Env

        self.dll = dll or (UPSTREAM / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
        self.timeout = float(timeout)
        self.envs = [Sts2Env(dll=self.dll, labels=False) for _ in range(count)]
        self._pool = ThreadPoolExecutor(max_workers=count)

    def _exec_one(self, idx: int, req: dict):
        from sts2env.protocol import parse

        env = self.envs[idx]
        op = req["op"]
        try:
            env._proc.send(req)
            raw = env._proc.recv()
            if op in ("snapshot", "drop"):
                return json.loads(raw.decode("utf-8")), None
            return parse(raw), None
        except Exception as exc:
            return None, str(exc)

    def call(self, requests: dict[int, dict]) -> dict[int, tuple]:
        if not requests:
            return {}
        futs = {i: self._pool.submit(self._exec_one, i, req) for i, req in requests.items()}
        out = {}
        for i, fut in futs.items():
            try:
                out[i] = fut.result(timeout=self.timeout)
            except Exception as exc:
                try:
                    self.envs[i]._proc.p.kill()
                except Exception:
                    pass
                out[i] = (None, f"engine_timeout({self.timeout:.0f}s): {exc}")
        return out

    def replace(self, idx: int) -> None:
        from sts2env.env import Sts2Env

        try:
            self.envs[idx].close()
        except Exception:
            pass
        self.envs[idx] = Sts2Env(dll=self.dll, labels=False)

    def close(self) -> None:
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _episode_outcome(obs, error, decisions: int, limit: int = 6000) -> tuple[str | None, str | None]:
    if error is not None or obs is None:
        return "engine_failed", str(error or "missing observation")
    if obs.stuck:
        return "engine_failed", "engine stuck"
    if obs.done:
        return ("won" if obs.victory else "lost"), None
    if decisions >= limit:
        return "truncated", "episode decision limit"
    return None, None


@torch.inference_mode()
def _score_and_greedy(model: EntityStudent, positions: list[PublicPosition], tolerance: float = TOLERANCE):
    device = next(model.parameters()).device
    logits = score_positions(model, positions, device)
    choices, border = decide_band(logits, tolerance)
    for i in np.flatnonzero(border):
        one = score_positions(model, [positions[i]], device)
        logits[i, : one.shape[1]] = one[0]
        choices[i] = decide_band(one, tolerance)[0][0]
    return logits, choices.tolist()


@torch.inference_mode()
def run_batched_search(
    pool: SearchEnginePool,
    model: EntityStudent,
    lane_specs: dict[int, tuple[object, list[int]]],
    cfg: SearchConfig,
    search_indices: dict[int, tuple[int, int]] | None = None,
) -> tuple[dict[int, int], dict[int, dict]]:
    """Run synchronized batched NoSL CRN rollouts for explicit lane frames (used by audits/tests).

    `lane_specs`: `{lane_idx: (root_obs, shortlisted_candidates)}`.
    `search_indices`: optional `{lane_idx: (search_idx, decision_idx)}` for deterministic world seeds.
    Restores every lane to its exact bit-identical `slot=0` root and drops `slot=0`.
    """
    t0 = time.perf_counter()
    lanes = list(lane_specs.keys())
    snap_replies = pool.call({i: {"op": "snapshot", "slot": 0} for i in lanes})
    valid_lanes = [i for i in lanes if snap_replies[i][1] is None]
    failed_lanes = [i for i in lanes if snap_replies[i][1] is not None]

    chosen_out: dict[int, int] = {i: lane_specs[i][1][0] for i in failed_lanes}
    stats_out: dict[int, dict] = {
        i: dict(overridden=False, rollouts=0, rollout_steps=0, search_ms=0.0, error=snap_replies[i][1])
        for i in failed_lanes
    }
    if not valid_lanes:
        return chosen_out, stats_out

    world_seeds: dict[int, list[int]] = {}
    root_metas: dict[int, dict] = {}
    scores_by_lane: dict[int, dict[int, list[float]]] = {}
    wins_by_lane: dict[int, dict[int, list[int]]] = {}
    rollout_counts: Counter = Counter()
    rollout_steps: Counter = Counter()
    device = next(model.parameters()).device

    max_cands = max(len(lane_specs[i][1]) for i in valid_lanes)
    for i in valid_lanes:
        obs, cands = lane_specs[i]
        root_metas[i] = root_combat_meta(obs)
        scores_by_lane[i] = {c: [] for c in cands}
        wins_by_lane[i] = {c: [] for c in cands}
        s_idx, d_idx = (search_indices or {}).get(i, (0, 0))
        world_seeds[i] = derive_world_seeds(cfg.seed_base, s_idx, d_idx, cfg.worlds)

    for w_idx in range(cfg.worlds):
        for c_idx in range(max_cands):
            active_lanes = [i for i in valid_lanes if c_idx < len(lane_specs[i][1])]
            if not active_lanes:
                continue
            restore_reqs = {}
            cand_for_lane = {}
            for i in active_lanes:
                cand = lane_specs[i][1][c_idx]
                cand_for_lane[i] = cand
                rollout_counts[i] += 1
                restore_reqs[i] = {
                    "op": "restore",
                    "slot": 0,
                    "reseed": world_seeds[i][w_idx],
                    "first": int(cand),
                    "keep_top": True,
                    "rewards": True,
                    "auto_single": int(cfg.auto_single_cap),
                }
            replies = pool.call(restore_reqs)
            sim_guards = {i: CombatStallGuard(SIM_GUARD_CFG) for i in active_lanes}
            steps_done = {i: 0 for i in active_lanes}

            while replies:
                live_obs = {}
                next_reqs = {}
                for i, (obs, err) in replies.items():
                    auto_n = int((obs.extra or {}).get("auto_steps", 0)) if (err is None and obs is not None) else 0
                    rollout_steps[i] += 1
                    steps_done[i] += 1 + auto_n
                    rm = root_metas[i]
                    done_combat = (
                        err is not None
                        or obs is None
                        or obs.stuck
                        or obs.done
                        or not obs.in_combat
                        or int(obs.floor) != rm["floor"]
                        or int(obs.act) != rm["act"]
                        or steps_done[i] >= cfg.max_rollout_steps
                    )
                    if done_combat:
                        val, win_flag = evaluate_rollout_leaf(obs, rm, cfg, errored=(err is not None))
                        scores_by_lane[i][cand_for_lane[i]].append(val)
                        wins_by_lane[i][cand_for_lane[i]].append(win_flag)
                        continue
                    check_public_obs(obs, allow_auto_steps=True)
                    sim_guards[i].observe(obs)
                    if obs.num_actions == 1:
                        sim_guards[i].record_action(obs, 0, raw_choice=0, trigger=None)
                        next_reqs[i] = {"op": "step", "action": 0, "auto_single": int(cfg.auto_single_cap)}
                    else:
                        live_obs[i] = obs

                if live_obs:
                    live_ids = list(live_obs.keys())
                    positions = [to_public_position(live_obs[i], allow_auto_steps=True) for i in live_ids]
                    logits, raw_choices = _score_and_greedy(model, positions, TOLERANCE)
                    for idx_in_batch, i in enumerate(live_ids):
                        obs = live_obs[i]
                        n_act = int(obs.num_actions)
                        row = logits[idx_in_batch, :n_act]
                        adj, mode = sim_guards[i].filter_scores(obs, row)
                        if mode is not None:
                            one = score_positions(model, [positions[idx_in_batch]], device)[0, :n_act]
                            adj_one, _ = sim_guards[i].filter_scores(obs, one)
                            act = int(decide_band(adj_one[None, :], TOLERANCE)[0][0])
                        else:
                            act = int(raw_choices[idx_in_batch])
                        sim_guards[i].record_action(obs, act, raw_choice=int(raw_choices[idx_in_batch]), trigger=mode)
                        next_reqs[i] = {"op": "step", "action": act, "auto_single": int(cfg.auto_single_cap)}

                replies = pool.call(next_reqs) if next_reqs else {}

    restored = pool.call({i: {"op": "restore", "slot": 0} for i in valid_lanes})
    for i in valid_lanes:
        r_obs, r_err = restored[i]
        if r_err is not None or r_obs is None or not obs_equal(r_obs, lane_specs[i][0]):
            raise RuntimeError(f"Root snapshot restoration mismatch on lane {i}: {r_err}")
    pool.call({i: {"op": "drop", "slot": 0} for i in valid_lanes})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_lane_ms = elapsed_ms / max(1, len(valid_lanes))
    for i in valid_lanes:
        cands = lane_specs[i][1]
        best_cand, stat = choose_from_crn_rollouts(cands, scores_by_lane[i], wins_by_lane[i], cfg)
        chosen_out[i] = best_cand
        stat["rollouts"] = int(rollout_counts[i])
        stat["rollout_steps"] = int(rollout_steps[i])
        stat["search_ms"] = float(per_lane_ms)
        stats_out[i] = stat

    return chosen_out, stats_out


@torch.inference_mode()
def play_games_with_search(
    pool: SearchEnginePool,
    seeds: list[str],
    model: EntityStudent,
    *,
    ascension: int = 0,
    search_cfg: SearchConfig | None = None,
    tolerance: float = TOLERANCE,
    heartbeat_s: float = 0.0,
    heartbeat_tag: str = "",
) -> list[dict]:
    """Play a batch of full games with non-blocking interleaved RQ2 NoSL combat search.

    Uses a dynamic lane work queue over `pool.envs` (so finished lanes immediately pull
    the next seed instead of waiting on stragglers) and shares one batched GPU policy
    call across all `NORMAL` and `ROLLOUT` lanes per tick. Per-episode world seeds and
    boundary re-scoring guarantee 100% batch-order invariance.
    """
    cfg = search_cfg or SearchConfig(enabled=False)
    device = next(model.parameters()).device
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
                eligible_combat_decisions=0,
                searches=0,
                escalations=0,
                overrides=0,
                rollouts=0,
                rollout_steps=0,
                search_ms=0.0,
            ),
            combat_searches=Counter(),
            state="NORMAL",
            search_ctx=None,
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
        ctx["sim_guard"] = CombatStallGuard(SIM_GUARD_CFG)
        ctx["rollouts"] += 1
        return {
            "op": "restore",
            "slot": 0,
            "reseed": ctx["world_seeds"][w_idx],
            "first": int(cand),
            "keep_top": True,
            "rewards": True,
            "auto_single": int(cfg.auto_single_cap),
        }

    t_start = time.perf_counter()
    last_hb = t_start
    ticks = 0
    done_count = 0

    while commands:
        ticks += 1
        replies = pool.call(commands)
        next_commands: dict[int, dict] = {}
        need_policy_normal: list[tuple[int, object]] = []
        need_policy_rollout: list[tuple[int, object]] = []

        for i, (obs, err) in replies.items():
            ep = lane_ep[i]
            st = ep["state"]

            if st == "NORMAL":
                if obs is not None:
                    ep["act_reached"] = max(ep["act_reached"], int(obs.act))
                    ep["floor_reached"] = max(ep["floor_reached"], int(obs.floor))
                status, reason = _episode_outcome(obs, err, ep["decisions"], 6000)
                if status is not None:
                    done_count += 1
                    results[ep["seed_idx"]] = dict(
                        run=dict(
                            seed=ep["seed"],
                            outcome=status,
                            reason=reason or "",
                            decisions=ep["decisions"],
                            act=ep["act_reached"],
                            floor=ep["floor_reached"],
                        ),
                        tape=ep["tape"],
                        boss_entries=ep["boss_entries"],
                        last_room=ep["last_room"],
                        search=ep["telemetry"],
                    )
                    if status == "engine_failed":
                        pool.replace(i)
                    if next_seed_idx < n_total:
                        new_ep = _new_ep(next_seed_idx)
                        next_seed_idx += 1
                        lane_ep[i] = new_ep
                        next_commands[i] = _make_reset_cmd(new_ep["seed"])
                    else:
                        ep["state"] = "DONE"
                    continue

                check_public_obs(obs, allow_auto_steps=False)
                ep["last_room"] = int(round(float(obs.tok_feats[0, 14]))) if obs.in_combat else 0
                if is_boss_combat(obs) and 0 <= obs.act < 3:
                    ep["boss_entries"][obs.act] = True
                if obs.num_actions == 1:
                    ep["tape"].append(0)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": 0}
                else:
                    need_policy_normal.append((i, obs))

            elif st == "SNAPSHOTTING":
                ctx = ep["search_ctx"]
                if err is not None:
                    if "engine_timeout" in str(err):
                        pool.replace(i)
                        done_count += 1
                        results[ep["seed_idx"]] = dict(
                            run=dict(
                                seed=ep["seed"],
                                outcome="engine_failed",
                                reason=str(err),
                                decisions=ep["decisions"],
                                act=ep["act_reached"],
                                floor=ep["floor_reached"],
                            ),
                            tape=ep["tape"],
                            boss_entries=ep["boss_entries"],
                            last_room=ep["last_room"],
                            search=ep["telemetry"],
                        )
                        if next_seed_idx < n_total:
                            new_ep = _new_ep(next_seed_idx)
                            next_seed_idx += 1
                            lane_ep[i] = new_ep
                            next_commands[i] = _make_reset_cmd(new_ep["seed"])
                        else:
                            ep["state"] = "DONE"
                        continue
                    g = ctx["cands"][0]
                    ep["search_ctx"] = None
                    ep["state"] = "NORMAL"
                    ep["tape"].append(g)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": g}
                else:
                    ep["state"] = "ROLLOUT"
                    next_commands[i] = _start_next_rollout(ctx)

            elif st == "ROLLOUT":
                ctx = ep["search_ctx"]
                if err is not None and "engine_timeout" in str(err):
                    pool.replace(i)
                    done_count += 1
                    results[ep["seed_idx"]] = dict(
                        run=dict(
                            seed=ep["seed"],
                            outcome="engine_failed",
                            reason=str(err),
                            decisions=ep["decisions"],
                            act=ep["act_reached"],
                            floor=ep["floor_reached"],
                        ),
                        tape=ep["tape"],
                        boss_entries=ep["boss_entries"],
                        last_room=ep["last_room"],
                        search=ep["telemetry"],
                    )
                    if next_seed_idx < n_total:
                        new_ep = _new_ep(next_seed_idx)
                        next_seed_idx += 1
                        lane_ep[i] = new_ep
                        next_commands[i] = _make_reset_cmd(new_ep["seed"])
                    else:
                        ep["state"] = "DONE"
                    continue
                auto_n = int((obs.extra or {}).get("auto_steps", 0)) if (err is None and obs is not None) else 0
                ctx["rollout_steps"] += 1
                ctx["steps_done"] += 1 + auto_n
                rm = ctx["root_meta"]
                done_combat = (
                    err is not None
                    or obs is None
                    or obs.stuck
                    or obs.done
                    or not obs.in_combat
                    or int(obs.floor) != rm["floor"]
                    or int(obs.act) != rm["act"]
                    or ctx["steps_done"] >= cfg.max_rollout_steps
                )
                if done_combat:
                    val, win_flag = evaluate_rollout_leaf(obs, rm, cfg, errored=(err is not None))
                    cand = ctx["current_cand"]
                    ctx["scores"][cand].append(val)
                    ctx["wins"][cand].append(win_flag)
                    if ctx["stage"] == "SCOUT" and is_scout_outcome_risky(obs, rm, win_flag, cfg):
                        ctx["scout_risky"] = True
                    if ctx["queue"]:
                        next_commands[i] = _start_next_rollout(ctx)
                    elif ctx["stage"] == "SCOUT" and ctx["scout_risky"]:
                        ctx["stage"] = "EXPAND"
                        ctx["escalated"] = True
                        n_scout = min(cfg.scout_worlds, cfg.worlds)
                        cands = ctx["cands"]
                        ctx["queue"] = (
                            [(w_idx, cands[0]) for w_idx in range(n_scout, cfg.worlds)]
                            + [(w_idx, c) for w_idx in range(cfg.worlds) for c in cands[1:]]
                        )
                        next_commands[i] = _start_next_rollout(ctx)
                    else:
                        ep["state"] = "RESTORING"
                        next_commands[i] = {"op": "restore", "slot": 0}
                else:
                    check_public_obs(obs, allow_auto_steps=True)
                    ctx["sim_guard"].observe(obs)
                    if obs.num_actions == 1:
                        ctx["sim_guard"].record_action(obs, 0, raw_choice=0, trigger=None)
                        next_commands[i] = {"op": "step", "action": 0, "auto_single": int(cfg.auto_single_cap)}
                    else:
                        need_policy_rollout.append((i, obs))

            elif st == "RESTORING":
                ctx = ep["search_ctx"]
                if err is not None or obs is None or not obs_equal(obs, ctx["root_obs"]):
                    raise RuntimeError(f"Root snapshot restoration mismatch on seed {ep['seed']}: {err}")
                ep["state"] = "DROPPING"
                next_commands[i] = {"op": "drop", "slot": 0}

            elif st == "DROPPING":
                ctx = ep["search_ctx"]
                chosen_act, _ = choose_from_crn_rollouts(ctx["cands"], ctx["scores"], ctx["wins"], cfg)
                elapsed_ms = (time.perf_counter() - ctx["t0"]) * 1000.0
                tel = ep["telemetry"]
                tel["searches"] += 1
                if ctx["escalated"]:
                    tel["escalations"] += 1
                tel["rollouts"] += ctx["rollouts"]
                tel["rollout_steps"] += ctx["rollout_steps"]
                tel["search_ms"] += elapsed_ms
                if chosen_act != ctx["cands"][0]:
                    tel["overrides"] += 1
                root_obs = ctx["root_obs"]
                if not 0 <= chosen_act < root_obs.num_actions:
                    raise ValueError(f"Illegal searched action {chosen_act} for seed {ep['seed']}")
                ep["search_ctx"] = None
                ep["state"] = "NORMAL"
                ep["tape"].append(int(chosen_act))
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": int(chosen_act)}

        if need_policy_normal or need_policy_rollout:
            all_pos = [public_position(obs) for _, obs in need_policy_normal] + [
                to_public_position(obs, allow_auto_steps=True) for _, obs in need_policy_rollout
            ]
            logits, raw_choices = _score_and_greedy(model, all_pos, tolerance)
            n_norm = len(need_policy_normal)

            for idx_b, (i, obs) in enumerate(need_policy_normal):
                ep = lane_ep[i]
                g_act = int(raw_choices[idx_b])
                n_act = int(obs.num_actions)
                row = logits[idx_b, :n_act]
                triggered = False
                combat_key = (int(obs.act), int(obs.floor))
                under_cap = (
                    cfg.max_searches_per_combat <= 0
                    or ep["combat_searches"][combat_key] < cfg.max_searches_per_combat
                )
                if (
                    cfg.enabled
                    and under_cap
                    and obs.in_combat
                    and (int(obs.act) + 1) in cfg.acts
                    and room_kind_name(obs) in cfg.rooms
                ):
                    ep["telemetry"]["eligible_combat_decisions"] += 1
                    if needs_search_boundary_rescore(obs, row, g_act, cfg):
                        one = score_positions(model, [all_pos[idx_b]], device)[0, :n_act]
                        row = one
                        g_act = int(decide_band(one[None, :], tolerance)[0][0])
                    cands, _ = should_trigger_search(obs, row, g_act, cfg)
                    if len(cands) >= 2:
                        triggered = True
                        ep["combat_searches"][combat_key] += 1
                        s_idx = ep["telemetry"]["searches"]
                        w_seeds = derive_world_seeds(cfg.seed_base, s_idx, ep["decisions"], cfg.worlds)
                        use_scout = cfg.scout_worlds > 0
                        if use_scout:
                            n_scout = min(cfg.scout_worlds, cfg.worlds)
                            queue = [(w_idx, cands[0]) for w_idx in range(n_scout)]
                            stage = "SCOUT"
                        else:
                            queue = [(w_idx, c) for w_idx in range(cfg.worlds) for c in cands]
                            stage = "FULL"
                        ep["search_ctx"] = dict(
                            root_obs=obs,
                            root_meta=root_combat_meta(obs),
                            cands=cands,
                            world_seeds=w_seeds,
                            stage=stage,
                            scout_risky=False,
                            escalated=(not use_scout),
                            queue=queue,
                            scores={c: [] for c in cands},
                            wins={c: [] for c in cands},
                            rollouts=0,
                            rollout_steps=0,
                            steps_done=0,
                            current_cand=cands[0],
                            sim_guard=None,
                            t0=time.perf_counter(),
                        )
                        ep["state"] = "SNAPSHOTTING"
                        next_commands[i] = {"op": "snapshot", "slot": 0}
                if not triggered:
                    if not 0 <= g_act < n_act:
                        raise ValueError(f"Illegal action {g_act} for seed {ep['seed']}")
                    ep["tape"].append(g_act)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": g_act}

            for offset, (i, obs) in enumerate(need_policy_rollout):
                idx_b = n_norm + offset
                ctx = lane_ep[i]["search_ctx"]
                n_act = int(obs.num_actions)
                row = logits[idx_b, :n_act]
                adj, mode = ctx["sim_guard"].filter_scores(obs, row)
                if mode is not None:
                    one = score_positions(model, [all_pos[idx_b]], device)[0, :n_act]
                    adj_one, _ = ctx["sim_guard"].filter_scores(obs, one)
                    act = int(decide_band(adj_one[None, :], tolerance)[0][0])
                else:
                    act = int(raw_choices[idx_b])
                ctx["sim_guard"].record_action(obs, act, raw_choice=int(raw_choices[idx_b]), trigger=mode)
                next_commands[i] = {"op": "step", "action": act, "auto_single": int(cfg.auto_single_cap)}

        if heartbeat_s > 0 and (time.perf_counter() - last_hb) >= heartbeat_s:
            last_hb = time.perf_counter()
            active_eps = [ep for ep in lane_ep if ep["state"] != "DONE"]
            n_srch = sum(1 for ep in active_eps if ep["state"] != "NORMAL")
            max_dec = max((ep["decisions"] for ep in active_eps), default=0)
            print(
                f"[hb {heartbeat_tag}] done={done_count}/{n_total} active={len(active_eps)} "
                f"searching={n_srch} max_dec={max_dec} ticks={ticks} elapsed={last_hb - t_start:.0f}s",
                flush=True,
            )

        commands = next_commands

    return results
