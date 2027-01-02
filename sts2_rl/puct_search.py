"""Strictly-NoSL Multi-Step PIMC-PUCT Combat Tree Search for RQ2.

Uses the exact same frozen `EntityStudent` policy weights as pure-policy inference
paired with our 100% teacher-free, strictly-NoSL `EntityValueNet` (`PublicValue-128x4`),
upgrading earlier 1-ply flat rollouts (`combat_search.py`, `value_mpc.py`) to genuine
multi-step, multi-card, multi-turn combat tree search:
  1. Captures untouched real state in `slot=0` (`snapshot(0)`).
  2. Samples `W` independent Common-Random-Numbers (CRN) determinized worlds via
     `restore(0, reseed=s_w, keep_top=True, rewards=True, snapshot=1)` — preserving
     known top-of-deck cards while reshuffling unknown piles and replacing combat +
     reward RNG streams. World seeds depend ONLY on `seed_base` and episode counters.
  3. Inside each determinized world `w`, grows a depth-N PUCT tree caching expanded
     nodes in integer engine slots (`slot = 2, 3, ...`) so each tree simulation expands
     from its parent in ONE IPC round-trip (`restore(parent_slot, first=a,
     auto_single=16, snapshot=child_slot)`), optionally followed by a short greedy
     turn-resolution rollout (`rollout_stop_next_turn=True`) scored smoothly by
     `EntityValueNet` with zero combat-exit discontinuity.
  4. Aggregates exact W-world paired CRN backed-up Q values across all shortlisted
     root candidates, overrides greedy only under a conservative paired statistical
     gate, asserts bit-exact `obs_equal` on `restore(0)`, and clears all slots (`drop`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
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
    action_equiv_key,
    check_public_obs,
    derive_world_seeds,
    is_final_boss_fight,
    obs_equal,
    room_kind_name,
    root_combat_meta,
    to_public_position,
)
from .entity_student import EntityStudent
from .local_core import TOLERANCE, decide_band, is_boss_combat, score_positions
from .stall_guard import CombatStallGuard
from .value_net import EntityValueNet, state_only_from_obs


@dataclass(frozen=True)
class PuctConfig:
    """Explicit trigger, multi-step PUCT tree budget, leaf eval, and CRN override gate."""

    enabled: bool = True
    rooms: tuple[str, ...] = ("boss",)
    acts: tuple[int, ...] = (3,)  # 1-indexed acts
    max_prob_threshold: float = 0.90   # Trigger only when greedy tactical group prob < tau
    max_prob_gap: float = 0.35         # Trigger only when (p_greedy - p_alt) < gap

    # Optional 0-ms value-based risk filter for non-Act3-Boss rooms (uses PublicValue-128x4).
    value_risk_gate: bool = False
    risk_safe_comb_prob: float = 0.985
    risk_safe_exit_hp: float = 0.75

    # Multi-world PUCT tree budget.
    worlds: int = 4                    # Independent CRN determinized worlds
    sims_per_world: int = 24           # PUCT simulations inside each determinized world
    root_top_k: int = 4                # Max distinct tactical root actions (greedy first)
    root_min_prob: float = 0.04        # Min group prob for 3rd+ root actions
    branch_top_k: int = 4              # Max distinct tactical actions at internal nodes
    branch_min_prob: float = 0.05      # Min group prob for 2nd+ internal actions
    max_depth: int = 10                # Max tree depth (card plays / turn transitions)
    c_puct: float = 1.25               # PUCT exploration constant
    fpu_reduction: float = 0.08        # First-Play Urgency penalty for unvisited children
    max_blend: float = 0.35            # Single-player backup: (1-b)*mean_Q + b*best_child_Q
    comb_blend: float = 0.35           # Continuous V_combat blend weight on V_phi[1]

    # Optional short greedy continuation after caching the expanded node slot.
    leaf_rollout_steps: int = 0        # 0 = pure AlphaZero V_phi leaf eval; >0 = hybrid rollout
    rollout_stop_next_turn: bool = True
    rollout_extra_turns: int = 1       # Stop when combat turn >= child_turn + extra_turns

    # Conservative paired CRN root override gate in calibrated [0, 1] P(win_run) units.
    min_gain: float = 0.025
    z_gate: float = 1.25
    strong_gain: float = 0.075
    rescue_min_gain: float = 0.030
    rescue_z_gate: float = 1.00
    prior_weight: float = 0.004
    min_world_wins_frac: float = 0.50

    # Shared safety & determinism.
    auto_single_cap: int = 16
    max_searches_per_combat: int = 60
    seed_base: int = 20271231


PUCT_PRESETS: dict[str, PuctConfig] = {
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
    # Stage 1 Flywheel Boss-only presets: drops Elites (which used 61.5% overrides for 0 net deaths on LPPE).
    "all_boss_turn": PuctConfig(
        rooms=("boss",),
        acts=(1, 2, 3),
        max_prob_threshold=0.90,
        max_prob_gap=0.32,
        value_risk_gate=True,
        risk_safe_comb_prob=0.985,
        risk_safe_exit_hp=0.75,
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
    "all_boss_deep": PuctConfig(
        rooms=("boss",),
        acts=(1, 2, 3),
        max_prob_threshold=0.92,
        max_prob_gap=0.38,
        value_risk_gate=True,
        risk_safe_comb_prob=0.985,
        risk_safe_exit_hp=0.75,
        worlds=6,
        sims_per_world=24,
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
}


def map_actions_to_shortlist(obs, root_cands: list[int]) -> list[int]:
    """Map every legal action index `0..num_actions-1` to its representative in `root_cands` (or -1)."""
    n = int(obs.num_actions)
    if obs is None or n <= 0:
        return []
    key_to_rep: dict[tuple, int] = {}
    for rep in root_cands:
        if 0 <= int(rep) < n:
            key_to_rep[action_equiv_key(obs, int(rep))] = int(rep)
    return [int(key_to_rep.get(action_equiv_key(obs, a), -1)) for a in range(n)]


def combat_turn(obs) -> int:
    """Strictly public combat turn counter from Format-28 global token."""
    return int(round(float(obs.tok_feats[0, 9]))) if len(obs.tok_feats) else 0


def combat_leaf_value(v_row: np.ndarray, *, final_boss: bool, comb_blend: float) -> float:
    """Stall-proof continuous `[0, 1]` value aligning in-combat leaves with combat exit `p_run`.

    - Final boss (`header[25] <= 1`): winning combat IS winning the run, so blend the two
      calibrated heads (`0.90–0.92` AUROC): `(1 - b) * p_run + b * p_cmb`.
    - Non-final combat (including A10 Act 3 Boss #1): `p_run * ((1 - b) + b * p_cmb)`.
      As `p_cmb -> 1.0` near combat victory, this approaches `p_run` with ZERO jump cliff
      against post-combat `p_run(o_exit)`, while still sharply penalizing lethal danger!
    """
    p_run = float(np.clip(v_row[0], 0.0, 1.0))
    p_cmb = float(np.clip(v_row[1], 0.0, 1.0))
    b = float(np.clip(comb_blend, 0.0, 1.0))
    if final_boss:
        return float(np.clip((1.0 - b) * p_run + b * p_cmb, 0.0, 1.0))
    return float(np.clip(p_run * ((1.0 - b) + b * p_cmb), 0.0, 1.0))


def shortlist_puct_actions(
    obs,
    logits: np.ndarray,
    greedy_action: int,
    *,
    top_k: int,
    min_prob: float,
    always_keep_second: bool = False,
) -> tuple[list[int], dict[int, float], float, float]:
    """Deduplicate identical tactical plays and return `(actions, norm_priors, g_prob, gap)`."""
    n = int(obs.num_actions)
    probs = _softmax(logits[:n])
    if n < 2:
        return [int(greedy_action)], {int(greedy_action): 1.0}, 1.0, 1.0
    g_prob, others = _group_tactical_probs(obs, probs, int(greedy_action))
    if not others:
        return [int(greedy_action)], {int(greedy_action): 1.0}, float(g_prob), 1.0

    gap = float(g_prob - others[0][0])
    chosen: list[tuple[int, float]] = [(int(greedy_action), float(g_prob))]
    for gp, rep_a in others:
        if len(chosen) >= top_k:
            break
        if (always_keep_second and len(chosen) < 2) or gp >= min_prob:
            chosen.append((int(rep_a), float(gp)))

    total_p = sum(p for _, p in chosen)
    if total_p <= 1e-12:
        norm = {a: 1.0 / len(chosen) for a, _ in chosen}
    else:
        norm = {a: float(p / total_p) for a, p in chosen}
    return [a for a, _ in chosen], norm, float(g_prob), gap


def needs_puct_boundary_rescore(
    obs,
    logits: np.ndarray,
    greedy_action: int,
    cfg: PuctConfig,
    *,
    is_root: bool,
    margin: float = 1e-3,
) -> bool:
    """Detect borderline trigger/shortlist probabilities so batch-1 rescore keeps batch invariance."""
    n = int(obs.num_actions)
    if n < 2:
        return False
    probs = _softmax(logits[:n])
    g_prob, others = _group_tactical_probs(obs, probs, int(greedy_action))
    if not others:
        return False
    if is_root:
        gap = g_prob - others[0][0]
        if abs(g_prob - cfg.max_prob_threshold) < margin or abs(gap - cfg.max_prob_gap) < margin:
            return True
        if g_prob < cfg.max_prob_threshold + margin and gap < cfg.max_prob_gap + margin:
            if any(abs(gp - cfg.root_min_prob) < margin for gp, _ in others[1:]):
                return True
            k_other = cfg.root_top_k - 1
            if len(others) > k_other and k_other >= 1:
                if abs(others[k_other - 1][0] - others[k_other][0]) < margin:
                    return True
        return False

    if any(abs(gp - cfg.branch_min_prob) < margin for gp, _ in others):
        return True
    k_other = cfg.branch_top_k - 1
    if len(others) > k_other and k_other >= 1:
        if abs(others[k_other - 1][0] - others[k_other][0]) < margin:
            return True
    return False


def should_trigger_puct(
    obs,
    logits: np.ndarray,
    greedy_action: int,
    cfg: PuctConfig,
) -> tuple[bool, list[int], dict[int, float], dict[int, float]]:
    """Check room/act/uncertainty trigger and return `(trigger, cands, norm_priors, log_priors)`."""
    if not cfg.enabled or not obs.in_combat or obs.num_actions < 2:
        return False, [int(greedy_action)], {int(greedy_action): 1.0}, {}
    if (int(obs.act) + 1) not in cfg.acts or room_kind_name(obs) not in cfg.rooms:
        return False, [int(greedy_action)], {int(greedy_action): 1.0}, {}

    n = int(obs.num_actions)
    probs = _softmax(logits[:n])
    log_priors = {a: float(math.log(max(float(probs[a]), 1e-8))) for a in range(n)}
    cands, norm_priors, g_prob, gap = shortlist_puct_actions(
        obs,
        logits,
        greedy_action,
        top_k=cfg.root_top_k,
        min_prob=cfg.root_min_prob,
        always_keep_second=True,
    )
    if len(cands) < 2 or g_prob >= cfg.max_prob_threshold or gap >= cfg.max_prob_gap:
        return False, [int(greedy_action)], {int(greedy_action): 1.0}, log_priors
    return True, cands, norm_priors, log_priors


@dataclass
class PuctNode:
    """Single node inside one determinized world's PUCT tree."""

    slot_id: int
    depth: int
    actions: list[int]
    priors: dict[int, float]
    leaf_value: float
    terminal: bool = False
    confirmed_loss: bool = False
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, "PuctNode"] = field(default_factory=dict)
    _best_child_q: float = 0.0

    def mean_q(self) -> float:
        return (self.value_sum / self.visits) if self.visits > 0 else self.leaf_value

    def q_backup(self, max_blend: float) -> float:
        if self.terminal or not self.children or max_blend <= 0.0:
            return self.mean_q()
        return (1.0 - max_blend) * self.mean_q() + max_blend * self._best_child_q

    def is_world_dead(self) -> bool:
        """True only if every explored continuation from this node ended in defeat."""
        if self.terminal:
            return self.confirmed_loss
        if not self.children:
            return False
        # Only mark dead when all available actions have been tried and all died.
        if len(self.children) < len(self.actions):
            return False
        return all(c.is_world_dead() for c in self.children.values())

    def refresh_best_child(self, max_blend: float) -> None:
        if self.children:
            self._best_child_q = max(c.q_backup(max_blend) for c in self.children.values())


class WorldPuctTree:
    """Deterministic multi-step PUCT tree operating inside one reseeded world."""

    def __init__(
        self,
        *,
        root_slot: int,
        root_actions: list[int],
        root_priors: dict[int, float],
        root_value: float,
        cfg: PuctConfig,
    ):
        self.cfg = cfg
        self.root = PuctNode(
            slot_id=root_slot,
            depth=0,
            actions=list(root_actions),
            priors=dict(root_priors),
            leaf_value=float(root_value),
            terminal=False,
        )
        self.next_slot = int(root_slot) + 1
        self.sim_idx = 0

    def select_expansion(self) -> tuple[list[PuctNode], int | None]:
        """Select a path from root to either an unexpanded edge `(path, action)` or terminal `(path, None)`.

        The first `len(root.actions)` simulations always expand each shortlisted root
        candidate once so every root candidate receives an exact paired CRN evaluation
        in every world. Subsequent simulations use PUCT + FPU down to `cfg.max_depth`.
        """
        cfg = self.cfg
        if self.sim_idx < len(self.root.actions):
            a0 = self.root.actions[self.sim_idx]
            if a0 not in self.root.children:
                return [self.root], a0

        node = self.root
        path = [node]
        while (not node.terminal) and node.depth < cfg.max_depth and node.actions:
            fpu = node.q_backup(cfg.max_blend) - cfg.fpu_reduction
            sqrt_n = math.sqrt(max(1, node.visits))
            best_a = node.actions[0]
            best_score = -1e18
            for a in node.actions:
                child = node.children.get(a)
                if child is None:
                    q_val = fpu
                    n_c = 0
                else:
                    q_val = child.q_backup(cfg.max_blend)
                    n_c = child.visits
                u_val = cfg.c_puct * node.priors.get(a, 0.0) * sqrt_n / (1.0 + n_c)
                sc = q_val + u_val
                if sc > best_score + 5e-4:
                    best_score = sc
                    best_a = a

            child = node.children.get(best_a)
            if child is None:
                return path, best_a
            path.append(child)
            if child.terminal or child.depth >= cfg.max_depth or not child.actions:
                return path, None
            node = child
        return path, None

    def attach_child(
        self,
        path: list[PuctNode],
        action: int,
        *,
        slot_id: int,
        actions: list[int],
        priors: dict[int, float],
        leaf_value: float,
        terminal: bool,
        confirmed_loss: bool = False,
    ) -> PuctNode:
        parent = path[-1]
        child = PuctNode(
            slot_id=int(slot_id),
            depth=parent.depth + 1,
            actions=list(actions),
            priors=dict(priors),
            leaf_value=float(leaf_value),
            terminal=bool(terminal),
            confirmed_loss=bool(confirmed_loss),
        )
        parent.children[int(action)] = child
        self.backup(path + [child], float(leaf_value))
        return child

    def backup(self, path: list[PuctNode], value: float) -> None:
        mb = self.cfg.max_blend
        for node in reversed(path):
            node.visits += 1
            node.value_sum += float(value)
            node.refresh_best_child(mb)
        self.sim_idx += 1

    def root_summary(self) -> tuple[dict[int, float], dict[int, int], dict[int, bool]]:
        """Return `(q_by_cand, visits_by_cand, dead_by_cand)` for all root candidates."""
        mb = self.cfg.max_blend
        q_out: dict[int, float] = {}
        n_out: dict[int, int] = {}
        d_out: dict[int, bool] = {}
        for a in self.root.actions:
            ch = self.root.children.get(a)
            if ch is None:
                q_out[a] = float(self.root.leaf_value)
                n_out[a] = 0
                d_out[a] = False
            else:
                q_out[a] = float(ch.q_backup(mb))
                n_out[a] = int(ch.visits)
                d_out[a] = bool(ch.is_world_dead())
        return q_out, n_out, d_out


def choose_from_puct_worlds(
    candidates: list[int],
    world_q: dict[int, list[float]],
    world_visits: dict[int, list[int]],
    world_dead: dict[int, list[bool]],
    log_priors: dict[int, float],
    cfg: PuctConfig,
) -> tuple[int, dict]:
    """Conservative paired CRN root selection across `W` independent PUCT trees."""
    base_cand = candidates[0]
    base_q = np.asarray(world_q[base_cand], dtype=np.float64)
    base_dead_n = int(sum(bool(x) for x in world_dead[base_cand]))
    base_visits = int(sum(world_visits[base_cand]))
    w_count = len(base_q)
    base_lp = log_priors.get(base_cand, 0.0)

    best_cand = base_cand
    best_eff_gain = 0.0
    best_stat = dict(
        base=base_cand,
        chosen=base_cand,
        overridden=False,
        mean_diff=0.0,
        eff_gain=0.0,
        t_stat=0.0,
        world_wins=0,
        worlds=w_count,
        base_mean=float(base_q.mean()) if w_count else 0.0,
        best_mean=float(base_q.mean()) if w_count else 0.0,
        base_visits=base_visits,
        best_visits=base_visits,
        base_losses=base_dead_n,
        best_losses=base_dead_n,
    )
    if w_count == 0 or len(candidates) < 2:
        return base_cand, best_stat

    min_w_wins = int(math.ceil(w_count * cfg.min_world_wins_frac)) if w_count >= 2 else 1

    for cand in candidates[1:]:
        q = np.asarray(world_q[cand], dtype=np.float64)
        if len(q) != w_count:
            continue
        cand_dead_n = int(sum(bool(x) for x in world_dead[cand]))
        if cand_dead_n > base_dead_n:
            continue

        diffs = q - base_q
        mean_d = float(diffs.mean())
        prior_adj = cfg.prior_weight * (log_priors.get(cand, base_lp) - base_lp)
        eff_gain = mean_d + prior_adj
        if eff_gain <= best_eff_gain:
            continue

        w_wins = int((diffs > 5e-4).sum())
        if w_wins < min_w_wins:
            continue

        std_d = float(diffs.std(ddof=1)) if w_count > 1 else 0.0
        se_d = std_d / math.sqrt(w_count) if w_count > 1 else 0.0
        t_stat = (mean_d / se_d) if se_d > 1e-12 else (math.inf if mean_d > 0 else 0.0)

        is_rescue = cand_dead_n < base_dead_n
        if is_rescue:
            if eff_gain < cfg.rescue_min_gain:
                continue
            saved = base_dead_n - cand_dead_n
            if w_count >= 3 and saved < 2 and t_stat < cfg.rescue_z_gate and mean_d < cfg.strong_gain:
                continue
        else:
            if eff_gain < cfg.min_gain:
                continue
            if w_count >= 3 and t_stat < cfg.z_gate and mean_d < cfg.strong_gain:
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
            world_wins=w_wins,
            worlds=w_count,
            base_mean=float(base_q.mean()),
            best_mean=float(q.mean()),
            base_visits=base_visits,
            best_visits=int(sum(world_visits[cand])),
            base_losses=base_dead_n,
            best_losses=cand_dead_n,
        )

    return best_cand, best_stat


@torch.inference_mode()
def _score_values_batch(value_net: EntityValueNet, obs_list: list, device: torch.device) -> np.ndarray:
    states = [state_only_from_obs(o, allow_auto_steps=True) for o in obs_list]
    return value_net.predict_probs(states, device)


@torch.inference_mode()
def play_games_with_puct(
    pool: SearchEnginePool,
    seeds: list[str],
    policy: EntityStudent,
    value_net: EntityValueNet | None,
    *,
    ascension: int = 10,
    character: str = "IRONCLAD",
    cfg: PuctConfig | None = None,
    tolerance: float = TOLERANCE,
    heartbeat_s: float = 0.0,
    heartbeat_tag: str = "",
    record_trace: bool = False,
    record_value_trace: bool = True,
    trace_normal_stride: int = 2,
) -> list[dict]:
    """Run full games with interleaved strictly-NoSL Multi-Step PIMC-PUCT search.

    Batches GPU `EntityStudent` and `EntityValueNet` calls across all active lanes per
    tick, maintains 100% batch-order invariance via episode-local seeds & boundary
    rescoring, and asserts bit-exact `obs_equal` upon `restore(0)` on every search.

    When `record_trace=True`, additionally returns `policy_trace`, `value_trace`, and
    `boss_outcomes` per episode for counterfactual-filtered reverse self-distillation
    and PublicValue refitting with zero behavioral impact on action selection.
    """
    cfg = cfg or PuctConfig(enabled=False)
    if cfg.enabled and value_net is None:
        raise ValueError("EntityValueNet is required when PUCT search is enabled")
    p_device = next(policy.parameters()).device
    v_device = next(value_net.parameters()).device if value_net is not None else p_device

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
            "character": str(character),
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
                searches=0,
                risk_skipped=0,
                overrides=0,
                worlds_run=0,
                tree_sims=0,
                tree_expands=0,
                max_depth_seen=0,
                rollout_steps=0,
                search_ms=0.0,
                overrides_by_room=Counter(),
            ),
            combat_search_counts=Counter(),
            state="NORMAL",
            ctx=None,
            policy_trace=[] if record_trace else None,
            value_trace=[] if (record_trace and record_value_trace) else None,
            normal_pol_seen=0,
            normal_val_seen=0,
            active_combat_key=None,
            active_combat_is_boss=False,
            active_combat_act=0,
            active_combat_val_indices=[],
            boss_outcomes={},
        )

    def _obs_room_code(obs) -> int:
        if not obs.in_combat:
            return 0
        return int(round(float(obs.tok_feats[0, 14])))

    def _record_value_frame(ep: dict, obs) -> None:
        if not record_trace:
            return
        act0 = int(obs.act)
        floor = int(obs.floor)
        in_c = bool(obs.in_combat)
        room = _obs_room_code(obs)
        hp = int(obs.hp)
        max_hp = max(1, int(obs.max_hp))
        hp_frac = max(0.0, min(1.0, float(hp) / float(max_hp)))
        bosses_left = int(obs.header[25]) if len(obs.header) > 25 else 0
        bosses_won = int(obs.header[24]) if len(obs.header) > 24 else 0

        # Detect combat exit (survived previous combat!).
        prev_key = ep["active_combat_key"]
        cur_key = (act0, floor, bosses_won, bosses_left) if in_c else None
        if prev_key is not None and cur_key != prev_key:
            if record_value_trace:
                for v_idx in ep["active_combat_val_indices"]:
                    ep["value_trace"][v_idx]["win_combat"] = 1.0
                    ep["value_trace"][v_idx]["exit_hp"] = hp_frac
            if ep["active_combat_is_boss"]:
                b_act = ep["active_combat_act"]
                bo = ep["boss_outcomes"].setdefault(b_act, dict(entered=True, won=False, exit_hp=0.0, fights_won=0))
                bo["fights_won"] += 1
                # Act 1/2 boss has 1 fight; Act 3 A10 double boss is won only once bosses_left==0 or act advances.
                if ((not in_c) and (b_act < 3 or bosses_left == 0)) or act0 != b_act - 1:
                    bo["won"] = True
                    bo["exit_hp"] = hp_frac
            ep["active_combat_key"] = None
            ep["active_combat_is_boss"] = False
            ep["active_combat_val_indices"] = []

        if in_c:
            ep["active_combat_key"] = cur_key
            ep["active_combat_is_boss"] = bool(room == 3)
            ep["active_combat_act"] = act0 + 1
            if room == 3:
                ep["boss_outcomes"].setdefault(act0 + 1, dict(entered=True, won=False, exit_hp=0.0, fights_won=0))

        if not record_value_trace:
            return
        # Keep 100% of strategy/elite/boss frames; stride normal combat frames.
        keep = True
        if in_c and room == 1 and trace_normal_stride > 1:
            keep = (ep["normal_val_seen"] % trace_normal_stride) == 0
            ep["normal_val_seen"] += 1
        if keep:
            v_idx = len(ep["value_trace"])
            ep["value_trace"].append(
                dict(
                    state=state_only_from_obs(obs, allow_auto_steps=False),
                    act0=act0,
                    floor=floor,
                    in_combat=in_c,
                    room=room,
                    win_combat=None,
                    exit_hp=None,
                )
            )
            if in_c:
                ep["active_combat_val_indices"].append(v_idx)

    def _record_policy_frame(
        ep: dict,
        obs,
        row_logits: np.ndarray,
        greedy_a: int,
        chosen_a: int,
        *,
        searched: bool = False,
        ctx: dict | None = None,
    ) -> None:
        if not record_trace:
            return
        n_act = int(obs.num_actions)
        if n_act < 2:
            return
        in_c = bool(obs.in_combat)
        room = _obs_room_code(obs)
        if (not searched) and in_c and room == 1 and trace_normal_stride > 1:
            take = (ep["normal_pol_seen"] % trace_normal_stride) == 0
            ep["normal_pol_seen"] += 1
            if not take:
                return
        probs = _softmax(np.asarray(row_logits[:n_act], dtype=np.float64)).astype(np.float32)
        rec = dict(
            pos=to_public_position(obs, allow_auto_steps=False),
            policy_probs=probs,
            act=int(obs.act) + 1,
            floor=int(obs.floor),
            in_combat=in_c,
            room=room,
            hp=int(obs.hp),
            max_hp=max(1, int(obs.max_hp)),
            bosses_left=int(obs.header[25]) if len(obs.header) > 25 else 0,
            step_idx=int(ep["decisions"]),
            greedy_action=int(greedy_a),
            chosen_action=int(chosen_a),
            searched=bool(searched),
        )
        if searched and ctx is not None:
            rec["overridden"] = bool(ctx["choice_stat"].get("overridden", False))
            rec["root_cands"] = [int(a) for a in ctx["root_cands"]]
            rec["action_groups"] = map_actions_to_shortlist(obs, ctx["root_cands"])
            rec["world_q"] = {int(a): [float(x) for x in vals] for a, vals in ctx["world_q"].items()}
            rec["world_visits"] = {int(a): [int(x) for x in vals] for a, vals in ctx["world_visits"].items()}
            rec["world_dead"] = {int(a): [bool(x) for x in vals] for a, vals in ctx["world_dead"].items()}
            rec["choice_stat"] = dict(ctx["choice_stat"])
        ep["policy_trace"].append(rec)

    lane_ep: list[dict] = []
    commands: dict[int, dict] = {}
    for i in range(n_lanes):
        ep = _new_ep(next_seed_idx)
        next_seed_idx += 1
        lane_ep.append(ep)
        commands[i] = _make_reset_cmd(ep["seed"])

    def _finish_ep(lane_idx: int, status: str, reason: str | None) -> None:
        nonlocal next_seed_idx, done_count
        ep = lane_ep[lane_idx]
        if record_trace and ep["active_combat_key"] is not None:
            won_run = status == "won"
            if record_value_trace:
                for v_idx in ep["active_combat_val_indices"]:
                    ep["value_trace"][v_idx]["win_combat"] = 1.0 if won_run else 0.0
                    if won_run:
                        ep["value_trace"][v_idx]["exit_hp"] = 1.0
            if won_run and ep["active_combat_is_boss"]:
                b_act = ep["active_combat_act"]
                bo = ep["boss_outcomes"].setdefault(b_act, dict(entered=True, won=False, exit_hp=0.0, fights_won=0))
                bo["won"] = True
                bo["fights_won"] += 1
                bo["exit_hp"] = 1.0
            ep["active_combat_key"] = None
            ep["active_combat_val_indices"] = []
        tel = dict(ep["telemetry"])
        tel["overrides_by_room"] = dict(sorted(tel["overrides_by_room"].items()))
        out_rec = dict(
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
        if record_trace:
            out_rec["policy_trace"] = ep["policy_trace"]
            out_rec["value_trace"] = ep["value_trace"]
            out_rec["boss_outcomes"] = ep["boss_outcomes"]
        results[ep["seed_idx"]] = out_rec
        done_count += 1
        if status == "engine_failed":
            pool.replace(lane_idx)
        if next_seed_idx < n_total:
            nep = _new_ep(next_seed_idx)
            next_seed_idx += 1
            lane_ep[lane_idx] = nep
            next_commands[lane_idx] = _make_reset_cmd(nep["seed"])

    def _start_world(lane_idx: int, ep: dict, ctx: dict) -> None:
        w = ctx["world_idx"]
        ep["state"] = "WAIT_WORLD_ROOT"
        next_commands[lane_idx] = {
            "op": "restore",
            "slot": 0,
            "reseed": ctx["world_seeds"][w],
            "keep_top": True,
            "rewards": True,
            "snapshot": 1,
        }

    def _advance_tree_or_world(lane_idx: int, ep: dict, ctx: dict) -> None:
        tree: WorldPuctTree = ctx["tree"]
        while tree.sim_idx < cfg.sims_per_world:
            path, act = tree.select_expansion()
            if act is None:
                leaf = path[-1]
                tree.backup(path, leaf.leaf_value)
                ep["telemetry"]["tree_sims"] += 1
                continue
            parent = path[-1]
            child_slot = tree.next_slot
            tree.next_slot += 1
            ctx["pending_path"] = path
            ctx["pending_action"] = int(act)
            ctx["pending_slot"] = child_slot
            ep["state"] = "PUCT_EXPAND"
            ep["telemetry"]["tree_expands"] += 1
            ep["telemetry"]["max_depth_seen"] = max(ep["telemetry"]["max_depth_seen"], parent.depth + 1)
            next_commands[lane_idx] = {
                "op": "restore",
                "slot": int(parent.slot_id),
                "first": int(act),
                "auto_single": int(cfg.auto_single_cap),
                "snapshot": int(child_slot),
            }
            return

        # Completed all simulations for current world w -> harvest root summary.
        q_w, n_w, d_w = tree.root_summary()
        for a in ctx["root_cands"]:
            ctx["world_q"][a].append(q_w[a])
            ctx["world_visits"][a].append(n_w[a])
            ctx["world_dead"][a].append(d_w[a])
        ep["telemetry"]["worlds_run"] += 1
        ctx["world_idx"] += 1
        if ctx["world_idx"] < cfg.worlds:
            _start_world(lane_idx, ep, ctx)
        else:
            chosen, stat = choose_from_puct_worlds(
                ctx["root_cands"],
                ctx["world_q"],
                ctx["world_visits"],
                ctx["world_dead"],
                ctx["log_priors"],
                cfg,
            )
            ctx["chosen_action"] = chosen
            ctx["choice_stat"] = stat
            ctx["search_completed"] = True
            ep["state"] = "WAIT_RESTORE"
            next_commands[lane_idx] = {"op": "restore", "slot": 0}

    t_start = time.perf_counter()
    last_hb = t_start
    done_count = 0

    while commands:
        replies = pool.call(commands)
        next_commands: dict[int, dict] = {}

        need_policy_normal: list[tuple[int, object]] = []
        need_expand_eval: list[tuple[int, object, bool]] = []      # (lane, obs, left_combat_alive)
        need_rollout_policy: list[tuple[int, object]] = []         # (lane, obs)
        need_rollout_value: list[tuple[int, object]] = []          # (lane, obs)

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
                _record_value_frame(ep, obs)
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
                    act = ctx["root_cands"][0]
                    _record_policy_frame(
                        ep,
                        ctx["root_obs"],
                        ctx["root_logits"],
                        ctx["root_greedy"],
                        act,
                        searched=False,
                    )
                    ep["state"] = "NORMAL"
                    ep["ctx"] = None
                    ep["tape"].append(act)
                    ep["decisions"] += 1
                    next_commands[i] = {"op": "step", "action": act}
                else:
                    _start_world(i, ep, ctx)

            elif st == "WAIT_WORLD_ROOT":
                ctx = ep["ctx"]
                if err is not None or obs is None or not obs_equal(ctx["root_obs"], obs):
                    # Abort search cleanly and restore root (strict NoSL invariant).
                    ctx["chosen_action"] = ctx["root_cands"][0]
                    ctx["choice_stat"] = dict(overridden=False)
                    ep["state"] = "WAIT_RESTORE"
                    next_commands[i] = {"op": "restore", "slot": 0}
                else:
                    ctx["tree"] = WorldPuctTree(
                        root_slot=1,
                        root_actions=ctx["root_cands"],
                        root_priors=ctx["root_priors"],
                        root_value=ctx["root_v"],
                        cfg=cfg,
                    )
                    _advance_tree_or_world(i, ep, ctx)

            elif st == "PUCT_EXPAND":
                ctx = ep["ctx"]
                tree: WorldPuctTree = ctx["tree"]
                rm = ctx["root_meta"]
                if err is not None or obs is None or obs.stuck:
                    tree.attach_child(
                        ctx["pending_path"],
                        ctx["pending_action"],
                        slot_id=ctx["pending_slot"],
                        actions=[],
                        priors={},
                        leaf_value=0.0,
                        terminal=True,
                        confirmed_loss=False,
                    )
                    ep["telemetry"]["tree_sims"] += 1
                    _advance_tree_or_world(i, ep, ctx)
                elif obs.done:
                    won = bool(obs.victory)
                    tree.attach_child(
                        ctx["pending_path"],
                        ctx["pending_action"],
                        slot_id=ctx["pending_slot"],
                        actions=[],
                        priors={},
                        leaf_value=1.0 if won else 0.0,
                        terminal=True,
                        confirmed_loss=not won,
                    )
                    ep["telemetry"]["tree_sims"] += 1
                    _advance_tree_or_world(i, ep, ctx)
                else:
                    check_public_obs(obs, allow_auto_steps=True)
                    left_combat = (
                        (not obs.in_combat)
                        or int(obs.floor) != rm["floor"]
                        or int(obs.act) != rm["act"]
                    )
                    if left_combat and rm["final_boss"]:
                        tree.attach_child(
                            ctx["pending_path"],
                            ctx["pending_action"],
                            slot_id=ctx["pending_slot"],
                            actions=[],
                            priors={},
                            leaf_value=1.0,
                            terminal=True,
                            confirmed_loss=False,
                        )
                        ep["telemetry"]["tree_sims"] += 1
                        _advance_tree_or_world(i, ep, ctx)
                    else:
                        need_expand_eval.append((i, obs, left_combat))

            elif st == "PUCT_ROLLOUT":
                ctx = ep["ctx"]
                tree = ctx["tree"]
                rm = ctx["root_meta"]
                auto_n = int((obs.extra or {}).get("auto_steps", 0)) if (err is None and obs is not None) else 0
                ctx["roll_steps"] += 1 + auto_n
                ep["telemetry"]["rollout_steps"] += 1

                if err is not None or obs is None or obs.stuck:
                    leaf_v = 0.0
                    tree.attach_child(
                        ctx["pending_path"],
                        ctx["pending_action"],
                        slot_id=ctx["pending_slot"],
                        actions=ctx["child_actions"],
                        priors=ctx["child_priors"],
                        leaf_value=leaf_v,
                        terminal=False,
                    )
                    ep["telemetry"]["tree_sims"] += 1
                    _advance_tree_or_world(i, ep, ctx)
                elif obs.done:
                    leaf_v = 1.0 if obs.victory else 0.0
                    tree.attach_child(
                        ctx["pending_path"],
                        ctx["pending_action"],
                        slot_id=ctx["pending_slot"],
                        actions=ctx["child_actions"],
                        priors=ctx["child_priors"],
                        leaf_value=leaf_v,
                        terminal=False,
                    )
                    ep["telemetry"]["tree_sims"] += 1
                    _advance_tree_or_world(i, ep, ctx)
                else:
                    check_public_obs(obs, allow_auto_steps=True)
                    left_combat = (
                        (not obs.in_combat)
                        or int(obs.floor) != rm["floor"]
                        or int(obs.act) != rm["act"]
                    )
                    reached_turn = (
                        cfg.rollout_stop_next_turn
                        and combat_turn(obs) >= ctx["child_turn"] + cfg.rollout_extra_turns
                    )
                    if left_combat:
                        if rm["final_boss"]:
                            tree.attach_child(
                                ctx["pending_path"],
                                ctx["pending_action"],
                                slot_id=ctx["pending_slot"],
                                actions=ctx["child_actions"],
                                priors=ctx["child_priors"],
                                leaf_value=1.0,
                                terminal=False,
                            )
                            ep["telemetry"]["tree_sims"] += 1
                            _advance_tree_or_world(i, ep, ctx)
                        else:
                            need_rollout_value.append((i, obs))
                    elif reached_turn or ctx["roll_steps"] >= cfg.leaf_rollout_steps:
                        need_rollout_value.append((i, obs))
                    elif obs.num_actions == 1:
                        next_commands[i] = {
                            "op": "step",
                            "action": 0,
                            "auto_single": int(cfg.auto_single_cap),
                        }
                    else:
                        need_rollout_policy.append((i, obs))

            elif st == "WAIT_RESTORE":
                ctx = ep["ctx"]
                if err is not None or obs is None:
                    _finish_ep(i, "engine_failed", f"restore_failed: {err}")
                    continue
                if not obs_equal(ctx["root_obs"], obs):
                    _finish_ep(i, "engine_failed", "root_obs_mismatch_after_restore")
                    continue
                ep["state"] = "WAIT_DROP"
                next_commands[i] = {"op": "drop"}

            elif st == "WAIT_DROP":
                ctx = ep["ctx"]
                ep["telemetry"]["search_ms"] += (time.perf_counter() - ctx["t0"]) * 1e3
                if ctx["choice_stat"].get("overridden"):
                    ep["telemetry"]["overrides"] += 1
                    ep["telemetry"]["overrides_by_room"][ctx["room_label"]] += 1
                act = int(ctx["chosen_action"])
                _record_policy_frame(
                    ep,
                    ctx["root_obs"],
                    ctx["root_logits"],
                    ctx["root_greedy"],
                    act,
                    searched=bool(ctx.get("search_completed", False)),
                    ctx=ctx,
                )
                ep["state"] = "NORMAL"
                ep["ctx"] = None
                ep["tape"].append(act)
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": act}

        # --- Batched GPU policy pass (NORMAL + PUCT_EXPAND combat nodes + PUCT_ROLLOUT steps) ---
        exp_combat = [(i, o) for i, o, left in need_expand_eval if not left]
        exp_exit = [(i, o) for i, o, left in need_expand_eval if left]

        all_pol_obs = (
            [o for _, o in need_policy_normal]
            + [o for _, o in exp_combat]
            + [o for _, o in need_rollout_policy]
        )
        all_pol_logits = None
        all_pol_greedy: list[int] = []
        if all_pol_obs:
            pol_pos = [to_public_position(o, allow_auto_steps=True) for o in all_pol_obs]
            all_pol_logits, all_pol_greedy = _score_and_greedy(policy, pol_pos, tolerance)

        n_norm = len(need_policy_normal)
        n_exp_c = len(exp_combat)

        # 1. Process NORMAL lanes: check trigger (+ optional root value risk gate).
        triggered_normal: list[tuple[int, object, list[int], dict[int, float], dict[int, float], np.ndarray, int]] = []
        for idx, (i, obs) in enumerate(need_policy_normal):
            ep = lane_ep[i]
            row_logits = all_pol_logits[idx, : obs.num_actions]
            greedy_a = all_pol_greedy[idx]
            if cfg.enabled and obs.in_combat and needs_puct_boundary_rescore(obs, row_logits, greedy_a, cfg, is_root=True):
                one_pos = [to_public_position(obs, allow_auto_steps=False)]
                one_logits = score_positions(policy, one_pos, p_device)
                row_logits = one_logits[0, : obs.num_actions]
                greedy_a = int(decide_band(one_logits, tolerance)[0][0])

            trig, cands, norm_p, log_p = should_trigger_puct(obs, row_logits, greedy_a, cfg)
            c_key = (int(obs.act), int(obs.floor))
            if trig and ep["combat_search_counts"][c_key] < cfg.max_searches_per_combat:
                triggered_normal.append((i, obs, cands, norm_p, log_p, row_logits, greedy_a))
            else:
                _record_policy_frame(ep, obs, row_logits, greedy_a, greedy_a, searched=False)
                ep["tape"].append(greedy_a)
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": greedy_a}

        # 2. Collect ALL frames needing EntityValueNet in ONE single GPU batch!
        #    (triggered roots + exp_exit + exp_combat when pure_puct + rollout_value leaves)
        val_obs_list: list = []
        val_tags: list[tuple[str, int]] = []  # (tag, local_idx)
        for k, (_, obs, _, _, _, _, _) in enumerate(triggered_normal):
            val_obs_list.append(obs)
            val_tags.append(("root", k))
        for k, (_, obs) in enumerate(exp_exit):
            val_obs_list.append(obs)
            val_tags.append(("exp_exit", k))
        if cfg.leaf_rollout_steps <= 0:
            for k, (_, obs) in enumerate(exp_combat):
                val_obs_list.append(obs)
                val_tags.append(("exp_combat", k))
        for k, (_, obs) in enumerate(need_rollout_value):
            val_obs_list.append(obs)
            val_tags.append(("roll_val", k))

        val_probs = _score_values_batch(value_net, val_obs_list, v_device) if (val_obs_list and value_net is not None) else None
        val_lookup: dict[tuple[str, int], np.ndarray] = {}
        if val_probs is not None:
            for row_idx, key in enumerate(val_tags):
                val_lookup[key] = val_probs[row_idx]

        # 2a. Launch triggered searches (applying value_risk_gate if configured).
        for k, (i, obs, cands, norm_p, log_p, row_logits, greedy_a) in enumerate(triggered_normal):
            ep = lane_ep[i]
            v_row = val_lookup[("root", k)]
            rm = root_combat_meta(obs)
            is_act3_boss = int(obs.act) == 2 and is_boss_combat(obs)
            if (
                cfg.value_risk_gate
                and (not is_act3_boss)
                and (
                    abs(float(v_row[1]) - cfg.risk_safe_comb_prob) < 2e-3
                    or abs(float(v_row[2]) - cfg.risk_safe_exit_hp) < 2e-3
                )
            ):
                v_row = _score_values_batch(value_net, [obs], v_device)[0]
            if (
                cfg.value_risk_gate
                and (not is_act3_boss)
                and float(v_row[1]) >= cfg.risk_safe_comb_prob
                and float(v_row[2]) >= cfg.risk_safe_exit_hp
            ):
                ep["telemetry"]["risk_skipped"] += 1
                act = cands[0]
                _record_policy_frame(ep, obs, row_logits, greedy_a, act, searched=False)
                ep["tape"].append(act)
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": act}
                continue

            # Batch-1 canonical root priors/value for 100% batch-order invariance (~0.3 ms/search).
            one_pos = [to_public_position(obs, allow_auto_steps=False)]
            one_logits = score_positions(policy, one_pos, p_device)[0, : obs.num_actions]
            one_greedy = int(decide_band(one_logits[None, :], tolerance)[0][0])
            trig_1, cands, norm_p, log_p = should_trigger_puct(obs, one_logits, one_greedy, cfg)
            if not trig_1:
                _record_policy_frame(ep, obs, one_logits, one_greedy, one_greedy, searched=False)
                ep["tape"].append(one_greedy)
                ep["decisions"] += 1
                next_commands[i] = {"op": "step", "action": one_greedy}
                continue
            v_row = _score_values_batch(value_net, [obs], v_device)[0]

            c_key = (int(obs.act), int(obs.floor))
            ep["combat_search_counts"][c_key] += 1
            s_idx = ep["telemetry"]["searches"]
            ep["telemetry"]["searches"] += 1
            w_seeds = derive_world_seeds(cfg.seed_base, s_idx, ep["decisions"], cfg.worlds)
            root_v = combat_leaf_value(v_row, final_boss=rm["final_boss"], comb_blend=cfg.comb_blend)
            ep["state"] = "WAIT_SNAP"
            ep["ctx"] = dict(
                t0=time.perf_counter(),
                root_obs=obs,
                root_logits=one_logits,
                root_greedy=one_greedy,
                root_meta=rm,
                room_label=f"act{int(obs.act) + 1}_{room_kind_name(obs)}",
                root_cands=cands,
                root_priors=norm_p,
                log_priors=log_p,
                root_v=root_v,
                world_seeds=w_seeds,
                world_idx=0,
                world_q={a: [] for a in cands},
                world_visits={a: [] for a in cands},
                world_dead={a: [] for a in cands},
                tree=None,
                chosen_action=cands[0],
                choice_stat=dict(overridden=False),
                search_completed=False,
            )
            next_commands[i] = {"op": "snapshot", "slot": 0}

        # 2b. Process combat-exit expansions.
        for k, (i, _obs) in enumerate(exp_exit):
            ep = lane_ep[i]
            ctx = ep["ctx"]
            tree = ctx["tree"]
            v_row = val_lookup[("exp_exit", k)]
            leaf_v = float(np.clip(v_row[0], 0.0, 1.0))
            tree.attach_child(
                ctx["pending_path"],
                ctx["pending_action"],
                slot_id=ctx["pending_slot"],
                actions=[],
                priors={},
                leaf_value=leaf_v,
                terminal=True,
                confirmed_loss=False,
            )
            ep["telemetry"]["tree_sims"] += 1
            _advance_tree_or_world(i, ep, ctx)

        # 2c. Process in-combat expansions (pure V_phi OR start short turn rollout).
        for k, (i, obs) in enumerate(exp_combat):
            ep = lane_ep[i]
            ctx = ep["ctx"]
            tree = ctx["tree"]
            rm = ctx["root_meta"]
            pol_idx = n_norm + k
            row_logits = all_pol_logits[pol_idx, : obs.num_actions]
            greedy_a = all_pol_greedy[pol_idx]
            if needs_puct_boundary_rescore(obs, row_logits, greedy_a, cfg, is_root=False):
                one_pos = [to_public_position(obs, allow_auto_steps=True)]
                one_logits = score_positions(policy, one_pos, p_device)
                row_logits = one_logits[0, : obs.num_actions]
                greedy_a = int(decide_band(one_logits, tolerance)[0][0])
            c_actions, c_priors, _, _ = shortlist_puct_actions(
                obs,
                row_logits,
                greedy_a,
                top_k=cfg.branch_top_k,
                min_prob=cfg.branch_min_prob,
                always_keep_second=False,
            )

            if cfg.leaf_rollout_steps <= 0:
                v_row = val_lookup[("exp_combat", k)]
                leaf_v = combat_leaf_value(v_row, final_boss=rm["final_boss"], comb_blend=cfg.comb_blend)
                tree.attach_child(
                    ctx["pending_path"],
                    ctx["pending_action"],
                    slot_id=ctx["pending_slot"],
                    actions=c_actions,
                    priors=c_priors,
                    leaf_value=leaf_v,
                    terminal=False,
                )
                ep["telemetry"]["tree_sims"] += 1
                _advance_tree_or_world(i, ep, ctx)
            else:
                ctx["child_actions"] = c_actions
                ctx["child_priors"] = c_priors
                ctx["child_turn"] = combat_turn(obs)
                ctx["roll_steps"] = 0
                guard = CombatStallGuard(SIM_GUARD_CFG)
                ctx["sim_guard"] = guard
                _, mode = guard.filter_scores(obs, row_logits)
                if mode is not None:
                    one_pos = [to_public_position(obs, allow_auto_steps=True)]
                    one_row = score_positions(policy, one_pos, p_device)[0, : obs.num_actions]
                    adj_one, _ = guard.filter_scores(obs, one_row)
                    act = int(decide_band(adj_one[None, :], tolerance)[0][0])
                else:
                    act = greedy_a
                guard.record_action(obs, act, raw_choice=greedy_a, trigger=mode)
                ep["state"] = "PUCT_ROLLOUT"
                next_commands[i] = {
                    "op": "step",
                    "action": int(act),
                    "auto_single": int(cfg.auto_single_cap),
                }

        # 2d. Continue hybrid rollouts.
        for k, (i, obs) in enumerate(need_rollout_policy):
            ep = lane_ep[i]
            ctx = ep["ctx"]
            pol_idx = n_norm + n_exp_c + k
            row_logits = all_pol_logits[pol_idx, : obs.num_actions]
            greedy_a = all_pol_greedy[pol_idx]
            guard = ctx["sim_guard"]
            _, mode = guard.filter_scores(obs, row_logits)
            if mode is not None:
                one_pos = [to_public_position(obs, allow_auto_steps=True)]
                one_row = score_positions(policy, one_pos, p_device)[0, : obs.num_actions]
                adj_one, _ = guard.filter_scores(obs, one_row)
                act = int(decide_band(adj_one[None, :], tolerance)[0][0])
            else:
                act = greedy_a
            guard.record_action(obs, act, raw_choice=greedy_a, trigger=mode)
            next_commands[i] = {
                "op": "step",
                "action": int(act),
                "auto_single": int(cfg.auto_single_cap),
            }

        # 2e. Finish hybrid rollouts with batched EntityValueNet leaf evaluation.
        for k, (i, obs) in enumerate(need_rollout_value):
            ep = lane_ep[i]
            ctx = ep["ctx"]
            tree = ctx["tree"]
            rm = ctx["root_meta"]
            v_row = val_lookup[("roll_val", k)]
            left_combat = (
                (not obs.in_combat)
                or int(obs.floor) != rm["floor"]
                or int(obs.act) != rm["act"]
            )
            if left_combat:
                leaf_v = 1.0 if rm["final_boss"] else float(np.clip(v_row[0], 0.0, 1.0))
            else:
                leaf_v = combat_leaf_value(v_row, final_boss=rm["final_boss"], comb_blend=cfg.comb_blend)
            tree.attach_child(
                ctx["pending_path"],
                ctx["pending_action"],
                slot_id=ctx["pending_slot"],
                actions=ctx["child_actions"],
                priors=ctx["child_priors"],
                leaf_value=leaf_v,
                terminal=False,
            )
            ep["telemetry"]["tree_sims"] += 1
            _advance_tree_or_world(i, ep, ctx)

        commands = next_commands
        if heartbeat_s > 0 and (time.perf_counter() - last_hb) >= heartbeat_s:
            last_hb = time.perf_counter()
            wins = sum(1 for r in results if r is not None and r["run"]["outcome"] == "won")
            print(
                f"[puct {heartbeat_tag}] done={done_count}/{n_total} won={wins} elapsed={last_hb - t_start:.1f}s",
                flush=True,
            )

    return [r for r in results if r is not None]
