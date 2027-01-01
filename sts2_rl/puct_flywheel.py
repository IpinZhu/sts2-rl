"""Stage 1 Combat AlphaZero Self-Bootstrap Flywheel (Strictly-NoSL, Zero External Teacher).

Turns verified Multi-Step PIMC-PUCT Boss search gains into permanent 1x pure-policy
upgrades (`pi_k -> pi_{k+1}`) and recalibrated public value networks (`V_k -> V_{k+1}`):
  1. Counterfactual Outcome Filtering: on each training seed, runs both frozen `pi_k`
     and Boss-only PIMC-PUCT (`all_boss_turn` / `all_boss_deep`), strictly rejecting
     false-positive search regressions (`Policy won & PUCT lost`) while highlighting
     verified whole-run flips, Boss flips, and high-HP Boss saves.
  2. Empirical-Bayes Shrunk MPO Soft-Q Targets: tilts `pi_k`'s tactical group priors
     by James-Stein shrunk paired CRN world Q advantages `exp(Delta_tilde / tau_Q)`,
     preserving identical-card symmetry, tail probability mass, and bounded KL drift
     (zero destructive 1-hot hard targets).
  3. Anchor & Value Extraction: packs exact `pi_k` soft targets on non-Boss A10 + A0
     anchor trajectories AND extracts calibrated 4-head value shards directly from
     the same PUCT rollouts for zero-extra-cost `PublicValue` refitting.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import torch

from .entity_student import PublicPosition
from .local_core import NORMAL_OUTCOMES, assert_disjoint_seeds


FLYWHEEL_STRATA = (
    "a10_boss_flip",
    "a10_boss_confirm",
    "a10_nonboss_anchor",
    "a0_anchor",
)


@dataclass(frozen=True)
class MpoTargetConfig:
    """Hyperparameters for Empirical-Bayes shrunk MPO soft-Q reverse distillation."""

    tau_q: float = 0.040
    tau_q_flip: float = 0.028
    delta_clip: float = 0.25
    shrink_eps: float = 1e-6
    override_margin: float = 0.12
    override_min_share: float = 0.52
    override_max_share: float = 0.85
    hp_save_threshold: float = 0.08
    flip_override_weight: float = 2.5
    flip_search_weight: float = 1.5
    confirm_search_weight: float = 1.0
    anchor_weight: float = 1.0


def _kl_pq(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * (np.log(p) - np.log(q))))


def build_mpo_soft_target(
    policy_probs: np.ndarray,
    root_cands: list[int],
    action_groups: list[int],
    world_q: dict[int, list[float]],
    chosen_action: int,
    *,
    overridden: bool = False,
    verified_flip: bool = False,
    cfg: MpoTargetConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Construct KL-regularized MPO Boltzmann soft-Q target over all legal actions.

    Preserves:
      - Exact probability mass on non-shortlisted tail actions (`action_groups[a] == -1`).
      - Exact within-group relative probabilities across publicly identical cards/targets.
      - Empirical-Bayes shrinkage so noisy world differences shrink smoothly to `policy_probs`.
      - Smooth verified-override margin on confirmed counterfactual flips so greedy argmax
        cleanly flips to the winning Boss move without collapsing to a degenerate 1-hot.
    """
    cfg = cfg or MpoTargetConfig()
    probs = np.asarray(policy_probs, dtype=np.float64)
    n = len(probs)
    if n < 2 or not np.isfinite(probs).all() or probs.sum() <= 0.0:
        raise ValueError("Invalid policy_probs supplied to build_mpo_soft_target")
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / probs.sum()

    if len(root_cands) < 2 or len(action_groups) != n:
        return probs.astype(np.float32), dict(kl_to_prior=0.0, argmax_flipped=False, max_shrunk_delta=0.0)

    base = int(root_cands[0])
    base_arr = np.asarray(world_q.get(base, []), dtype=np.float64)
    w_count = len(base_arr)
    if w_count == 0:
        return probs.astype(np.float32), dict(kl_to_prior=0.0, argmax_flipped=False, max_shrunk_delta=0.0)

    # Map each representative in root_cands to its member legal indices.
    members: dict[int, list[int]] = {int(r): [] for r in root_cands}
    for a_idx, rep in enumerate(action_groups):
        rep_i = int(rep)
        if rep_i in members:
            members[rep_i].append(a_idx)

    # Ensure every shortlisted rep owns at least itself if grouping missed it.
    for r in root_cands:
        ri = int(r)
        if not members[ri] and 0 <= ri < n:
            members[ri].append(ri)

    group_prior: dict[int, float] = {int(r): float(sum(probs[a] for a in members[int(r)])) for r in root_cands}
    shortlist_mass = float(sum(group_prior.values()))
    if shortlist_mass <= 1e-9:
        return probs.astype(np.float32), dict(kl_to_prior=0.0, argmax_flipped=False, max_shrunk_delta=0.0)

    # Empirical-Bayes shrunk paired CRN advantage relative to base greedy action.
    shrunk_deltas: dict[int, float] = {base: 0.0}
    for r in root_cands[1:]:
        ri = int(r)
        q_arr = np.asarray(world_q.get(ri, []), dtype=np.float64)
        if len(q_arr) != w_count:
            shrunk_deltas[ri] = 0.0
            continue
        diff = q_arr - base_arr
        mean_d = float(diff.mean())
        if w_count >= 2:
            se_d = float(diff.std(ddof=1) / math.sqrt(w_count))
            shrink = (mean_d * mean_d) / (mean_d * mean_d + se_d * se_d + cfg.shrink_eps)
        else:
            shrink = 0.5
        sd = float(np.clip(mean_d * shrink, -cfg.delta_clip, cfg.delta_clip))
        shrunk_deltas[ri] = sd

    tau = cfg.tau_q_flip if (verified_flip and overridden) else cfg.tau_q
    tau = max(1e-4, float(tau))
    reps = [int(r) for r in root_cands]
    scores = np.array(
        [math.log(max(group_prior[r], 1e-8)) + shrunk_deltas[r] / tau for r in reps],
        dtype=np.float64,
    )
    scores -= float(np.max(scores))
    exps = np.exp(scores)
    rel = exps / float(np.sum(exps))
    new_group_mass = {r: float(shortlist_mass * rel[idx]) for idx, r in enumerate(reps)}

    # Verified positive override guarantee: ensure the winning Boss move cleanly leads greedy.
    chosen_i = int(chosen_action)
    if verified_flip and overridden and chosen_i in new_group_mass and chosen_i != base:
        cur_c = new_group_mass[chosen_i]
        cur_b = new_group_mass[base]
        min_needed = max(cur_b + cfg.override_margin * shortlist_mass, cfg.override_min_share * shortlist_mass)
        desired = min(cfg.override_max_share * shortlist_mass, max(cur_c, min_needed))
        if desired > cur_c + 1e-9:
            rem_old = shortlist_mass - cur_c
            rem_new = shortlist_mass - desired
            new_group_mass[chosen_i] = desired
            others = [r for r in reps if r != chosen_i]
            if rem_old > 1e-12:
                scale = rem_new / rem_old
                for r in others:
                    new_group_mass[r] *= scale
            elif others:
                each = rem_new / len(others)
                for r in others:
                    new_group_mass[r] = each

    # Project group probabilities back onto individual legal actions.
    target = probs.copy()
    for r in reps:
        m_list = members[r]
        gp_old = group_prior[r]
        gp_new = new_group_mass[r]
        if gp_old > 1e-12:
            scale = gp_new / gp_old
            for a in m_list:
                target[a] = probs[a] * scale
        else:
            each = gp_new / max(1, len(m_list))
            for a in m_list:
                target[a] = each

    target = np.clip(target, 0.0, 1.0)
    t_sum = float(target.sum())
    if t_sum <= 0.0 or not np.isfinite(target).all():
        return probs.astype(np.float32), dict(kl_to_prior=0.0, argmax_flipped=False, max_shrunk_delta=0.0)
    target /= t_sum

    old_best = int(np.argmax(probs))
    new_best = int(np.argmax(target))
    diag = dict(
        kl_to_prior=_kl_pq(target, probs),
        argmax_flipped=bool(action_groups[new_best] != action_groups[old_best]),
        max_shrunk_delta=float(max(shrunk_deltas.values())),
        target_chosen_prob=float(new_group_mass.get(chosen_i, target[chosen_i] if 0 <= chosen_i < n else 0.0)),
    )
    return target.astype(np.float32), diag


def extract_counterfactual_policy_samples(
    policy_ep: dict | None,
    puct_ep: dict,
    *,
    ascension: int,
    cfg: MpoTargetConfig | None = None,
) -> tuple[list[tuple[dict, PublicPosition, torch.Tensor]], Counter]:
    """Build counterfactual-filtered `(meta, PublicPosition, target_probs)` records for one seed.

    Rules (Strict NoSL, zero external teacher):
      - A0 anchor (`ascension == 0`): records exact `pi_k` soft targets on normal-outcome runs
        under stratum `a0_anchor`.
      - A10 (`ascension >= 10`): pairs `policy_ep` and `puct_ep` on the same seed:
          * `Policy won & PUCT lost` (search regression): STRICTLY rejects PUCT's overrides and
            anchors on `policy_ep`'s winning trajectory (if traced) under `a10_nonboss_anchor`
            and `a10_boss_confirm` with exact `pi_k` probabilities.
          * `PUCT won & Policy lost` (whole-run flip): marks all searched Boss frames on won
            Boss acts as verified flips (`a10_boss_flip`, MPO soft-Q + override guarantee),
            unsearched Boss frames as `a10_boss_confirm`, non-Boss frames as `a10_nonboss_anchor`.
          * `Both won`: Boss acts where PUCT saved >= `hp_save_threshold` max HP become
            `a10_boss_flip`; other Boss acts get smooth EB-shrunk MPO (`a10_boss_confirm`);
            non-Boss frames become `a10_nonboss_anchor`.
          * `Both lost`: rescues verified Act 1/2 Boss flips (`puct_bo.won and not pol_bo.won`)
            into `a10_boss_flip`; skips losing Boss fights and losing trajectories.
    """
    cfg = cfg or MpoTargetConfig()
    stats = Counter()
    samples: list[tuple[dict, PublicPosition, torch.Tensor]] = []
    seed = str(puct_ep["run"]["seed"])
    puct_status = puct_ep["run"]["outcome"]

    if ascension == 0:
        if puct_status not in NORMAL_OUTCOMES:
            stats["skipped_nonnormal"] += 1
            return samples, stats
        for rec in puct_ep.get("policy_trace") or []:
            tgt = torch.from_numpy(np.asarray(rec["policy_probs"], dtype=np.float32).copy())
            meta = dict(
                seed=seed,
                ascension=0,
                stratum="a0_anchor",
                weight=float(cfg.anchor_weight),
                act=int(rec["act"]),
                floor=int(rec["floor"]),
                room=int(rec["room"]),
                searched=False,
                overridden=False,
                verified_flip=False,
                kl_to_prior=0.0,
            )
            samples.append((meta, rec["pos"], tgt))
            stats["stratum:a0_anchor"] += 1
        return samples, stats

    # A10 counterfactual pairing.
    if puct_status not in NORMAL_OUTCOMES:
        stats["skipped_nonnormal"] += 1
        return samples, stats
    pol_status = policy_ep["run"]["outcome"] if policy_ep is not None else "lost"
    pol_won = pol_status == "won"
    puct_won = puct_status == "won"

    if pol_won and not puct_won:
        stats["ep_rejected_regression"] += 1
        # Keep Policy's winning trace as pure anchor if available; NEVER train on regressed PUCT.
        for rec in (policy_ep.get("policy_trace") or []) if policy_ep is not None else []:
            tgt = torch.from_numpy(np.asarray(rec["policy_probs"], dtype=np.float32).copy())
            stratum = "a10_boss_confirm" if (rec["in_combat"] and rec["room"] == 3) else "a10_nonboss_anchor"
            meta = dict(
                seed=seed,
                ascension=int(ascension),
                stratum=stratum,
                weight=float(cfg.anchor_weight),
                act=int(rec["act"]),
                floor=int(rec["floor"]),
                room=int(rec["room"]),
                searched=False,
                overridden=False,
                verified_flip=False,
                kl_to_prior=0.0,
            )
            samples.append((meta, rec["pos"], tgt))
            stats[f"stratum:{stratum}"] += 1
        return samples, stats

    puct_bo = puct_ep.get("boss_outcomes") or {}
    pol_bo = (policy_ep.get("boss_outcomes") or {}) if policy_ep is not None else {}

    if puct_won and not pol_won:
        stats["ep_whole_run_flip"] += 1
    elif puct_won and pol_won:
        stats["ep_both_won"] += 1
    else:
        stats["ep_both_lost"] += 1

    # Determine per-Boss counterfactual tier for Acts 1, 2, 3.
    boss_tier: dict[int, str] = {}
    for b_act in (1, 2, 3):
        pu_b = puct_bo.get(b_act)
        po_b = pol_bo.get(b_act)
        pu_b_won = bool(pu_b and pu_b.get("won"))
        po_b_won = bool(po_b and po_b.get("won"))
        if not pu_b_won:
            boss_tier[b_act] = "skip"
            continue
        if (puct_won and not pol_won) or (not po_b_won):
            boss_tier[b_act] = "flip"
            stats[f"boss_flip_act{b_act}"] += 1
        elif puct_won and po_b is not None and (float(pu_b.get("exit_hp", 0.0)) - float(po_b.get("exit_hp", 0.0)) >= cfg.hp_save_threshold):
            boss_tier[b_act] = "flip"
            stats[f"boss_hpsave_act{b_act}"] += 1
        elif puct_won:
            boss_tier[b_act] = "confirm"
        else:
            boss_tier[b_act] = "skip"

    for rec in puct_ep.get("policy_trace") or []:
        act = int(rec["act"])
        room = int(rec["room"])
        in_c = bool(rec["in_combat"])
        is_boss = in_c and room == 3
        probs = np.asarray(rec["policy_probs"], dtype=np.float32)

        if is_boss:
            tier = boss_tier.get(act, "skip")
            if tier == "skip":
                stats["skipped_lost_boss"] += 1
                continue
            searched = bool(rec.get("searched", False))
            overridden = bool(rec.get("overridden", False))
            if searched:
                verified_flip = tier == "flip"
                tgt_np, diag = build_mpo_soft_target(
                    probs,
                    rec["root_cands"],
                    rec["action_groups"],
                    rec["world_q"],
                    int(rec["chosen_action"]),
                    overridden=overridden,
                    verified_flip=verified_flip,
                    cfg=cfg,
                )
                stratum = "a10_boss_flip" if verified_flip else "a10_boss_confirm"
                if verified_flip:
                    weight = cfg.flip_override_weight if overridden else cfg.flip_search_weight
                else:
                    weight = cfg.confirm_search_weight
                meta = dict(
                    seed=seed,
                    ascension=int(ascension),
                    stratum=stratum,
                    weight=float(weight),
                    act=act,
                    floor=int(rec["floor"]),
                    room=room,
                    searched=True,
                    overridden=overridden,
                    verified_flip=verified_flip,
                    kl_to_prior=float(diag["kl_to_prior"]),
                    argmax_flipped=bool(diag["argmax_flipped"]),
                )
                samples.append((meta, rec["pos"], torch.from_numpy(tgt_np)))
                stats[f"stratum:{stratum}"] += 1
                if overridden:
                    stats[f"overridden:{stratum}"] += 1
                if diag["argmax_flipped"]:
                    stats[f"argmax_flipped:{stratum}"] += 1
            else:
                # Unsearched Boss frame on a winning Boss fight -> preserve pi_k anchor.
                stratum = "a10_boss_confirm"
                meta = dict(
                    seed=seed,
                    ascension=int(ascension),
                    stratum=stratum,
                    weight=float(cfg.anchor_weight),
                    act=act,
                    floor=int(rec["floor"]),
                    room=room,
                    searched=False,
                    overridden=False,
                    verified_flip=False,
                    kl_to_prior=0.0,
                )
                samples.append((meta, rec["pos"], torch.from_numpy(probs.copy())))
                stats[f"stratum:{stratum}"] += 1
        else:
            # Anchor non-Boss states strictly from winning runs so we never anchor losing paths.
            if not puct_won:
                continue
            meta = dict(
                seed=seed,
                ascension=int(ascension),
                stratum="a10_nonboss_anchor",
                weight=float(cfg.anchor_weight),
                act=act,
                floor=int(rec["floor"]),
                room=room,
                searched=False,
                overridden=False,
                verified_flip=False,
                kl_to_prior=0.0,
            )
            samples.append((meta, rec["pos"], torch.from_numpy(probs.copy())))
            stats["stratum:a10_nonboss_anchor"] += 1

    return samples, stats


def extract_value_entries_from_trace(
    ep: dict,
    *,
    ascension: int,
    source_code: int = 0,
) -> list[tuple]:
    """Convert `ep['value_trace']` into `pack_value_shard` entry tuples (strictly normal outcomes)."""
    status = ep["run"]["outcome"]
    if status not in NORMAL_OUTCOMES:
        return []
    won_run = 1.0 if status == "won" else 0.0
    max_act0 = int(ep["run"]["act"])
    seed = str(ep["run"]["seed"])
    entries = []
    for rec in ep.get("value_trace") or []:
        act0 = int(rec["act0"])
        room = int(rec["room"])
        in_c = bool(rec["in_combat"])
        reach_next = 1.0 if (won_run > 0.5 or max_act0 > act0) else 0.0
        wc = rec.get("win_combat")
        ehp = rec.get("exit_hp")
        if in_c and wc is not None:
            t_cmb = float(wc)
            m_cmb = 1.0
        else:
            t_cmb = 0.0
            m_cmb = 0.0
        if in_c and wc is not None and float(wc) > 0.5 and ehp is not None:
            t_hp = float(ehp)
            m_hp = 1.0
        else:
            t_hp = 0.0
            m_hp = 0.0
        entries.append(
            (
                rec["state"],
                (won_run, t_cmb, t_hp, reach_next),
                (1.0, m_cmb, m_hp, 1.0),
                int(ascension),
                int(room),
                int(source_code),
                seed,
            )
        )
    return entries


def make_seeds(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i:06X}" for i in range(count)]


def flywheel_seed_namespaces(round_idx: int) -> dict[str, list[str]]:
    """Allocate strictly disjoint seed families for Flywheel round `round_idx` (1, 2, ...)."""
    if round_idx < 1 or round_idx > 9:
        raise ValueError(f"round_idx must be in 1..9, got {round_idx}")
    tag = f"LP{round_idx}"
    return dict(
        gate_a10=make_seeds(f"{tag}G", 256),            # Boss-preset gate + Stage 2 A10 greedy validation
        train_a10=make_seeds(f"{tag}T", 1024),          # 4 x 256 counterfactual Boss-PUCT collection
        anchor_a0=make_seeds(f"{tag}A", 256),           # A0 anchor collection
        valid_a0=make_seeds(f"{tag}V", 128),            # Stage 2 A0 retention validation
        val_selfplay_a10=make_seeds(f"{tag}S", 1536),   # Fast pure-greedy pi_{k+1} A10 rollouts for Value Refit
        val_selfplay_a0=make_seeds(f"{tag}R", 384),     # Fast pure-greedy pi_{k+1} A0 rollouts for Value Refit
        blind_a10=make_seeds(f"{tag}E", 1024),          # Stage 3 strictly unseen blind A10 eval
        blind_a0=make_seeds(f"{tag}C", 512),            # Stage 3 strictly unseen blind A0 eval
    )


def all_prior_flywheel_excluded_seeds(round_idx: int, prior_sets: Iterable[Iterable[str]] = ()) -> set[str]:
    """Union of all prior namespaces (including RQ2 PUCT `LPP*` and earlier Flywheel rounds)."""
    out: set[str] = set()
    for s in prior_sets:
        out.update(s)
    # Always exclude RQ2 Stage 2 PUCT namespaces.
    for pfx, cnt in (("LPPK", 64), ("LPPE", 512), ("LPPC", 512)):
        out.update(make_seeds(pfx, cnt))
    # Exclude all earlier flywheel rounds 1 .. round_idx - 1.
    for r in range(1, round_idx):
        for seq in flywheel_seed_namespaces(r).values():
            out.update(seq)
    return out


def verify_flywheel_disjoint(round_idx: int, prior_sets: Iterable[Iterable[str]] = ()) -> dict[str, list[str]]:
    """Return namespaces for `round_idx` after asserting zero overlap internally and historically."""
    ns = flywheel_seed_namespaces(round_idx)
    prior = all_prior_flywheel_excluded_seeds(round_idx, prior_sets)
    assert_disjoint_seeds(prior, *ns.values())
    return ns
