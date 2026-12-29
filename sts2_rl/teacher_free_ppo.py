"""Strictly teacher-free online whole-game PPO with Group-RLOO + Dual-Clock GAE.

Designed for warm-started EntityStudent checkpoints under strict NoSL (Format-28
public observations only):
  - Leaves `EntityStudent` architecture and `state_dict` keys 100% untouched.
  - Attaches an independent detached public Value Head (`P(win | o_t)` via BCE)
    so critic fitting never corrupts the pretrained entity attention trunk.
  - Combines same-seed `G`-rollout leave-one-out / group-mean baseline (`RLOO`,
    exact zero-mean shared-prefix cancellation) with Dual-Clock GAE (`online_ppo`)
    for long-horizon whole-game credit assignment (combat + strategic).
  - Anchors policy updates to the frozen initial *student* checkpoint via gentle
    reverse KL (`KL(pi_theta || pi_ref)` on raw legal logits) — zero teacher model
    loaded or queried anywhere.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .entity_student import EntityStudent, PublicPosition, collate_public, public_position
from .local_core import NORMAL_OUTCOMES
from .online_ppo import Decision, dual_clock_advantages


class EntityActorCritic(nn.Module):
    """Wrap an EntityStudent with a detached strictly-NoSL public Value Head."""

    def __init__(self, policy: EntityStudent):
        super().__init__()
        self.policy = policy
        w = int(policy.width)
        self.value = nn.Sequential(
            nn.Linear(w, 2 * w),
            nn.LayerNorm(2 * w),
            nn.GELU(),
            nn.Linear(2 * w, w),
            nn.GELU(),
            nn.Linear(w, 1),
        )
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self, *batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []
        handle = self.policy.pool.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output)
        )
        try:
            logits = self.policy(*batch)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected 1 entity pool call, got {len(captured)}")
        v_logits = self.value(captured[0].detach()).squeeze(-1)
        v_probs = torch.sigmoid(v_logits)
        return logits, v_logits, v_probs


@dataclass
class StepRecord:
    position: PublicPosition
    action: int
    old_logp: float
    old_value: float
    in_combat: bool
    act: int
    floor: int


@dataclass
class EpisodeRollout:
    seed: str
    ascension: int
    rollout_idx: int
    outcome: str
    reason: str
    act: int
    floor: int
    decisions: int
    steps: list[StepRecord]


@dataclass
class TrainingSample:
    step: StepRecord
    target: float
    advantage: float
    ascension: int


def reverse_kl(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    legal: torch.Tensor,
) -> torch.Tensor:
    """Return KL(pi_policy || pi_reference) per row over legal actions (raw T=1 logits)."""
    pol_logp = policy_logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
    ref_logp = reference_logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
    pol_p = pol_logp.exp().masked_fill(~legal, 0.0)
    diff = (pol_logp - ref_logp).masked_fill(~legal, 0.0)
    return (pol_p * diff).sum(dim=-1).clamp_min(0.0)


def dual_clock_episode_gae(
    steps: list[StepRecord],
    terminal_win: float,
    *,
    combat_lambda: float,
    strategic_lambda: float,
) -> list[float]:
    """Compute whole-game Dual-Clock GAE (gamma=1.0, terminal reward at last step)."""
    if not steps:
        return []
    n = len(steps)
    decisions = [
        Decision(
            position=None,
            action=s.action,
            logp=s.old_logp,
            value=s.old_value,
            reward=terminal_win if i == n - 1 else 0.0,
            in_combat=s.in_combat,
        )
        for i, s in enumerate(steps)
    ]
    return dual_clock_advantages(decisions, 0.0, combat_lambda, strategic_lambda)


def compute_hybrid_advantages(
    episodes: list[EpisodeRollout],
    *,
    w_rloo_a10: float = 0.60,
    w_gae_a10: float = 0.40,
    w_rloo_a0: float = 1.00,
    w_gae_a0: float = 0.00,
    combat_lambda: float = 0.97,
    strategic_lambda: float = 0.99,
    advantage_min_std: float = 0.15,
    advantage_clip: float = 4.0,
) -> tuple[list[TrainingSample], dict]:
    """Build zero-centered hybrid Group-RLOO + Dual-Clock GAE training samples.

    Non-normal episodes (`truncated`, `engine_failed`) are strictly excluded so
    engine errors or decision-limit truncations are never conflated with losses.
    RMS (zero-centered) per-category scaling preserves exact shared-prefix
    cancellation (`sum_g (R_g - R_bar) == 0`) and eliminates episode-length bias.
    """
    normal_eps: list[EpisodeRollout] = []
    excluded = Counter()
    for ep in episodes:
        if ep.outcome in NORMAL_OUTCOMES:
            if ep.steps:
                normal_eps.append(ep)
        else:
            excluded[ep.outcome] += 1

    groups: dict[tuple[int, str], list[EpisodeRollout]] = defaultdict(list)
    for ep in normal_eps:
        groups[(ep.ascension, ep.seed)].append(ep)

    raw_items: list[tuple[StepRecord, float, float, int]] = []
    group_stats = {0: Counter(), 10: Counter()}
    ep_outcomes = {0: Counter(), 10: Counter()}
    brier_terms: dict[int, list[float]] = {0: [], 10: []}
    bce_terms: dict[int, list[float]] = {0: [], 10: []}

    for (asc, _seed), grp in groups.items():
        targets = [1.0 if e.outcome == "won" else 0.0 for e in grp]
        mean_r = sum(targets) / len(targets)
        k = len(grp)
        bucket = 10 if asc >= 10 else 0
        group_stats[bucket]["total"] += 1
        if 0.0 < mean_r < 1.0:
            group_stats[bucket]["split"] += 1
        elif mean_r == 1.0:
            group_stats[bucket]["all_win"] += 1
        else:
            group_stats[bucket]["all_loss"] += 1

        for ep, target in zip(grp, targets, strict=True):
            ep_outcomes[bucket][ep.outcome] += 1
            rloo = (target - mean_r) if k >= 2 else 0.0
            gae_list = dual_clock_episode_gae(
                ep.steps,
                target,
                combat_lambda=combat_lambda,
                strategic_lambda=strategic_lambda,
            )
            if bucket == 10:
                use_rloo = w_rloo_a10 if k >= 2 else 0.0
                use_gae = w_gae_a10 if k >= 2 else 1.0
            else:
                use_rloo = w_rloo_a0 if k >= 2 else 0.0
                use_gae = w_gae_a0
            for step, gae_val in zip(ep.steps, gae_list, strict=True):
                raw_adv = use_rloo * rloo + use_gae * gae_val
                raw_items.append((step, target, float(raw_adv), asc))
                p = min(max(step.old_value, 1e-6), 1.0 - 1e-6)
                brier_terms[bucket].append((p - target) ** 2)
                bce_terms[bucket].append(-(target * math.log(p) + (1.0 - target) * math.log(1.0 - p)))

    combat_vals = [a for s, _t, a, _asc in raw_items if s.in_combat]
    noncombat_vals = [a for s, _t, a, _asc in raw_items if not s.in_combat]
    combat_rms = math.sqrt(sum(v * v for v in combat_vals) / len(combat_vals)) if combat_vals else 0.0
    noncombat_rms = math.sqrt(sum(v * v for v in noncombat_vals) / len(noncombat_vals)) if noncombat_vals else 0.0
    combat_div = max(combat_rms, advantage_min_std)
    noncombat_div = max(noncombat_rms, advantage_min_std)

    samples: list[TrainingSample] = []
    for step, target, raw_adv, asc in raw_items:
        div = combat_div if step.in_combat else noncombat_div
        scaled = raw_adv / div
        if advantage_clip > 0:
            scaled = max(-advantage_clip, min(advantage_clip, scaled))
        samples.append(TrainingSample(step=step, target=target, advantage=scaled, ascension=asc))

    def _win_rate(c: Counter) -> float:
        tot = c["won"] + c["lost"]
        return 100.0 * c["won"] / tot if tot else 0.0

    stats = dict(
        completed_a10=ep_outcomes[10]["won"] + ep_outcomes[10]["lost"],
        won_a10=ep_outcomes[10]["won"],
        win_rate_a10_pp=_win_rate(ep_outcomes[10]),
        completed_a0=ep_outcomes[0]["won"] + ep_outcomes[0]["lost"],
        won_a0=ep_outcomes[0]["won"],
        win_rate_a0_pp=_win_rate(ep_outcomes[0]),
        excluded=dict(excluded),
        groups_a10=dict(group_stats[10]),
        groups_a0=dict(group_stats[0]),
        total_samples=len(samples),
        combat_samples=len(combat_vals),
        noncombat_samples=len(noncombat_vals),
        combat_rms=combat_rms,
        noncombat_rms=noncombat_rms,
        critic_brier_a10=float(np.mean(brier_terms[10])) if brier_terms[10] else None,
        critic_bce_a10=float(np.mean(bce_terms[10])) if bce_terms[10] else None,
        critic_brier_a0=float(np.mean(brier_terms[0])) if brier_terms[0] else None,
    )
    return samples, stats


def micro_indices(
    samples: list[TrainingSample],
    indices: Iterable[int],
    *,
    max_items: int = 32,
    max_cells: int = 2_000_000,
):
    """Split a minibatch into sequence-padded microbatches bounded by O(B * L^2)."""
    group: list[int] = []
    longest = 0
    for idx in indices:
        length = len(samples[idx].step.position.tok_ints)
        proposal = max(longest, length)
        if group and (len(group) >= max_items or (len(group) + 1) * (proposal ** 2) > max_cells):
            yield group
            group, longest = [], 0
        group.append(idx)
        longest = max(longest, length)
    if group:
        yield group


def _sample_categorical_deterministic(
    logits_cpu: torch.Tensor,
    temperature: float,
    generators: list[torch.Generator],
) -> tuple[list[int], list[float], list[float]]:
    scaled = logits_cpu / float(temperature)
    log_probs = scaled.log_softmax(dim=-1)
    probs = log_probs.exp()
    # Mask non-finite / illegal slots cleanly before multinomial.
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    actions: list[int] = []
    chosen_logps: list[float] = []
    entropies: list[float] = []
    for row_idx, gen in enumerate(generators):
        p = probs[row_idx]
        lp = log_probs[row_idx]
        a = int(torch.multinomial(p, 1, generator=gen).item())
        actions.append(a)
        chosen_logps.append(float(lp[a].item()))
        valid = p > 0
        ent = float(-(p[valid] * lp[valid]).sum().item())
        entropies.append(ent)
    return actions, chosen_logps, entropies


@torch.inference_mode()
def rollout_grouped_episodes(
    engines,
    seed_specs: list[tuple[str, int, int]],
    model: EntityActorCritic,
    *,
    temperature: float,
    max_decisions: int,
    device: str | torch.device,
    rng_seed: int,
) -> tuple[list[EpisodeRollout], dict]:
    """Dynamically roll out `(seed, ascension, rollout_idx)` tuples across `engines`.

    Per-episode CPU RNG generators make stochastic action sampling completely
    reproducible and independent of which engine lane finishes first.
    Strict NoSL visibility checks are enforced on every single step.
    """
    from scripts import collect_a10_migration_corpus as col
    from scripts import study_entity_architecture as arch

    model.eval()
    n_total = len(seed_specs)
    results: list[EpisodeRollout | None] = [None] * n_total
    next_idx = 0

    lane_ep: dict[int, int] = {}
    lane_game: dict[int, object] = {}
    lane_steps: dict[int, list[StepRecord]] = {}
    lane_gen: dict[int, torch.Generator] = {}
    commands: dict[int, dict] = {}

    def _assign_lane(lane: int) -> None:
        nonlocal next_idx
        if next_idx >= n_total:
            return
        ep_idx = next_idx
        next_idx += 1
        seed, asc, _ridx = seed_specs[ep_idx]
        lane_ep[lane] = ep_idx
        lane_game[lane] = arch.Game(seed)
        lane_steps[lane] = []
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(rng_seed) + ep_idx * 1009 + 17)
        lane_gen[lane] = gen
        commands[lane] = col.run_request(seed, asc)

    n_lanes = len(engines.envs)
    for lane in range(min(n_lanes, n_total)):
        _assign_lane(lane)

    ent_sum = 0.0
    ent_count = 0
    total_decisions = 0

    while commands:
        replies = engines.call(commands)
        commands = {}
        live_lanes: list[int] = []
        live_obs: list = []
        score_lanes: list[int] = []
        score_positions: list[PublicPosition] = []
        score_meta: list[tuple[bool, int, int]] = []
        score_gens: list[torch.Generator] = []
        immediate_actions: dict[int, int] = {}

        for lane, (obs, error) in replies.items():
            ep_idx = lane_ep[lane]
            seed, asc, ridx = seed_specs[ep_idx]
            game = lane_game[lane]
            status, reason = arch.outcome(obs, error, game.decisions, max_decisions)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)
            if status is not None:
                ep_info = arch.episode(game, status, reason)
                results[ep_idx] = EpisodeRollout(
                    seed=seed,
                    ascension=asc,
                    rollout_idx=ridx,
                    outcome=status,
                    reason=str(reason or ""),
                    act=int(ep_info["act"]),
                    floor=int(ep_info["floor"]),
                    decisions=int(ep_info["decisions"]),
                    steps=lane_steps[lane] if status in NORMAL_OUTCOMES else [],
                )
                if status == "engine_failed":
                    engines.replace(lane)
                del lane_ep[lane], lane_game[lane], lane_steps[lane], lane_gen[lane]
                _assign_lane(lane)
                continue

            arch.check_visible(obs)
            live_lanes.append(lane)
            live_obs.append(obs)
            if obs.num_actions == 1:
                immediate_actions[lane] = 0
            else:
                pos = public_position(obs)
                score_lanes.append(lane)
                score_positions.append(pos)
                score_meta.append((bool(obs.in_combat), int(obs.act), int(obs.floor)))
                score_gens.append(lane_gen[lane])

        if score_positions:
            batch = tuple(t.to(device) for t in collate_public(score_positions))
            logits, _v_logits, v_probs = model(*batch)
            chosen, logps, ents = _sample_categorical_deterministic(
                logits.detach().cpu(), temperature, score_gens
            )
            v_list = v_probs.detach().cpu().tolist()
            ent_sum += sum(ents)
            ent_count += len(ents)
            for lane, pos, a, lp, val, (in_c, act, flr) in zip(
                score_lanes, score_positions, chosen, logps, v_list, score_meta, strict=True
            ):
                immediate_actions[lane] = a
                lane_steps[lane].append(
                    StepRecord(
                        position=pos,
                        action=a,
                        old_logp=lp,
                        old_value=float(val),
                        in_combat=in_c,
                        act=act,
                        floor=flr,
                    )
                )

        for lane, obs in zip(live_lanes, live_obs, strict=True):
            a = immediate_actions[lane]
            if not 0 <= a < obs.num_actions:
                raise ValueError(f"Illegal action {a} for num_actions={obs.num_actions}")
            lane_game[lane].decisions += 1
            total_decisions += 1
            commands[lane] = dict(op="step", action=a)

    completed = [r for r in results if r is not None]
    if len(completed) != n_total:
        raise RuntimeError(f"Rollout count mismatch: {len(completed)} vs {n_total}")
    rollout_meta = dict(
        total_decisions=total_decisions,
        multi_action_decisions=ent_count,
        mean_behavior_entropy=ent_sum / max(1, ent_count),
    )
    return completed, rollout_meta


def ppo_update_step(
    model: EntityActorCritic,
    reference: EntityStudent,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    *,
    device: str | torch.device,
    temperature: float,
    epochs: int,
    minibatch: int,
    clip: float,
    anchor_kl_weight: float,
    value_loss_coef: float = 1.0,
    entropy_weight: float = 0.0,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.025,
    warmup: bool = False,
    rng_seed: int = 0,
) -> dict:
    """Run micro-batched clipped PPO + reverse-KL anchor + BCE critic updates."""
    if not samples:
        raise ValueError("Empty PPO training batch")

    actions = torch.tensor([s.step.action for s in samples], dtype=torch.long, device=device)
    old_logp = torch.tensor([s.step.old_logp for s in samples], dtype=torch.float32, device=device)
    targets = torch.tensor([s.target for s in samples], dtype=torch.float32, device=device)
    advs = torch.tensor([s.advantage for s in samples], dtype=torch.float32, device=device)
    ascs = torch.tensor([s.ascension for s in samples], dtype=torch.int32, device=device)

    totals = torch.zeros(7, dtype=torch.float64, device=device)
    a10_kl_sum, a10_n = 0.0, 0
    a0_kl_sum, a0_n = 0.0, 0
    grad_norm_sum = 0.0
    opt_steps = 0
    total_seen = 0
    epochs_run = 0
    early_stopped = False

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(rng_seed))

    model.train()
    reference.eval()

    for _ep in range(epochs):
        epochs_run += 1
        perm = torch.randperm(len(samples), generator=gen).tolist()
        epoch_kl_sum = 0.0
        epoch_seen = 0

        for start in range(0, len(perm), minibatch):
            mb = perm[start : start + minibatch]
            if not mb:
                continue
            optimizer.zero_grad(set_to_none=True)
            mb_len = len(mb)

            for grp in micro_indices(samples, mb):
                idx = torch.tensor(grp, dtype=torch.long, device=device)
                batch = tuple(t.to(device) for t in collate_public([samples[i].step.position for i in grp]))
                legal = batch[-1]
                logits, v_logits, v_probs = model(*batch)

                critic_loss = F.binary_cross_entropy_with_logits(v_logits, targets[idx])
                brier = (v_probs - targets[idx]).square().mean()

                if warmup:
                    loss = value_loss_coef * critic_loss
                    actor_loss = torch.zeros((), device=device)
                    entropy = torch.zeros((), device=device)
                    anchor = torch.zeros((), device=device)
                    approx_kl = torch.zeros((), device=device)
                    clipped = torch.zeros((), device=device)
                else:
                    dist = Categorical(logits=logits / float(temperature))
                    log_ratio = dist.log_prob(actions[idx]) - old_logp[idx]
                    ratio = log_ratio.exp()
                    a = advs[idx]
                    actor_loss = -torch.minimum(
                        ratio * a,
                        ratio.clamp(1.0 - clip, 1.0 + clip) * a,
                    ).mean()
                    entropy = dist.entropy().mean()
                    with torch.no_grad():
                        ref_logits = reference(*batch)
                    kl_vec = reverse_kl(logits, ref_logits, legal)
                    anchor = kl_vec.mean()
                    loss = (
                        actor_loss
                        + value_loss_coef * critic_loss
                        + anchor_kl_weight * anchor
                        - entropy_weight * entropy
                    )
                    with torch.no_grad():
                        approx_kl = (ratio - 1.0 - log_ratio).mean()
                        clipped = ((ratio - 1.0).abs() > clip).float().mean()
                        m10 = ascs[idx] >= 10
                        if m10.any():
                            a10_kl_sum += float(kl_vec[m10].sum().item())
                            a10_n += int(m10.sum().item())
                        m0 = ~m10
                        if m0.any():
                            a0_kl_sum += float(kl_vec[m0].sum().item())
                            a0_n += int(m0.sum().item())

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite teacher-free PPO loss")

                (loss * (len(grp) / mb_len)).backward()

                with torch.no_grad():
                    w = float(len(grp))
                    totals += w * torch.stack(
                        (actor_loss, critic_loss, brier, entropy, anchor, approx_kl, clipped)
                    ).to(torch.float64)
                    epoch_kl_sum += w * float(approx_kl.item())
                    epoch_seen += len(grp)
                    total_seen += len(grp)

            gn = nn.utils.clip_grad_norm_(
                model.value.parameters() if warmup else model.parameters(),
                max_grad_norm,
                error_if_nonfinite=True,
            )
            grad_norm_sum += float(gn.item())
            opt_steps += 1
            optimizer.step()

        if (not warmup) and target_kl > 0 and epoch_seen > 0:
            mean_ep_kl = epoch_kl_sum / epoch_seen
            if mean_ep_kl > target_kl:
                early_stopped = True
                break

    avg = (totals / max(1, total_seen)).tolist()
    return dict(
        policy_loss=avg[0],
        value_loss=avg[1],
        value_brier=avg[2],
        entropy=avg[3],
        anchor_kl=avg[4],
        approx_kl=avg[5],
        clip_fraction=avg[6],
        a10_anchor_kl=a10_kl_sum / a10_n if a10_n else 0.0,
        a0_anchor_kl=a0_kl_sum / a0_n if a0_n else 0.0,
        mean_grad_norm=grad_norm_sum / max(1, opt_steps),
        optimizer_steps=opt_steps,
        epochs_run=epochs_run,
        early_stopped=early_stopped,
    )
