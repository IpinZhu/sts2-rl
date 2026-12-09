"""Masked PPO updates for the AlphaDefect student policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from .student import Position, StudentPolicy, collate


class ActorCritic(nn.Module):
    def __init__(self, policy: StudentPolicy):
        super().__init__()
        self.policy = policy
        self.value = nn.Linear(policy.context[2].out_features, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.constant_(self.value.bias, -2)

    def forward(self, context, entities, candidates, features, legal):
        state = self.policy.encode_state(context, entities)
        return self.policy.score_actions(state, candidates, features, legal), self.value(state).squeeze(-1).sigmoid()


@dataclass
class Decision:
    position: Position
    action: int
    logp: float
    value: float
    reward: float
    in_combat: bool | None = None


def advantages(decisions: list[Decision], bootstrap: float, gae_lambda: float) -> list[float]:
    """Compute GAE for one contiguous segment, with gamma=1 and a supplied endpoint value."""
    next_value = bootstrap
    trace = 0.0
    output = []
    for decision in reversed(decisions):
        delta = decision.reward + next_value - decision.value
        trace = delta + gae_lambda * trace
        output.append(trace)
        next_value = decision.value
    return output[::-1]


def dual_clock_advantages(decisions: list[Decision], bootstrap: float, gae_lambda: float,
                          strategic_lambda: float) -> list[float]:
    """Keep combat GAE unchanged; replace noncombat GAE on its compressed timeline.

    Gamma is one, so rewards between strategic decisions add without discounting.
    The last strategic transition ends at the supplied segment endpoint (which may
    be inside combat). It bootstraps there, not at an invented terminal state.
    A segment never crosses a reset; no rewards or traces leak between episodes.
    """
    if any(d.in_combat is None for d in decisions):
        raise ValueError("Dual-clock GAE needs a decision category for every sample")
    output = advantages(decisions, bootstrap, gae_lambda)
    next_value, trace, rewards = bootstrap, 0.0, 0.0
    for i in range(len(decisions) - 1, -1, -1):
        decision = decisions[i]
        rewards += decision.reward
        if not decision.in_combat:
            delta = rewards + next_value - decision.value
            trace = delta + strategic_lambda * trace
            output[i] = trace
            next_value, rewards = decision.value, 0.0
    return output


def normalize_advantages(gae, groups, min_std):
    """Normalize globally or within each nonempty decision category."""
    if groups is None:
        std = gae.std(unbiased=False)
        divisor = torch.clamp(std, min=min_std) if min_std > 0 else std + 1e-8
        return (gae - gae.mean()) / divisor
    normalized = torch.empty_like(gae)
    for mask in (groups, ~groups):
        selected = gae[mask]
        if selected.numel() == 0:
            continue
        std = selected.std(unbiased=False)
        divisor = std.clamp_min(min_std) if min_std > 0 else std + 1e-8
        normalized[mask] = (selected - selected.mean()) / divisor
    return normalized


def policy_batch(positions: list[Position], device: torch.device):
    return tuple(tensor.to(device) for tensor in collate(positions))


def reference_kl(reference_logits, policy_logits, legal):
    """Return KL(reference || policy) for each row over its legal actions."""
    reference_logp = reference_logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1).masked_fill(~legal, 0)
    policy_logp = policy_logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1).masked_fill(~legal, 0)
    return (reference_logp.exp() * (reference_logp - policy_logp)).sum(dim=-1)


def update(
    model: ActorCritic, optimizer: torch.optim.Optimizer,
    segments: list[tuple[list[Decision], float]], *, device: torch.device,
    gae_lambda: float, epochs: int, minibatch: int, clip: float, entropy_weight: float,
    reference: StudentPolicy | None = None, reference_kl_weight: float = 0.0,
    sampling_temperature: float = 1.0, advantage_min_std: float = 0.0,
    strategic_gae_lambda: float | None = None, separate_advantage_normalization: bool = False,
    teacher_replay=None, teacher_weight: float = 0.0,
) -> dict:
    """Update the actor-critic on segments collected by the same behavior distribution.

    ``sampling_temperature`` must match the temperature used while collecting: sampling,
    the stored ``Decision.logp`` and the PPO ratio below all refer to the temperature-scaled
    distribution ``softmax(logits / T)``. Reported entropy is the entropy of that same
    behavior distribution, while ``reference_kl`` stays on the raw (temperature-1) logits
    that greedy evaluation uses. ``advantage_min_std`` floors the advantage standard
    deviation before normalization; 0 keeps plain normalization.
    """
    decisions = [decision for segment, _ in segments for decision in segment]
    groups = None
    if strategic_gae_lambda is not None or separate_advantage_normalization:
        if any(d.in_combat is None for d in decisions):
            raise ValueError("Decision categories are required by the selected PPO options")
        groups = torch.tensor([d.in_combat for d in decisions], dtype=torch.bool, device=device)
    gae = torch.tensor([a for segment, endpoint in segments for a in (
        advantages(segment, endpoint, gae_lambda) if strategic_gae_lambda is None else
        dual_clock_advantages(segment, endpoint, gae_lambda, strategic_gae_lambda)
    )], device=device)
    actions = torch.tensor([d.action for d in decisions], device=device)
    old_logp = torch.tensor([d.logp for d in decisions], device=device)
    behavior_values = torch.tensor([d.value for d in decisions], device=device)
    value_targets = gae + behavior_values
    raw_std = gae.std(unbiased=False)
    normalized = normalize_advantages(gae, groups if separate_advantage_normalization else None, advantage_min_std)
    totals = torch.zeros(5, device=device)
    reference_total = torch.zeros((), device=device) if reference is not None else None
    teacher_total = torch.zeros((), device=device) if teacher_replay is not None and teacher_weight > 0 else None
    batches = 0
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(decisions)).split(minibatch):
            batch = policy_batch([decisions[i].position for i in indices.tolist()], device)
            indices = indices.to(device)
            logits, values = model(*batch)
            dist = Categorical(logits=logits / sampling_temperature)
            log_ratio = dist.log_prob(actions[indices]) - old_logp[indices]
            ratio = log_ratio.exp()
            adv = normalized[indices]
            actor = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            critic = (values - value_targets[indices]).square().mean()
            entropy = dist.entropy().mean()
            loss = actor + 0.5 * critic - entropy_weight * entropy
            if reference is not None:
                with torch.no_grad():
                    reference_logits = reference(*batch)
                anchor_kl = reference_kl(reference_logits, logits, batch[-1]).mean()
                reference_total += anchor_kl.detach()
                if reference_kl_weight:
                    loss = loss + reference_kl_weight * anchor_kl
            if teacher_total is not None:
                teacher_loss = teacher_replay.loss(model.policy, device)
                teacher_total += teacher_loss.detach()
                loss = loss + teacher_weight * teacher_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                clipped = ((ratio - 1).abs() > clip).float().mean()
                totals += torch.stack((actor, critic, entropy, kl, clipped))
            batches += 1
    metrics = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                       (totals / batches).tolist(), strict=True), optimizer_batches=batches)
    if reference_total is not None:
        metrics["reference_kl"] = (reference_total / batches).item()
    if teacher_replay is not None:
        metrics["teacher_weight"] = teacher_weight
        metrics["teacher_replay_ce"] = (teacher_total / batches).item() if teacher_total is not None else None
    metrics.update(
        terminal_rewards=sum(d.reward > 0 for d in decisions),
        advantage_mean=gae.mean().item(),
        advantage_std=raw_std.item(),
        advantage_min_std_applied=bool(advantage_min_std > 0 and raw_std.item() < advantage_min_std),
        value_target_mean=value_targets.mean().item(),
        value_target_std=value_targets.std(unbiased=False).item(),
        behavior_value_mean=behavior_values.mean().item(),
    )
    if groups is not None:
        metrics["decision_advantages"] = {}
        for name, mask in (("combat", groups), ("noncombat", ~groups)):
            raw = gae[mask]
            metrics["decision_advantages"][name] = dict(
                samples=raw.numel(),
                mean=raw.mean().item() if raw.numel() else None,
                std=raw.std(unbiased=False).item() if raw.numel() else None,
                normalized_std=normalized[mask].std(unbiased=False).item() if raw.numel() else None,
                min_std_applied=bool(advantage_min_std > 0 and raw.numel() and raw.std(unbiased=False).item() < advantage_min_std)
                if separate_advantage_normalization else None,
            )
        if separate_advantage_normalization:
            metrics["advantage_min_std_applied"] = any(
                row["min_std_applied"] for row in metrics["decision_advantages"].values()
            )
    return metrics
