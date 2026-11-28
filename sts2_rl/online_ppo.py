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
) -> dict:
    decisions = [decision for segment, _ in segments for decision in segment]
    gae = torch.tensor([a for segment, endpoint in segments for a in advantages(segment, endpoint, gae_lambda)], device=device)
    actions = torch.tensor([d.action for d in decisions], device=device)
    old_logp = torch.tensor([d.logp for d in decisions], device=device)
    value_targets = gae + torch.tensor([d.value for d in decisions], device=device)
    normalized = (gae - gae.mean()) / (gae.std(unbiased=False) + 1e-8)
    totals = torch.zeros(5, device=device)
    reference_total = torch.zeros((), device=device) if reference is not None else None
    batches = 0
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(decisions)).split(minibatch):
            batch = policy_batch([decisions[i].position for i in indices.tolist()], device)
            indices = indices.to(device)
            logits, values = model(*batch)
            dist = Categorical(logits=logits)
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
    return metrics
