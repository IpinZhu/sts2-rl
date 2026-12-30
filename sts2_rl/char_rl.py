"""Character-agnostic, strictly-NoSL, 100% teacher-free multi-mode PPO.

Designed to learn *any* Slay the Spire 2 character (`DEFECT`, `SILENT`,
`REGENT`, `NECROBINDER`, `FOOL`, `IRONCLAD`) from Format-28 public
observations without any external teacher checkpoint or privileged inputs:
  - Leaves `EntityStudent` architecture and checkpoint `state_dict` untouched so
    every saved checkpoint drops straight into evaluators and the live Mod.
  - Attaches two independent detached strictly-public value heads (`value_run`
    and `value_combat`) on `EntityStudent.pool` output so combat-curriculum
    returns and whole-run returns never alias, and initial critic noise never
    corrupts a warm-started entity attention trunk.
  - Combines dense `reset_combat` curriculum fights (breaking 0% cold starts
    and teaching character-exclusive cards) with bounded, annealable whole-run
    shaping (floor progress, Act 1/2 Boss milestones, concave HP potential,
    relic potential, and a dominant terminal victory reward).
  - Conserves 100% of intermediate and terminal rewards across single-action
    (`num_actions == 1`) transitions.
  - Uses true on-policy `T = 1.0` sampling with split entropy coefficients
    (`ent_coef_macro > ent_coef_combat`) and 3-bucket advantage normalization
    (`run_combat`, `run_macro`, `curriculum_combat`) plus Dual-Clock GAE.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .entity_student import EntityStudent, PublicPosition, collate_public, public_position
from .local_core import NORMAL_OUTCOMES, TOLERANCE, is_boss_combat, stable_greedy_select
from .online_ppo import Decision, advantages, dual_clock_advantages


SUPPORTED_CHARACTERS = ("IRONCLAD", "DEFECT", "SILENT", "REGENT", "NECROBINDER", "FOOL")

# Format-28 token kind / zone constants matching `sts2env.protocol`.
TOKEN_RELIC = 5
TOKEN_POTION = 6
ZONE_ALLY = 1


@dataclass(frozen=True)
class RewardConfig:
    """Strictly-NoSL public reward configuration for mixed whole-run + combat RL."""

    # Whole-run rewards (victory_reward & act3_boss1_reward NEVER annealed; shaping terms scale by shaping_scale).
    victory_reward: float = 2.0
    act3_boss1_reward: float = 0.0
    floor_reward: float = 0.02
    act1_boss_reward: float = 0.50
    act2_boss_reward: float = 0.50
    hp_potential_coef: float = 0.30
    hp_concavity: float = 0.50
    combat_dmg_coef: float = 0.08
    relic_coef: float = 0.04

    # Combat-curriculum rewards.
    combat_win_reward: float = 1.0
    combat_lose_reward: float = -1.0
    combat_chain_partial_reward: float = 0.0
    combat_hp_coef: float = 0.80
    combat_potion_coef: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)


def count_ally_tokens(obs, token_kind: int) -> int:
    ti = obs.tok_ints
    if ti is None or len(ti) == 0:
        return 0
    return int(np.sum((ti[:, 0] == token_kind) & (ti[:, 2] == ZONE_ALLY)))


def concave_hp_potential(hp: int, max_hp: int, init_max_hp: int, concavity: float = 0.5) -> float:
    """Concave HP potential V(x) = (max_hp / init_max_hp) * (x + c * x * (1 - x))."""
    m = max(1, int(max_hp))
    im = max(1, int(init_max_hp))
    x = min(1.0, max(0.0, float(hp) / float(m)))
    return (float(m) / float(im)) * (x + float(concavity) * x * (1.0 - x))


@dataclass
class FrameSnapshot:
    """Minimal strictly-public scalar summary of a Format-28 observation."""

    act: int
    floor: int
    hp: int
    max_hp: int
    in_combat: bool
    is_boss: bool
    relics: int
    potions: int
    bosses_won_in_act: int = 0
    bosses_left_in_act: int = 0
    boss_ids: tuple[int, int] = (0, 0)

    @classmethod
    def from_obs(cls, obs) -> "FrameSnapshot":
        b0, b1 = obs.bosses if hasattr(obs, "bosses") else (0, 0)
        hdr = obs.header
        bw = int(hdr[24]) if len(hdr) > 24 else 0
        bl = int(hdr[25]) if len(hdr) > 25 else 0
        return cls(
            act=int(obs.act),
            floor=int(obs.floor),
            hp=int(obs.hp),
            max_hp=int(obs.max_hp),
            in_combat=bool(obs.in_combat),
            is_boss=bool(is_boss_combat(obs)),
            relics=count_ally_tokens(obs, TOKEN_RELIC),
            potions=count_ally_tokens(obs, TOKEN_POTION),
            bosses_won_in_act=bw,
            bosses_left_in_act=bl,
            boss_ids=(int(b0), int(b1)),
        )


class RunRewardTracker:
    """Computes strictly-public per-transition rewards for one whole-run episode."""

    def __init__(self, first_frame: FrameSnapshot, cfg: RewardConfig, shaping_scale: float = 1.0):
        self.cfg = cfg
        self.scale = float(shaping_scale)
        self.init_max_hp = max(1, first_frame.max_hp)
        self.prev = first_frame
        self.combat_start_hp: int | None = first_frame.hp if first_frame.in_combat else None
        self.combat_start_max_hp: int | None = first_frame.max_hp if first_frame.in_combat else None
        self.combat_was_boss: bool = first_frame.is_boss if first_frame.in_combat else False

    def step(self, cur: FrameSnapshot, *, terminal_outcome: str | None = None) -> float:
        s = self.scale
        cfg = self.cfg
        prev = self.prev
        r = 0.0

        # Floor progress.
        if cur.floor > prev.floor:
            r += s * cfg.floor_reward * float(cur.floor - prev.floor)

        # Act Boss clear milestones.
        if cur.act > prev.act:
            for cleared_act in range(prev.act, cur.act):
                if cleared_act == 0:
                    r += s * cfg.act1_boss_reward
                elif cleared_act == 1:
                    r += s * cfg.act2_boss_reward

        # Concave HP potential difference (at terminal loss, effective HP is 0).
        eff_hp = 0 if terminal_outcome == "lost" else cur.hp
        v_prev = concave_hp_potential(prev.hp, prev.max_hp, self.init_max_hp, cfg.hp_concavity)
        v_cur = concave_hp_potential(eff_hp, cur.max_hp, self.init_max_hp, cfg.hp_concavity)
        r += s * cfg.hp_potential_coef * (v_cur - v_prev)

        # Relic potential difference (skip when dying to avoid empty terminal frame noise).
        if terminal_outcome != "lost" and cur.relics != prev.relics:
            r += s * cfg.relic_coef * float(cur.relics - prev.relics)

        # Non-boss combat net HP damage penalty on combat completion.
        if (not prev.in_combat) and cur.in_combat:
            self.combat_start_hp = cur.hp
            self.combat_start_max_hp = cur.max_hp
            self.combat_was_boss = cur.is_boss
        elif prev.in_combat and (not cur.in_combat) and terminal_outcome != "lost":
            if (not self.combat_was_boss) and self.combat_start_hp is not None:
                dmg = max(0, self.combat_start_hp - cur.hp)
                if dmg > 0:
                    r -= s * cfg.combat_dmg_coef * (float(dmg) / float(max(1, self.combat_start_max_hp or 1)))
            self.combat_start_hp = None
            self.combat_start_max_hp = None
            self.combat_was_boss = False

        # Act 3 Boss 1 milestone in A10 Double-Boss runs (never annealed).
        if (
            cfg.act3_boss1_reward != 0.0
            and cur.act == 2
            and prev.act == 2
            and cur.bosses_won_in_act > prev.bosses_won_in_act
            and terminal_outcome != "lost"
        ):
            r += cfg.act3_boss1_reward * float(cur.bosses_won_in_act - prev.bosses_won_in_act)

        # Dominant terminal victory reward (never annealed).
        if terminal_outcome == "won":
            r += cfg.victory_reward

        self.prev = cur
        return float(r)


class CombatRewardTracker:
    """Computes strictly-public reward for one combat-curriculum episode."""

    def __init__(self, first_frame: FrameSnapshot, cfg: RewardConfig):
        self.cfg = cfg
        self.start_hp = int(first_frame.hp)
        self.start_max_hp = max(1, int(first_frame.max_hp))
        self.start_potions = int(first_frame.potions)
        self.is_boss = bool(first_frame.is_boss)
        self.start_bosses_won = int(first_frame.bosses_won_in_act)
        self.max_bosses_won = self.start_bosses_won
        self.is_chain = int(first_frame.bosses_left_in_act) >= 2

    def observe(self, frame: FrameSnapshot) -> None:
        """Track intermediate chain progress (terminal death frame may clear header[24])."""
        if int(frame.bosses_won_in_act) > self.max_bosses_won:
            self.max_bosses_won = int(frame.bosses_won_in_act)

    def terminal(self, last_frame: FrameSnapshot, outcome: str) -> float:
        cfg = self.cfg
        if outcome == "won":
            base = cfg.combat_win_reward
            end_hp = max(0, int(last_frame.hp))
        else:
            # In A10 Act 3 Double-Boss chains, beating Boss 1 before losing Boss 2
            # receives explicit partial credit rather than looking identical to Boss 1 death.
            won_so_far = max(self.max_bosses_won, int(last_frame.bosses_won_in_act))
            if self.is_chain and won_so_far > self.start_bosses_won:
                base = cfg.combat_chain_partial_reward
            else:
                base = cfg.combat_lose_reward
            end_hp = 0
        hp_delta = float(end_hp - self.start_hp) / float(self.start_max_hp)
        pot_used = max(0, self.start_potions - int(last_frame.potions))
        pot_pen = 0.0 if self.is_boss else cfg.combat_potion_coef * float(pot_used)
        return float(base + cfg.combat_hp_coef * hp_delta - pot_pen)


class MultiModeActorCritic(nn.Module):
    """Wrap `EntityStudent` with two detached strictly-public Value Heads."""

    def __init__(self, policy: EntityStudent):
        super().__init__()
        self.policy = policy
        # `load_entity_checkpoint` returns frozen eval models (`requires_grad=False`);
        # explicitly re-enable policy gradients for RL fine-tuning.
        self.policy.requires_grad_(True)
        w = int(policy.width)
        self.value_run = self._make_head(w)
        self.value_combat = self._make_head(w)

    @staticmethod
    def _make_head(w: int) -> nn.Sequential:
        head = nn.Sequential(
            nn.Linear(w, 2 * w),
            nn.LayerNorm(2 * w),
            nn.GELU(),
            nn.Linear(2 * w, w),
            nn.GELU(),
            nn.Linear(w, 1),
        )
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def forward(
        self, *batch, detach_critic: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        state = captured[0].detach() if detach_critic else captured[0]
        v_run = self.value_run(state).squeeze(-1)
        v_combat = self.value_combat(state).squeeze(-1)
        return logits, v_run, v_combat


@dataclass
class EpisodeSpec:
    mode: str  # "run" or "combat"
    character: str
    ascension: int
    seed: str
    shaping_scale: float = 1.0
    combat_spec: dict | None = None
    combat_slot: str = ""


@dataclass
class StepRecord:
    position: PublicPosition
    action: int
    old_logp: float
    old_value: float
    reward: float
    in_combat: bool
    act: int
    floor: int


@dataclass
class EpisodeRollout:
    mode: str
    character: str
    ascension: int
    seed: str
    outcome: str
    reason: str
    act: int
    floor: int
    decisions: int
    total_reward: float
    combat_slot: str
    steps: list[StepRecord]


@dataclass
class TrainingSample:
    step: StepRecord
    mode: str  # "run" or "combat"
    bucket: str  # "run_combat", "run_macro", "curriculum_combat"
    target_return: float
    advantage: float


def char_run_request(
    character: str,
    ascension: int,
    seed: str,
    *,
    training_guards: bool = False,
    stall_turns: int = 12,
) -> dict:
    """Build strictly-NoSL Format-28 whole-run reset request for any character."""
    req: dict = dict(
        op="reset",
        mode="run",
        character=str(character),
        ascension=int(ascension),
        seed=str(seed),
        obs_format=28,
        route_summary=True,
        labels=False,
    )
    if training_guards:
        req["loop_cut"] = True
        if stall_turns > 0:
            req["stall_turns"] = int(stall_turns)
    return req


def char_combat_request(
    spec: dict,
    *,
    training_guards: bool = True,
    stall_turns: int = 12,
) -> dict:
    """Build strictly-NoSL Format-28 combat-curriculum reset request."""
    clean_spec = {k: v for k, v in spec.items() if not str(k).startswith("_")}
    req: dict = dict(
        op="reset",
        mode="combat",
        spec=clean_spec,
        obs_format=28,
        labels=False,
    )
    if training_guards:
        req["loop_cut"] = True
        if stall_turns > 0:
            req["stall_turns"] = int(stall_turns)
    return req


def build_ppo_samples(
    episodes: list[EpisodeRollout],
    *,
    combat_lambda: float = 0.95,
    strategic_lambda: float = 0.99,
    advantage_min_std: float = 0.15,
    advantage_clip: float = 4.0,
) -> tuple[list[TrainingSample], dict]:
    """Compute Dual-Clock GAE advantages, exact MC returns, and 3-bucket normalization.

    Episodes outside `NORMAL_OUTCOMES` (`truncated`, `engine_failed`) are strictly
    excluded so engine errors or decision-limit caps never corrupt training.
    """
    raw_items: list[tuple[StepRecord, str, str, float, float]] = []
    excluded = Counter()
    run_wins, run_total = 0, 0
    run_act2, run_act3 = 0, 0
    run_floors: list[int] = []
    run_returns: list[float] = []
    combat_wins, combat_total = 0, 0
    prog_combat_wins, prog_combat_total = 0, 0
    real_boss_wins, real_boss_total = 0, 0
    combat_returns: list[float] = []
    v_err_run: list[float] = []
    v_err_combat: list[float] = []

    for ep in episodes:
        if ep.outcome not in NORMAL_OUTCOMES:
            excluded[f"{ep.mode}:{ep.outcome}"] += 1
            continue
        if ep.mode == "run":
            run_total += 1
            run_wins += int(ep.outcome == "won")
            run_act2 += int(ep.act >= 1 or ep.outcome == "won")
            run_act3 += int(ep.act >= 2 or ep.outcome == "won")
            run_floors.append(ep.floor)
            run_returns.append(ep.total_reward)
        else:
            combat_total += 1
            won_c = int(ep.outcome == "won")
            combat_wins += won_c
            if ep.combat_slot == "prog":
                prog_combat_total += 1
                prog_combat_wins += won_c
            elif ep.combat_slot.startswith("real_boss"):
                real_boss_total += 1
                real_boss_wins += won_c
            combat_returns.append(ep.total_reward)

        if not ep.steps:
            continue

        # Exact finite-horizon Monte-Carlo returns-to-go (gamma=1.0).
        mc_returns = [0.0] * len(ep.steps)
        running = 0.0
        for i in range(len(ep.steps) - 1, -1, -1):
            running += ep.steps[i].reward
            mc_returns[i] = running

        decisions = [
            Decision(
                position=None,
                action=s.action,
                logp=s.old_logp,
                value=s.old_value,
                reward=s.reward,
                in_combat=s.in_combat,
            )
            for s in ep.steps
        ]
        if ep.mode == "run":
            advs = dual_clock_advantages(decisions, 0.0, combat_lambda, strategic_lambda)
        else:
            advs = advantages(decisions, 0.0, combat_lambda)

        for step, ret, adv in zip(ep.steps, mc_returns, advs, strict=True):
            if ep.mode == "run":
                bucket = "run_combat" if step.in_combat else "run_macro"
                v_err_run.append((step.old_value - ret) ** 2)
            else:
                bucket = "curriculum_combat"
                v_err_combat.append((step.old_value - ret) ** 2)
            raw_items.append((step, ep.mode, bucket, float(ret), float(adv)))

    # 3-bucket independent advantage normalization so macro steps never get drowned out.
    by_bucket: dict[str, list[float]] = {"run_combat": [], "run_macro": [], "curriculum_combat": []}
    for _step, _mode, bucket, _ret, adv in raw_items:
        by_bucket[bucket].append(adv)

    bucket_stats: dict[str, tuple[float, float]] = {}
    for b, vals in by_bucket.items():
        if not vals:
            bucket_stats[b] = (0.0, 1.0)
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std())
        denom = max(std, float(advantage_min_std)) if advantage_min_std > 0 else (std + 1e-8)
        bucket_stats[b] = (mean, denom)

    samples: list[TrainingSample] = []
    for step, mode, bucket, ret, adv in raw_items:
        mean, denom = bucket_stats[bucket]
        norm_adv = (adv - mean) / denom
        if advantage_clip > 0:
            norm_adv = max(-float(advantage_clip), min(float(advantage_clip), norm_adv))
        samples.append(
            TrainingSample(
                step=step,
                mode=mode,
                bucket=bucket,
                target_return=ret,
                advantage=float(norm_adv),
            )
        )

    stats = dict(
        run_total=run_total,
        run_wins=run_wins,
        run_win_rate=run_wins / max(1, run_total),
        run_act2_rate=run_act2 / max(1, run_total),
        run_act3_rate=run_act3 / max(1, run_total),
        run_avg_floor=float(np.mean(run_floors)) if run_floors else 0.0,
        run_avg_return=float(np.mean(run_returns)) if run_returns else 0.0,
        combat_total=combat_total,
        combat_wins=combat_wins,
        combat_win_rate=combat_wins / max(1, combat_total),
        prog_combat_total=prog_combat_total,
        prog_combat_wins=prog_combat_wins,
        prog_combat_win_rate=prog_combat_wins / max(1, prog_combat_total) if prog_combat_total else None,
        real_boss_total=real_boss_total,
        real_boss_wins=real_boss_wins,
        real_boss_win_rate=real_boss_wins / max(1, real_boss_total) if real_boss_total else None,
        combat_avg_return=float(np.mean(combat_returns)) if combat_returns else 0.0,
        excluded=dict(excluded),
        total_samples=len(samples),
        bucket_counts={b: len(v) for b, v in by_bucket.items()},
        bucket_adv_std={b: round(bucket_stats[b][1], 4) for b in by_bucket},
        critic_mse_run=float(np.mean(v_err_run)) if v_err_run else 0.0,
        critic_mse_combat=float(np.mean(v_err_combat)) if v_err_combat else 0.0,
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
    generators: list[torch.Generator],
    temperature: float = 1.0,
) -> tuple[list[int], list[float], list[float]]:
    scaled = logits_cpu / float(temperature)
    log_probs = scaled.log_softmax(dim=-1)
    probs = log_probs.exp()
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


def _credit_reward(steps: list[StepRecord], pending_before_first: float, delta_r: float) -> float:
    """Credit transition reward onto the most recent multi-action StepRecord.

    Guarantees 100% reward conservation across `num_actions == 1` steps.
    """
    if steps:
        steps[-1].reward += float(delta_r)
        return pending_before_first
    return pending_before_first + float(delta_r)


class BossSnapshotPool:
    """Strictly-public FIFO ring buffer of real player snapshots entering Boss combats.

    Captures only public player state (deck, upgrades, relics, potions, HP) via
    read-only `{"op": "player"}` when a whole-run episode enters a Boss fight,
    plus public Act 3 Double-Boss encounter names (from `obs.bosses`) when
    available so A10 runs natively practice chained Act 3 Double-Boss fights
    (`next_encounter`) and Act 3 Boss 2 fights (`prev_encounter`).
    """

    def __init__(self, max_per_act: int = 256, vocab: list[str] | None = None):
        self.max_per_act = max(1, int(max_per_act))
        self.vocab = vocab or []
        # Each entry is (player_snapshot_json, enc1_or_none, enc2_or_none).
        self.by_act: dict[int, deque[tuple[str, str | None, str | None]]] = {
            0: deque(maxlen=self.max_per_act),
            1: deque(maxlen=self.max_per_act),
            2: deque(maxlen=self.max_per_act),
        }
        # Separate pool for Act 3 Boss 2 snapshots (after clearing Boss 1 in A10):
        # (player_snapshot_json, enc2_name, prev_enc1_name).
        self.second_boss: deque[tuple[str, str, str | None]] = deque(maxlen=self.max_per_act)
        self.captured_total = 0

    def _enc_name(self, vid: int) -> str | None:
        if 0 < int(vid) < len(self.vocab):
            key = self.vocab[int(vid)]
            if key.startswith("ENCOUNTER."):
                return key.split(".", 1)[1]
        return None

    def add(
        self,
        act: int,
        player_snapshot: str,
        *,
        boss_ids: tuple[int, int] = (0, 0),
        is_second_boss: bool = False,
    ) -> None:
        if not (isinstance(player_snapshot, str) and player_snapshot):
            return
        enc1 = self._enc_name(boss_ids[0])
        enc2 = self._enc_name(boss_ids[1])
        # In Format-28 (`Header.cs`), `boss_ids[0]` is always Act Boss 1 and `boss_ids[1]`
        # is always Act Boss 2 (even during Boss 2). So for `second_boss`, the active
        # encounter is `enc2` and `prev_encounter` is `enc1`.
        if is_second_boss and act == 2 and enc2:
            self.second_boss.append((player_snapshot, enc2, enc1))
            self.captured_total += 1
        elif act in self.by_act:
            self.by_act[act].append((player_snapshot, enc1, enc2))
            self.captured_total += 1

    def sample_spec(
        self,
        act: int,
        character: str,
        ascension: int,
        rng: np.random.Generator,
        counter: int,
        *,
        prefer_chain: bool = False,
        second_boss_share: float = 0.0,
    ) -> dict | None:
        act = int(act)
        if act == 2 and second_boss_share > 0.0 and self.second_boss and rng.random() < second_boss_share:
            snap, enc2, prev_enc = self.second_boss[int(rng.integers(len(self.second_boss)))]
            spec = {
                "character": str(character),
                "ascension": int(ascension),
                "seed": f"RB2S_{int(counter)}_{int(rng.integers(1 << 30))}",
                "act": 2,
                "encounter": enc2,
                "room": "Boss",
                "player_snapshot": snap,
                "slot": "real_boss_second",
            }
            if prev_enc:
                spec["prev_encounter"] = prev_enc
            return spec

        buf = self.by_act.get(act)
        if not buf:
            return None
        snap, enc1, enc2 = buf[int(rng.integers(len(buf)))]
        if prefer_chain and act == 2 and enc1 and enc2:
            return {
                "character": str(character),
                "ascension": int(ascension),
                "seed": f"RBC2_{int(counter)}_{int(rng.integers(1 << 30))}",
                "act": 2,
                "encounter": enc1,
                "next_encounter": enc2,
                "room": "Boss",
                "player_snapshot": snap,
                "slot": "real_boss_chain",
            }
        return {
            "character": str(character),
            "ascension": int(ascension),
            "seed": f"RB{act}_{int(counter)}_{int(rng.integers(1 << 30))}",
            "act": act,
            "encounter": enc1 if (prefer_chain and enc1) else "boss",
            "room": "Boss",
            "player_snapshot": snap,
            "slot": f"real_boss_act{act + 1}",
        }

    def export_state(self) -> dict:
        return dict(
            by_act={a: [list(x) for x in q] for a, q in self.by_act.items()},
            second_boss=[list(x) for x in self.second_boss],
        )

    def load_state(self, state: dict | None) -> None:
        if not isinstance(state, dict):
            return
        raw_by = state.get("by_act", state)
        if isinstance(raw_by, dict):
            for act_k, items in raw_by.items():
                if str(act_k) not in ("0", "1", "2"):
                    continue
                act_i = int(act_k)
                for item in items:
                    if isinstance(item, str):
                        self.by_act[act_i].append((item, None, None))
                    elif isinstance(item, (list, tuple)) and len(item) >= 3:
                        self.by_act[act_i].append((str(item[0]), item[1], item[2]))
        for item in state.get("second_boss", ()):
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                self.second_boss.append((str(item[0]), str(item[1]), item[2]))

    def sizes(self) -> dict[int, int]:
        return {a: len(q) for a, q in self.by_act.items()}


@torch.inference_mode()
def rollout_mixed_batch(
    engines,
    specs: list[EpisodeSpec],
    model: MultiModeActorCritic,
    reward_cfg: RewardConfig,
    *,
    device: str | torch.device,
    rng_seed: int,
    max_decisions_run: int = 3000,
    max_decisions_combat: int = 400,
    stall_turns: int = 12,
    temperature: float = 1.0,
    boss_pool: BossSnapshotPool | None = None,
) -> tuple[list[EpisodeRollout], dict]:
    """Dynamically roll out mixed whole-run and combat-curriculum episodes."""
    from scripts import study_entity_architecture as arch

    model.eval()
    n_total = len(specs)
    results: list[EpisodeRollout | None] = [None] * n_total
    next_idx = 0

    lane_ep: dict[int, int] = {}
    lane_game: dict[int, object] = {}
    lane_steps: dict[int, list[StepRecord]] = {}
    lane_gen: dict[int, torch.Generator] = {}
    lane_tracker: dict[int, RunRewardTracker | CombatRewardTracker | None] = {}
    lane_pending_r: dict[int, float] = {}
    lane_total_r: dict[int, float] = {}
    commands: dict[int, dict] = {}

    def _assign_lane(lane: int) -> None:
        nonlocal next_idx
        if next_idx >= n_total:
            return
        ep_idx = next_idx
        next_idx += 1
        sp = specs[ep_idx]
        lane_ep[lane] = ep_idx
        lane_game[lane] = arch.Game(sp.seed)
        lane_steps[lane] = []
        lane_tracker[lane] = None
        lane_pending_r[lane] = 0.0
        lane_total_r[lane] = 0.0
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(rng_seed) + ep_idx * 1009 + 17)
        lane_gen[lane] = gen
        if sp.mode == "run":
            commands[lane] = char_run_request(
                sp.character, sp.ascension, sp.seed, training_guards=True, stall_turns=stall_turns
            )
        else:
            if sp.combat_spec is None:
                raise ValueError("Combat EpisodeSpec missing combat_spec")
            commands[lane] = char_combat_request(
                sp.combat_spec, training_guards=True, stall_turns=stall_turns
            )

    n_lanes = len(engines.envs)
    for lane in range(min(n_lanes, n_total)):
        _assign_lane(lane)

    ent_combat_sum, ent_combat_n = 0.0, 0
    ent_macro_sum, ent_macro_n = 0.0, 0
    total_decisions = 0

    while commands:
        replies = engines.call(commands)
        commands = {}
        live_lanes: list[int] = []
        live_obs: list = []
        score_lanes: list[int] = []
        score_positions: list[PublicPosition] = []
        score_meta: list[tuple[str, bool, int, int]] = []
        score_gens: list[torch.Generator] = []
        immediate_actions: dict[int, int] = {}

        for lane, (obs, error) in replies.items():
            ep_idx = lane_ep[lane]
            sp = specs[ep_idx]
            game = lane_game[lane]
            limit = max_decisions_run if sp.mode == "run" else max_decisions_combat
            if error is None and obs is not None and obs.done and (not obs.victory) and (not obs.stuck) and obs.hp > 0:
                # Training-only `stall_turns` loss ends the episode cleanly with hp > 0.
                status, reason = "lost", "stall_turns"
            else:
                status, reason = arch.outcome(obs, error, game.decisions, limit)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)

            # Initialize or update strictly-public reward tracker.
            if obs is not None and error is None:
                snap = FrameSnapshot.from_obs(obs)
                tracker = lane_tracker[lane]
                if tracker is None:
                    if sp.mode == "run":
                        lane_tracker[lane] = RunRewardTracker(snap, reward_cfg, shaping_scale=sp.shaping_scale)
                    else:
                        lane_tracker[lane] = CombatRewardTracker(snap, reward_cfg)
                elif status in NORMAL_OUTCOMES:
                    if sp.mode == "run":
                        assert isinstance(tracker, RunRewardTracker)
                        dr = tracker.step(snap, terminal_outcome=status)
                    else:
                        assert isinstance(tracker, CombatRewardTracker)
                        dr = tracker.terminal(snap, status)
                    lane_pending_r[lane] = _credit_reward(lane_steps[lane], lane_pending_r[lane], dr)
                    lane_total_r[lane] += dr
                elif status is None and sp.mode == "run":
                    assert isinstance(tracker, RunRewardTracker)
                    entered_boss = (not tracker.prev.in_combat) and snap.in_combat and snap.is_boss
                    entered_second_boss = (
                        snap.act == 2
                        and snap.in_combat
                        and snap.is_boss
                        and snap.bosses_won_in_act > tracker.prev.bosses_won_in_act
                    )
                    dr = tracker.step(snap, terminal_outcome=None)
                    lane_pending_r[lane] = _credit_reward(lane_steps[lane], lane_pending_r[lane], dr)
                    lane_total_r[lane] += dr
                    if (entered_boss or entered_second_boss) and boss_pool is not None and snap.act in (0, 1, 2):
                        try:
                            pl = engines.envs[lane].player()
                            boss_pool.add(
                                snap.act,
                                pl.get("snapshot", ""),
                                boss_ids=snap.boss_ids,
                                is_second_boss=bool(entered_second_boss or snap.bosses_won_in_act >= 1),
                            )
                        except Exception:
                            pass
                elif status is None and sp.mode == "combat":
                    assert isinstance(tracker, CombatRewardTracker)
                    tracker.observe(snap)

            if status is not None:
                ep_info = arch.episode(game, status, reason)
                results[ep_idx] = EpisodeRollout(
                    mode=sp.mode,
                    character=sp.character,
                    ascension=sp.ascension,
                    seed=sp.seed,
                    outcome=status,
                    reason=str(reason or ""),
                    act=int(ep_info["act"]),
                    floor=int(ep_info["floor"]),
                    decisions=int(ep_info["decisions"]),
                    total_reward=float(lane_total_r[lane]),
                    combat_slot=sp.combat_slot,
                    steps=lane_steps[lane] if status in NORMAL_OUTCOMES else [],
                )
                if status == "engine_failed":
                    engines.replace(lane)
                del lane_ep[lane], lane_game[lane], lane_steps[lane], lane_gen[lane]
                del lane_tracker[lane], lane_pending_r[lane], lane_total_r[lane]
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
                score_meta.append((sp.mode, bool(obs.in_combat), int(obs.act), int(obs.floor)))
                score_gens.append(lane_gen[lane])

        if score_positions:
            batch = tuple(t.to(device) for t in collate_public(score_positions))
            logits, v_run, v_combat = model(*batch)
            chosen, logps, ents = _sample_categorical_deterministic(
                logits.detach().cpu(), score_gens, temperature=temperature
            )
            vr_list = v_run.detach().cpu().tolist()
            vc_list = v_combat.detach().cpu().tolist()
            for lane, pos, a, lp, vr, vc, ent, (mode, in_c, act, flr) in zip(
                score_lanes, score_positions, chosen, logps, vr_list, vc_list, ents, score_meta, strict=True
            ):
                immediate_actions[lane] = a
                if mode == "run" and not in_c:
                    ent_macro_sum += ent
                    ent_macro_n += 1
                else:
                    ent_combat_sum += ent
                    ent_combat_n += 1
                init_r = lane_pending_r[lane]
                lane_pending_r[lane] = 0.0
                lane_steps[lane].append(
                    StepRecord(
                        position=pos,
                        action=a,
                        old_logp=lp,
                        old_value=float(vr if mode == "run" else vc),
                        reward=float(init_r),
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
    meta = dict(
        total_decisions=total_decisions,
        roll_ent_combat=ent_combat_sum / max(1, ent_combat_n),
        roll_ent_macro=ent_macro_sum / max(1, ent_macro_n),
        combat_decisions=ent_combat_n,
        macro_decisions=ent_macro_n,
    )
    return completed, meta


def ppo_update_multimode(
    model: MultiModeActorCritic,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    *,
    device: str | torch.device,
    epochs: int = 3,
    minibatch: int = 1024,
    clip: float = 0.2,
    value_loss_coef: float = 0.5,
    ent_coef_combat: float = 0.008,
    ent_coef_macro: float = 0.035,
    max_grad_norm: float = 1.0,
    target_kl: float = 0.025,
    temperature: float = 1.0,
    warmup: bool = False,
    shared_critic: bool = False,
    reference: EntityStudent | None = None,
    anchor_kl_coef: float = 0.0,
    rng_seed: int = 0,
) -> dict:
    """Micro-batched clipped PPO with split macro/combat entropy & dual value heads."""
    if not samples:
        raise ValueError("Empty PPO training batch")

    actions = torch.tensor([s.step.action for s in samples], dtype=torch.long, device=device)
    old_logp = torch.tensor([s.step.old_logp for s in samples], dtype=torch.float32, device=device)
    targets = torch.tensor([s.target_return for s in samples], dtype=torch.float32, device=device)
    advs = torch.tensor([s.advantage for s in samples], dtype=torch.float32, device=device)
    is_run = torch.tensor([s.mode == "run" for s in samples], dtype=torch.bool, device=device)
    is_macro = torch.tensor([s.bucket == "run_macro" for s in samples], dtype=torch.bool, device=device)

    totals = torch.zeros(7, dtype=torch.float64, device=device)
    vrun_sum, vrun_n = 0.0, 0
    vcmb_sum, vcmb_n = 0.0, 0
    ent_c_sum, ent_c_n = 0.0, 0
    ent_m_sum, ent_m_n = 0.0, 0
    grad_norm_sum = 0.0
    opt_steps = 0
    total_seen = 0
    epochs_run = 0
    early_stopped = False

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(rng_seed))

    model.train()
    critic_params = list(model.value_run.parameters()) + list(model.value_combat.parameters())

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
                detach_critic = bool(warmup or (not shared_critic))
                logits, v_run, v_combat = model(*batch, detach_critic=detach_critic)

                run_m = is_run[idx]
                v_pred = torch.where(run_m, v_run, v_combat)
                v_loss_vec = F.smooth_l1_loss(v_pred, targets[idx], beta=0.5, reduction="none")
                critic_loss = v_loss_vec.mean()

                if warmup:
                    loss = value_loss_coef * critic_loss
                    actor_loss = torch.zeros((), device=device)
                    entropy = torch.zeros((), device=device)
                    approx_kl = torch.zeros((), device=device)
                    clipped = torch.zeros((), device=device)
                    ent_vec = torch.zeros_like(v_loss_vec)
                else:
                    dist = Categorical(logits=logits / float(temperature))
                    log_ratio = dist.log_prob(actions[idx]) - old_logp[idx]
                    ratio = log_ratio.exp()
                    a = advs[idx]
                    actor_loss = -torch.minimum(
                        ratio * a,
                        ratio.clamp(1.0 - clip, 1.0 + clip) * a,
                    ).mean()
                    ent_vec = dist.entropy()
                    macro_m = is_macro[idx]
                    ent_weights = torch.where(
                        macro_m,
                        torch.full_like(ent_vec, float(ent_coef_macro)),
                        torch.full_like(ent_vec, float(ent_coef_combat)),
                    )
                    ent_bonus = (ent_weights * ent_vec).mean()
                    entropy = ent_vec.mean()
                    anchor = torch.zeros((), device=device)
                    if reference is not None and anchor_kl_coef > 0.0:
                        legal = batch[-1]
                        with torch.no_grad():
                            ref_logits = reference(*batch)
                        pol_logp = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                        ref_logp = ref_logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                        pol_p = pol_logp.exp().masked_fill(~legal, 0.0)
                        diff = (pol_logp - ref_logp).masked_fill(~legal, 0.0)
                        anchor = (pol_p * diff).sum(dim=-1).clamp_min(0.0).mean()
                    loss = actor_loss + value_loss_coef * critic_loss - ent_bonus + float(anchor_kl_coef) * anchor
                    with torch.no_grad():
                        approx_kl = (ratio - 1.0 - log_ratio).mean()
                        clipped = ((ratio - 1.0).abs() > clip).float().mean()

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite multi-mode PPO loss")

                (loss * (len(grp) / mb_len)).backward()

                with torch.no_grad():
                    w = float(len(grp))
                    totals += w * torch.stack(
                        (actor_loss, critic_loss, entropy, approx_kl, clipped, loss, anchor if not warmup else torch.zeros((), device=device))
                    ).to(torch.float64)
                    if run_m.any():
                        vrun_sum += float(v_loss_vec[run_m].sum().item())
                        vrun_n += int(run_m.sum().item())
                    cmb_m = ~run_m
                    if cmb_m.any():
                        vcmb_sum += float(v_loss_vec[cmb_m].sum().item())
                        vcmb_n += int(cmb_m.sum().item())
                    if not warmup:
                        mac_m = is_macro[idx]
                        if mac_m.any():
                            ent_m_sum += float(ent_vec[mac_m].sum().item())
                            ent_m_n += int(mac_m.sum().item())
                        nc_m = ~mac_m
                        if nc_m.any():
                            ent_c_sum += float(ent_vec[nc_m].sum().item())
                            ent_c_n += int(nc_m.sum().item())
                    epoch_kl_sum += w * float(approx_kl.item())
                    epoch_seen += len(grp)
                    total_seen += len(grp)

            if not warmup and not any(p.grad is not None for p in model.policy.parameters()):
                raise RuntimeError("Active PPO step produced no gradients on policy parameters")
            gn = nn.utils.clip_grad_norm_(
                critic_params if warmup else model.parameters(),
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
        value_loss_run=vrun_sum / max(1, vrun_n),
        value_loss_combat=vcmb_sum / max(1, vcmb_n),
        entropy=avg[2],
        ent_combat=ent_c_sum / max(1, ent_c_n),
        ent_macro=ent_m_sum / max(1, ent_m_n),
        approx_kl=avg[3],
        clip_fraction=avg[4],
        anchor_kl=avg[6],
        mean_grad_norm=grad_norm_sum / max(1, opt_steps),
        optimizer_steps=opt_steps,
        epochs_run=epochs_run,
        early_stopped=early_stopped,
    )


@torch.inference_mode()
def eval_greedy_runs(
    engines,
    character: str,
    ascension: int,
    seeds: list[str],
    policy: EntityStudent,
    *,
    max_decisions: int = 6000,
    tolerance: float = TOLERANCE,
) -> tuple[list[dict], dict]:
    """Clean strictly-NoSL greedy whole-run evaluation (NO loop_cut, NO stall_turns)."""
    from scripts import study_entity_architecture as arch

    policy.eval()
    n_total = len(seeds)
    results: list[dict | None] = [None] * n_total
    next_idx = 0

    lane_ep: dict[int, int] = {}
    lane_game: dict[int, object] = {}
    lane_reached_final_boss: dict[int, bool] = {}
    commands: dict[int, dict] = {}
    counters: Counter = Counter()

    def _assign_lane(lane: int) -> None:
        nonlocal next_idx
        if next_idx >= n_total:
            return
        ep_idx = next_idx
        next_idx += 1
        seed = seeds[ep_idx]
        lane_ep[lane] = ep_idx
        lane_game[lane] = arch.Game(seed)
        lane_reached_final_boss[lane] = False
        commands[lane] = char_run_request(character, ascension, seed, training_guards=False)

    for lane in range(min(len(engines.envs), n_total)):
        _assign_lane(lane)

    while commands:
        replies = engines.call(commands)
        commands = {}
        live_lanes: list[int] = []
        live_obs: list = []
        score_lanes: list[int] = []
        score_positions: list[PublicPosition] = []
        immediate_actions: dict[int, int] = {}

        for lane, (obs, error) in replies.items():
            ep_idx = lane_ep[lane]
            seed = seeds[ep_idx]
            game = lane_game[lane]
            status, reason = arch.outcome(obs, error, game.decisions, max_decisions)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)

            if obs is not None and error is None and int(obs.act) >= 2 and is_boss_combat(obs):
                lane_reached_final_boss[lane] = True

            if status is not None:
                ep = arch.episode(game, status, reason)
                ep["character"] = str(character)
                ep["ascension"] = int(ascension)
                ep["reached_final_boss"] = bool(lane_reached_final_boss[lane] or status == "won")
                results[ep_idx] = ep
                if status == "engine_failed":
                    engines.replace(lane)
                del lane_ep[lane], lane_game[lane], lane_reached_final_boss[lane]
                _assign_lane(lane)
                continue

            arch.check_visible(obs)
            live_lanes.append(lane)
            live_obs.append(obs)
            if obs.num_actions == 1:
                immediate_actions[lane] = 0
            else:
                score_lanes.append(lane)
                score_positions.append(public_position(obs))

        if score_positions:
            chosen, _raw, _trig = stable_greedy_select(
                policy, score_positions, tolerance=tolerance, counters=counters
            )
            for lane, a in zip(score_lanes, chosen, strict=True):
                immediate_actions[lane] = a

        for lane, obs in zip(live_lanes, live_obs, strict=True):
            a = immediate_actions[lane]
            if not 0 <= a < obs.num_actions:
                raise ValueError(f"Illegal action {a} for num_actions={obs.num_actions}")
            lane_game[lane].decisions += 1
            commands[lane] = dict(op="step", action=a)

    rows = [r for r in results if r is not None]
    if len(rows) != n_total:
        raise RuntimeError(f"Eval count mismatch: {len(rows)} vs {n_total}")

    normal = [r for r in rows if r["outcome"] in NORMAL_OUTCOMES]
    won = sum(r["outcome"] == "won" for r in normal)
    act2 = sum((r["act"] >= 1 or r["outcome"] == "won") for r in normal)
    act3 = sum((r["act"] >= 2 or r["outcome"] == "won") for r in normal)
    fb_reached = sum(bool(r["reached_final_boss"]) for r in normal)
    fb_won = sum(bool(r["reached_final_boss"]) and r["outcome"] == "won" for r in normal)
    outcomes = Counter(r["outcome"] for r in rows)
    avg_floor = float(np.mean([r["floor"] for r in normal])) if normal else 0.0
    summary = dict(
        character=str(character),
        ascension=int(ascension),
        total=len(rows),
        complete=len(normal),
        won=won,
        win_rate_pp=100.0 * won / len(normal) if normal else 0.0,
        act2_reached=act2,
        act2_rate_pp=100.0 * act2 / len(normal) if normal else 0.0,
        act3_reached=act3,
        act3_rate_pp=100.0 * act3 / len(normal) if normal else 0.0,
        final_boss_reached=fb_reached,
        final_boss_won=fb_won,
        final_boss_rate_pp=100.0 * fb_won / fb_reached if fb_reached else 0.0,
        avg_floor=avg_floor,
        outcomes=dict(outcomes),
        rescored=int(counters["rescored"]),
    )
    return rows, summary
