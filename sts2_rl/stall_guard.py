"""Public-history combat stall guard under strict NoSL boundaries.

Detects and breaks two empirically observed failure modes of memoryless greedy
policies without encoding card-specific rules or reading hidden state:
  1. Same-turn no-progress loops (e.g. Unceasing Top + Havoc on empty piles).
  2. Cross-turn defensive stalemates (repeating block/end-turn without damage).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import numpy as np


# Protocol constants aligned with format-28 sts2env.protocol (no hidden fields).
ACTION_END_TURN = 1
ACTION_PLAY_CARD = 2
TOKEN_CREATURE = 2
TOKEN_POWER = 3
TOKEN_CARD = 4
ZONE_ALLY = 1
ZONE_ENEMY = 2
ZONE_HAND = 3
ZONE_DRAW = 4
ZONE_DISCARD = 5
ZONE_EXHAUST = 6


def action_signature(obs, idx: int) -> tuple[int, int, int, int]:
    """Identify a legal candidate purely by public action kind and token vocab IDs."""
    kind = int(obs.cand_ints[idx, 0])
    ref_a = int(obs.cand_ints[idx, 1])
    ref_b = int(obs.cand_ints[idx, 2])
    key = int(obs.cand_ints[idx, 3])
    n_tok = len(obs.tok_ints)
    vid_a = int(obs.tok_ints[ref_a, 1]) if 0 <= ref_a < n_tok else -1
    vid_b = int(obs.tok_ints[ref_b, 1]) if 0 <= ref_b < n_tok else -1
    return (kind, vid_a, vid_b, key)


def public_combat_snapshot(obs) -> dict:
    """Extract strictly public combat progress indicators from a format-28 frame."""
    tok_ints = obs.tok_ints
    tok_feats = obs.tok_feats
    turn = int(round(float(tok_feats[0, 9]))) if len(tok_feats) else 0
    player_hp = int(obs.hp)

    enemy_mask = (tok_ints[:, 0] == TOKEN_CREATURE) & (tok_ints[:, 2] == ZONE_ENEMY)
    enemy_hps = [max(0, int(round(float(v)))) for v in tok_feats[enemy_mask, 0]]
    enemy_hp_sum = sum(enemy_hps)
    living_enemies = sum(1 for hp in enemy_hps if hp > 0)

    card_mask = tok_ints[:, 0] == TOKEN_CARD
    card_zones = tok_ints[card_mask, 2]
    active_cards = int(np.isin(card_zones, (ZONE_HAND, ZONE_DRAW, ZONE_DISCARD)).sum())
    exhaust_cards = int((card_zones == ZONE_EXHAUST).sum())

    # Track only player-owned public powers so enemy cyclic buffs (e.g. Thorns)
    # do not masquerade as player scaling progress.
    ally_creatures = np.flatnonzero(
        (tok_ints[:, 0] == TOKEN_CREATURE) & (tok_ints[:, 2] == ZONE_ALLY)
    )
    player_idx = int(ally_creatures[0]) if len(ally_creatures) else -1
    power_mask = (tok_ints[:, 0] == TOKEN_POWER) & (tok_ints[:, 3] == player_idx)
    player_powers = tuple(
        sorted(
            (int(t[1]), int(round(float(f[0]))))
            for t, f in zip(tok_ints[power_mask], tok_feats[power_mask])
            if int(round(float(f[0]))) != 0
        )
    )
    return dict(
        act=int(obs.act),
        floor=int(obs.floor),
        turn=turn,
        player_hp=player_hp,
        enemy_hp_sum=enemy_hp_sum,
        living_enemies=living_enemies,
        active_cards=active_cards,
        exhaust_cards=exhaust_cards,
        player_powers=player_powers,
    )


@dataclass
class GuardConfig:
    same_turn_limit: int = 16
    same_turn_force_end_limit: int = 32
    stagnant_turn_limit: int = 10
    stagnant_repeat_min: int = 2
    max_logged_events: int = 32


@dataclass
class CombatStallGuard:
    """Per-episode public-history guard for a single game lane."""

    config: GuardConfig = field(default_factory=GuardConfig)
    combat_key: tuple[int, int] | None = None
    last_turn: int | None = None

    # Same-turn progress tracking
    same_turn_idle: int = 0
    same_turn_best_enemy_hp: int | None = None
    same_turn_best_living: int | None = None
    same_turn_prev_cards: tuple[int, int] | None = None
    same_turn_prev_hp: int | None = None
    same_turn_idle_sigs: Counter = field(default_factory=Counter)

    # Cross-turn stagnation tracking
    turn_start_state: tuple | None = None
    stagnant_turns: int = 0
    current_turn_sigs: set = field(default_factory=set)
    stagnant_sig_turns: Counter = field(default_factory=Counter)
    stagnant_turn_banned: set = field(default_factory=set)

    # Telemetry
    same_turn_triggers: int = 0
    cross_turn_triggers: int = 0
    events: list[dict] = field(default_factory=list)

    def reset_combat(self) -> None:
        self.combat_key = None
        self.last_turn = None
        self.same_turn_idle = 0
        self.same_turn_best_enemy_hp = None
        self.same_turn_best_living = None
        self.same_turn_prev_cards = None
        self.same_turn_prev_hp = None
        self.same_turn_idle_sigs.clear()
        self.turn_start_state = None
        self.stagnant_turns = 0
        self.current_turn_sigs.clear()
        self.stagnant_sig_turns.clear()
        self.stagnant_turn_banned.clear()

    def _enter_turn(self, snap: dict) -> None:
        self.last_turn = snap["turn"]
        self.same_turn_idle = 0
        self.same_turn_best_enemy_hp = snap["enemy_hp_sum"]
        self.same_turn_best_living = snap["living_enemies"]
        self.same_turn_prev_cards = (snap["active_cards"], snap["exhaust_cards"])
        self.same_turn_prev_hp = snap["player_hp"]
        self.same_turn_idle_sigs.clear()
        self.stagnant_turn_banned.clear()

    def observe(self, obs) -> None:
        """Update public combat history before selecting an action on `obs`."""
        if not obs.in_combat:
            if self.combat_key is not None:
                self.reset_combat()
            return

        snap = public_combat_snapshot(obs)
        key = (snap["act"], snap["floor"])
        if key != self.combat_key:
            self.reset_combat()
            self.combat_key = key
            self._enter_turn(snap)
            self.turn_start_state = (
                snap["enemy_hp_sum"],
                snap["living_enemies"],
                snap["player_hp"],
                snap["player_powers"],
            )
            return

        if snap["turn"] != self.last_turn:
            prev_enemy_hp, prev_living, prev_hp, prev_powers = self.turn_start_state
            progressed = (
                snap["enemy_hp_sum"] < prev_enemy_hp
                or snap["living_enemies"] < prev_living
                or snap["player_hp"] != prev_hp
                or snap["player_powers"] != prev_powers
            )
            if progressed:
                self.stagnant_turns = 0
                self.stagnant_sig_turns.clear()
            else:
                self.stagnant_turns += 1
                for sig in self.current_turn_sigs:
                    self.stagnant_sig_turns[sig] += 1
            self.current_turn_sigs.clear()
            self.turn_start_state = (
                snap["enemy_hp_sum"],
                snap["living_enemies"],
                snap["player_hp"],
                snap["player_powers"],
            )
            self._enter_turn(snap)
            return

        # Same turn continuation: check whether the prior step changed public combat progress.
        cards_now = (snap["active_cards"], snap["exhaust_cards"])
        same_turn_progress = (
            snap["enemy_hp_sum"] < self.same_turn_best_enemy_hp
            or snap["living_enemies"] < self.same_turn_best_living
            or cards_now != self.same_turn_prev_cards
            or snap["player_hp"] != self.same_turn_prev_hp
        )
        if same_turn_progress:
            self.same_turn_idle = 0
            self.same_turn_best_enemy_hp = min(self.same_turn_best_enemy_hp, snap["enemy_hp_sum"])
            self.same_turn_best_living = min(self.same_turn_best_living, snap["living_enemies"])
            self.same_turn_prev_cards = cards_now
            self.same_turn_prev_hp = snap["player_hp"]
            self.same_turn_idle_sigs.clear()
        else:
            self.same_turn_idle += 1

    def filter_scores(self, obs, scores: np.ndarray) -> tuple[np.ndarray, str | None]:
        """Return adjusted 1-D candidate scores and optional trigger mode.

        Never modifies scores unless a configured stall condition is active and
        an unbanned legal alternative exists.
        """
        n = int(obs.num_actions)
        if not obs.in_combat or n <= 1:
            return scores, None

        sigs = [action_signature(obs, i) for i in range(n)]
        kinds = [s[0] for s in sigs]

        # 1. Same-turn no-progress loop guard.
        if self.same_turn_idle >= self.config.same_turn_limit:
            if (
                self.same_turn_idle >= self.config.same_turn_force_end_limit
                and ACTION_END_TURN in kinds
            ):
                allowed = [i for i, k in enumerate(kinds) if k == ACTION_END_TURN]
            else:
                allowed = [
                    i
                    for i, (sig, kind) in enumerate(zip(sigs, kinds))
                    if kind == ACTION_END_TURN or self.same_turn_idle_sigs[sig] == 0
                ]
            if allowed and len(allowed) < n:
                masked = np.full_like(scores, -np.inf)
                masked[allowed] = scores[allowed]
                return masked, "same_turn"

        # 2. Cross-turn defensive stalemate guard.
        if self.stagnant_turns >= self.config.stagnant_turn_limit:
            min_rep = self.config.stagnant_repeat_min
            repeated = {
                sig
                for sig, cnt in self.stagnant_sig_turns.items()
                if cnt >= min_rep
            } | self.stagnant_turn_banned
            # Prefer unbanned card plays before potions/end-turn if available.
            unbanned_cards = [
                i
                for i, (sig, kind) in enumerate(zip(sigs, kinds))
                if kind == ACTION_PLAY_CARD and sig not in repeated
            ]
            if unbanned_cards:
                allowed = unbanned_cards
            else:
                allowed = [i for i, sig in enumerate(sigs) if sig not in repeated]
            if allowed and len(allowed) < n:
                masked = np.full_like(scores, -np.inf)
                masked[allowed] = scores[allowed]
                return masked, "cross_turn"

        return scores, None

    def record_action(
        self,
        obs,
        chosen: int,
        *,
        raw_choice: int | None = None,
        trigger: str | None = None,
    ) -> None:
        """Record the executed public action after selection."""
        if not obs.in_combat:
            return
        sig = action_signature(obs, chosen)
        self.current_turn_sigs.add(sig)
        if sig[0] != ACTION_END_TURN:
            self.same_turn_idle_sigs[sig] += 1
        if trigger == "cross_turn":
            self.stagnant_turn_banned.add(sig)
        if trigger is not None and raw_choice is not None and chosen != raw_choice:
            if trigger == "same_turn":
                self.same_turn_triggers += 1
            elif trigger == "cross_turn":
                self.cross_turn_triggers += 1
            if len(self.events) < self.config.max_logged_events:
                self.events.append(
                    dict(
                        mode=trigger,
                        act=int(obs.act) + 1,
                        floor=int(obs.floor),
                        turn=self.last_turn,
                        same_turn_idle=self.same_turn_idle,
                        stagnant_turns=self.stagnant_turns,
                        raw_sig=list(action_signature(obs, raw_choice)),
                        chosen_sig=list(sig),
                    )
                )

    def summary(self) -> dict:
        return dict(
            same_turn_triggers=self.same_turn_triggers,
            cross_turn_triggers=self.cross_turn_triggers,
            total_triggers=self.same_turn_triggers + self.cross_turn_triggers,
            events=list(self.events),
        )
