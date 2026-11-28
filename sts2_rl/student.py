"""Small candidate-scoring policy for the AlphaDefect format-28 replay."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


SCHEMA = "alphadefect-28-replay-v1"
COMBAT_SCHEMA = "alphadefect-28-visible-combat-v2"
LABEL_SCHEMA = "alphadefect-28-action-labels-v1"
VOCAB_SIZE = 4096
GROUPS = ("deck", "hand", "drawl", "top", "disc", "exh", "rel", "pot", "en")
POWER_NAMES = ("STRENGTH", "DEXTERITY", "WEAK", "VULNERABLE", "FRAIL", "ARTIFACT", "PLATING", "THORNS")
CONTEXT_SIZE = 11 + len(GROUPS)
INTENT_SIZE = 9
DEFAULT_WIDTHS = (96, 64, 96)


@dataclass
class Position:
    context: torch.Tensor
    entities: torch.Tensor
    candidates: torch.Tensor
    features: torch.Tensor


def shown_intent(enemy: dict) -> tuple[float, ...]:
    """Use the current intent icon, per-hit damage and hit count from the creature record."""
    if not enemy.get("al") or "it" not in enemy:
        return (0.0,) * INTENT_SIZE
    damage, hits, flags = enemy["it"]
    return (damage * hits / 30, hits / 4, *flags)


def shown_powers(actor: dict, power_ids: tuple[int, ...]) -> tuple[float, ...]:
    displayed = {power[0]: number for power, number in zip(actor.get("p", ()), actor.get("pv", ()))}
    values = (displayed.get(power_id, 0) for power_id in power_ids)
    return tuple(math.copysign(math.log1p(abs(value)), value) / 3 for value in values)


def encode(row: dict, power_ids: tuple[int, ...] = ()) -> Position:
    """Project the replay onto fields usable before taking an action."""
    visible = row["g"][:9]
    context = [value / scale for value, scale in zip(visible, (3, 60, 100, 100, 400, 6, 6, 20, 1), strict=True)]
    context.extend((row["d"] / 12, row.get("pl", {}).get("b", 0) / 30))

    groups = [
        [int(item["n"] if key == "en" else item[0]) for item in row.get(key, [])]
        for key in GROUPS
    ]
    context.extend(len(group) / 30 for group in groups)
    entities = pad_sequence(
        [torch.tensor(group or [0], dtype=torch.long) for group in groups], batch_first=True,
    )
    enemies = {(enemy["n"], enemy["s"]): enemy for enemy in row.get("en", [])}
    enemy_combat = {}
    if power_ids:
        for ident, enemy in enemies.items():
            if enemy["al"]:
                enemy_combat[ident] = shown_intent(enemy) + shown_powers(enemy, power_ids)
        combat_size = INTENT_SIZE + len(power_ids)
        totals = [sum(values[i] for values in enemy_combat.values()) for i in range(combat_size)]
        context.extend(totals)
        player = row.get("pl", {})
        context.append(max(0, totals[0] - player.get("b", 0) / 30))
        context.extend(shown_powers(player, power_ids))
        empty_target = (0.0,) * combat_size
    hand = {(card[0], card[1]): card for card in row.get("hand", [])}
    candidates, features = [], []
    for kind, obj_a, obj_b, key, f0, f1, f2 in row["c"]:
        kind_a, id_a, zone_a, extra_a = obj_a or (0, 0, 0, 0)
        kind_b, id_b, zone_b, extra_b = obj_b or (0, 0, 0, 0)
        candidates.append((kind, id_a, id_b, key))
        card = hand.get((id_a, extra_a), ()) if kind_a == 4 else ()
        target = enemies.get((id_b, extra_b), {}) if kind_b == 2 else {}
        # Map coordinates and card upgrades describe the visible candidate objects.
        col, line = extra_a if kind_a == 8 else (0, 0)
        # Some enemies report a nominal HP of 1e9. Preserve ordering without large activations.
        target_hp = math.log1p(max(0, target.get("hp", 0))) / math.log1p(100)
        action_features = (
            kind_a / 16, kind_b / 16, zone_a / 20, zone_b / 20,
            extra_a / 4 if kind_a == 4 else 0, extra_b / 4 if kind_b == 4 else 0,
            col / 7, line / 20, f0 / 100, f1 / 100, f2 / 100,
            card[2] / 5 if card else 0, card[4] / 30 if card else 0, card[5] / 30 if card else 0,
            target_hp, target.get("b", 0) / 30,
        )
        if power_ids:
            action_features += enemy_combat.get((id_b, extra_b), empty_target) if target else empty_target
        features.append(action_features)
    if not candidates:
        raise ValueError("A decision must provide at least one candidate")
    return Position(torch.tensor(context), entities, torch.tensor(candidates), torch.tensor(features))


def collate(positions: list[Position]) -> tuple[torch.Tensor, ...]:
    context = torch.stack([position.context for position in positions])
    entities = pad_sequence([p.entities.T for p in positions], batch_first=True).transpose(1, 2)
    candidates = pad_sequence([position.candidates for position in positions], batch_first=True)
    features = pad_sequence([position.features for position in positions], batch_first=True)
    lengths = torch.tensor([len(position.candidates) for position in positions])
    legal = torch.arange(candidates.shape[1]) < lengths[:, None]
    return context, entities, candidates, features, legal


class StudentPolicy(nn.Module):
    def __init__(self, power_ids: tuple[int, ...] = (), *, widths: tuple[int, int, int] = DEFAULT_WIDTHS) -> None:
        super().__init__()
        if power_ids and (
            len(power_ids) != len(POWER_NAMES) or len(set(power_ids)) != len(power_ids)
            or any(not isinstance(power_id, int) or not 2 <= power_id < VOCAB_SIZE for power_id in power_ids)
        ):
            raise ValueError("Invalid visible combat power IDs")
        if len(widths) != 3 or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("Expected three positive MLP widths")
        context_width, state_width, candidate_width = widths
        self.power_ids = power_ids
        self.widths = widths
        self.entity = nn.Embedding(VOCAB_SIZE, 16, padding_idx=0)
        self.action = nn.Embedding(32, 8)
        self.context = nn.Sequential(
            nn.Linear(CONTEXT_SIZE + len(GROUPS) * 16, context_width), nn.ReLU(),
            nn.Linear(context_width, state_width), nn.ReLU(),
        )
        self.score = nn.Sequential(
            nn.Linear(state_width + 8 + 3 * 16 + 16, candidate_width), nn.ReLU(), nn.Linear(candidate_width, 1),
        )
        if power_ids:
            self.context[0] = _append_inputs(self.context[0], INTENT_SIZE + len(power_ids) * 2 + 1)
            self.score[0] = _append_inputs(self.score[0], INTENT_SIZE + len(power_ids))

    def encode_state(self, context, entities):
        found = (entities != 0).sum(dim=2, keepdim=True).clamp_min(1)
        pooled = (self.entity(entities).sum(dim=2) / found).flatten(1)
        return self.context(torch.cat((context[:, :CONTEXT_SIZE], pooled, context[:, CONTEXT_SIZE:]), dim=-1))

    def score_actions(self, state, candidates, features, legal):
        states = state[:, None, :].expand(-1, candidates.shape[1], -1)
        action = self.action(candidates[..., 0])
        refs = self.entity(candidates[..., 1:]).flatten(2)
        scores = self.score(torch.cat((states, action, refs, features), dim=-1)).squeeze(-1)
        return scores.masked_fill(~legal, -torch.inf)

    def forward(self, context, entities, candidates, features, legal):
        return self.score_actions(self.encode_state(context, entities), candidates, features, legal)

    @torch.inference_mode()
    def choose(self, row: dict) -> int:
        return int(self(*collate([encode(row, self.power_ids)])).argmax(dim=-1).item())


def _append_inputs(layer: nn.Linear, added: int) -> nn.Linear:
    # Match the baseline's existing weights and preserve its minibatch shuffle RNG.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        expanded = nn.Linear(layer.in_features + added, layer.out_features)
        expanded.weight[:, :layer.in_features].copy_(layer.weight)
        expanded.weight[:, layer.in_features:].zero_()
        expanded.bias.copy_(layer.bias)
    return expanded


def load_policy(path: Path, vocab_hash: str) -> StudentPolicy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    schema = checkpoint.get("schema")
    if schema not in (SCHEMA, COMBAT_SCHEMA):
        raise ValueError(
            f"Unsupported student checkpoint schema in {path}: {schema!r}. "
            f"Expected {SCHEMA!r} or {COMBAT_SCHEMA!r}."
        )
    expected_vocab = checkpoint.get("vocab_sha256")
    if expected_vocab != vocab_hash:
        raise ValueError(
            f"Student checkpoint vocabulary mismatch in {path}. "
            f"Expected vocab.txt SHA-256 {expected_vocab!r}, found {vocab_hash!r}. "
            "Use the AlphaDefect catalog from the checkpoint's training run."
        )
    power_ids = tuple(checkpoint["power_ids"]) if schema == COMBAT_SCHEMA else ()
    if schema == COMBAT_SCHEMA and len(power_ids) != len(POWER_NAMES):
        raise ValueError("Combat checkpoint does not provide every visible power ID")
    model = StudentPolicy(power_ids, widths=tuple(checkpoint.get("widths", DEFAULT_WIDTHS)))
    model.load_state_dict(checkpoint["state"])
    return model.eval()


@dataclass
class Demonstrations:
    positions: list[Position]
    targets: list[torch.Tensor]
    actions: torch.Tensor
    seeds: set[str]


def _check_record_format(record: dict, vocab_hash: str, source: Path) -> None:
    if (
        record["vocab_sha256"] != vocab_hash or record["game_version"] != "v0.114.0"
        or record["observation_format"] != 28 or record["character"] != "IRONCLAD"
        or record["ascension"] != 0
    ):
        raise ValueError(f"Incompatible labels in {source}")


def _teacher_target(row: dict, action: int, source: Path, line: int) -> torch.Tensor:
    target = row["teacher_probs"]
    if (
        len(target) != len(row["c"]) or not 0 <= action < len(target)
        or any(not math.isfinite(p) or p < 0 for p in target)
        or not math.isclose(sum(target), 1, abs_tol=1e-6) or target[action] != max(target)
    ):
        raise ValueError(f"Invalid teacher label at {source}:{line}")
    return torch.tensor(target)


def read_demonstrations(root: Path, vocab_hash: str, power_ids: tuple[int, ...] = ()) -> Demonstrations:
    positions, targets, actions, seeds = [], [], [], set()
    for result_path in sorted(root.glob("*.result.jsonl")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["outcome"] not in {"won", "lost"}:
            continue
        _check_record_format(result, vocab_hash, result_path)
        seed = result["seed"]
        if result["policy"] != "teacher" or seed in seeds or result_path.name != f"{seed}.result.jsonl":
            raise ValueError(f"Incompatible or duplicate teacher trajectory: {result_path}")
        with (root / f"{seed}.jsonl").open(encoding="utf-8") as stream:
            count = 0
            for index, line in enumerate(stream):
                row = json.loads(line)
                action = row["a"]
                if index != row["decision_index"]:
                    raise ValueError(f"Unexpected decision index at {result_path}:{index + 1}")
                targets.append(_teacher_target(row, action, result_path, index + 1))
                positions.append(encode(row, power_ids))
                actions.append(action)
                count += 1
            if count == 0 or count != result["decisions"]:
                raise ValueError(f"Trajectory length disagrees with {result_path}")
        seeds.add(seed)
    if not positions:
        raise ValueError(f"No complete teacher trajectories in {root}")
    return Demonstrations(positions, targets, torch.tensor(actions), seeds)


def read_action_labels(path: Path, vocab_hash: str, power_ids: tuple[int, ...]) -> Demonstrations:
    """Load sparsely labeled decisions using the teacher target, independently of the executed action."""
    positions, targets, actions, seen = [], [], [], set()
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream, "{}"))
        if metadata.get("schema") != LABEL_SCHEMA:
            raise ValueError(f"Unsupported action label schema in {path}")
        _check_record_format(metadata, vocab_hash, path)
        for line, raw in enumerate(stream, start=2):
            row = json.loads(raw)
            key = (row["seed"], row["decision_index"])
            action = row["teacher_action"]
            if key in seen or not key[0] or key[1] < 0 or not 0 <= row["a"] < len(row["c"]):
                raise ValueError(f"Invalid or duplicate executed decision at {path}:{line}")
            seen.add(key)
            targets.append(_teacher_target(row, action, path, line))
            positions.append(encode(row, power_ids))
            actions.append(action)
    if not positions:
        raise ValueError(f"No action labels in {path}")
    return Demonstrations(positions, targets, torch.tensor(actions), {seed for seed, _ in seen})


def vocabulary_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vocabulary_power_ids(path: Path) -> tuple[int, ...]:
    entries = dict.fromkeys(line for line in path.read_text(encoding="utf-8-sig").splitlines() if line)
    ids = {key: i for i, key in enumerate(entries)}
    return tuple(ids[f"POWER.{name}_POWER"] for name in POWER_NAMES)
