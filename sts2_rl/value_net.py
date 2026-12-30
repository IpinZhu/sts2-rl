"""Strictly-NoSL public state-value network `V_phi(o_t)` and compact value-shard storage.

Reads ONLY Format-28 public observations (`header`, `tok_ints`, `tok_feats`) — zero
candidate tensors, zero privileged fields, zero hidden draw order or seed metadata.
Predicts four calibrated empirical targets trained 100% teacher-free from whole-game
self-play rollouts:
  1. `win_run`    : P(win entire run | o_t)            [primary MPC currency]
  2. `win_combat` : P(survive & win current combat)    [masked to in_combat]
  3. `exit_hp`    : E[hp / max_hp at combat exit]      [masked to combat wins]
  4. `reach_next` : P(clear current act / win run)     [medium-horizon auxiliary]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .entity_student import (
    HEADER_IDS,
    HEADER_NUM,
    SLOTS,
    EntityStudent,
    PublicPosition,
    squash,
)
from .local_core import atomic_write_bytes, file_sha256, save_pt
from .student import VOCAB_SIZE


VALUE_SCHEMA = "sts2-public-value-net-v1"
VALUE_SHARD_SCHEMA = "sts2-public-value-shard-v1"
NONPUBLIC_TOKEN_KINDS = (17, 20)


@dataclass
class StateOnlyPosition:
    """Public Format-28 state tensors without candidate arrays (half the footprint)."""

    header: torch.Tensor     # (34,) int32
    tok_ints: torch.Tensor   # (L, 5) int32
    tok_feats: torch.Tensor  # (L, 30) float32


def state_only_from_obs(obs, *, allow_auto_steps: bool = False) -> StateOnlyPosition:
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
        or np.isin(obs.tok_ints[:, 0], NONPUBLIC_TOKEN_KINDS).any()
    ):
        raise ValueError("Nonpublic or invalid observation supplied to EntityValueNet")
    return StateOnlyPosition(
        header=torch.from_numpy(np.array(obs.header, copy=True, dtype=np.int32)),
        tok_ints=torch.from_numpy(np.array(obs.tok_ints, copy=True, dtype=np.int32)),
        tok_feats=torch.from_numpy(np.array(obs.tok_feats, copy=True, dtype=np.float32)),
    )


def state_only_from_public(pos: PublicPosition) -> StateOnlyPosition:
    return StateOnlyPosition(
        header=pos.header.to(torch.int32),
        tok_ints=pos.tok_ints.to(torch.int32),
        tok_feats=pos.tok_feats.to(torch.float32),
    )


def collate_states(states: list[StateOnlyPosition]):
    if not states:
        raise ValueError("Empty state batch")
    header = torch.stack([s.header for s in states]).long()
    tok_ints = pad_sequence([s.tok_ints for s in states], batch_first=True).long()
    tok_feats = pad_sequence([s.tok_feats for s in states], batch_first=True).float()
    tok_lens = torch.tensor([len(s.tok_ints) for s in states], dtype=torch.long)
    tok_mask = torch.arange(tok_ints.shape[1])[None, :] < tok_lens[:, None]
    if (
        any(n <= 0 for n in tok_lens.tolist())
        or header.shape[1] != 34
        or tok_ints.shape[-1] != 5
        or tok_feats.shape[-1] != 30
    ):
        raise ValueError("Incompatible format-28 state tensor dimensions")
    return header, tok_ints, tok_feats, tok_mask


class EntityValueNet(nn.Module):
    """Dedicated Entity Attention value network warm-startable from EntityStudent."""

    def __init__(self, architecture: str = "attention", *, width: int = 128, layers: int = 4, dropout: float = 0.05):
        super().__init__()
        if architecture not in ("pool", "attention") or width % 4 or width < 16 or layers < 1:
            raise ValueError("Invalid entity value architecture")
        self.architecture = architecture
        self.width = int(width)
        self.layers = int(layers)
        self.dropout = float(dropout)

        # Mirror EntityStudent state encoder names 1-for-1 for clean warm-start transfer.
        self.id_emb = nn.Embedding(VOCAB_SIZE, width // 2, padding_idx=0)
        self.kind_emb = nn.Embedding(SLOTS, 8)
        self.zone_emb = nn.Embedding(SLOTS, 8)
        self.token = nn.Linear(width // 2 + 16 + 31, width)
        self.owner = nn.Linear(width, width, bias=False)
        self.header = nn.Linear(len(HEADER_NUM) + len(HEADER_IDS) * (width // 2), width)
        if architecture == "attention":
            self.blocks = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        width, 4, 2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
                    )
                    for _ in range(layers)
                ]
            )
        else:
            from .entity_student import EntityMLPBlock
            self.blocks = nn.ModuleList([EntityMLPBlock(width) for _ in range(layers)])
        self.pool = nn.Sequential(nn.Linear(SLOTS * (width + 1) + width, width), nn.LayerNorm(width), nn.GELU())

        # Rich valuation trunk combining pooled entity embedding + direct global header scalars.
        val_in = width + len(HEADER_NUM)
        self.val_mlp = nn.Sequential(
            nn.Linear(val_in, 2 * width),
            nn.LayerNorm(2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        # 4 outputs: [win_run_logit, win_combat_logit, exit_hp_logit, reach_next_logit]
        self.heads = nn.Linear(width, 4)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)

    @staticmethod
    def ids(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x < 0, 0, torch.where(x < VOCAB_SIZE, x, 1))

    @staticmethod
    def _referenced(tokens: torch.Tensor, indices: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        valid = (indices >= 0) & (indices < tokens.shape[1])
        safe = indices.clamp(0, tokens.shape[1] - 1)
        valid = valid & token_mask.gather(1, safe)
        out = tokens.gather(1, safe[..., None].expand(-1, -1, tokens.shape[-1]))
        return out * valid[..., None]

    def load_policy_trunk(self, policy: EntityStudent) -> int:
        """Warm-start shared state-encoder layers from a trained EntityStudent."""
        if (policy.architecture, int(policy.width), int(policy.layers)) != (self.architecture, self.width, self.layers):
            raise ValueError("Policy architecture/width/layers mismatch for EntityValueNet warm-start")
        p_sd = policy.state_dict()
        v_sd = self.state_dict()
        loaded = 0
        for k, val in p_sd.items():
            if k in v_sd and v_sd[k].shape == val.shape:
                v_sd[k] = val.detach().clone()
                loaded += 1
        self.load_state_dict(v_sd, strict=True)
        return loaded

    def forward(self, header: torch.Tensor, ti: torch.Tensor, tf: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Return `(B, 4)` raw logits: `[win_run, win_combat, exit_hp, reach_next]`."""
        kind, vid, zone, owner, extra = ti.unbind(-1)
        zones = zone.clamp(0, SLOTS - 1)
        base = self.token(
            torch.cat(
                (
                    self.id_emb(self.ids(vid)),
                    self.kind_emb(kind.clamp(0, SLOTS - 1)),
                    self.zone_emb(zones),
                    squash(tf),
                    squash(extra.float())[..., None],
                ),
                dim=-1,
            )
        )
        base = base.masked_fill(~token_mask[..., None], 0)
        encoded = base + self.owner(self._referenced(base, owner, token_mask))
        encoded = encoded.masked_fill(~token_mask[..., None], 0)
        for block in self.blocks:
            if self.architecture == "attention":
                encoded = block(encoded, src_key_padding_mask=~token_mask)
                encoded = encoded.masked_fill(~token_mask[..., None], 0)
            else:
                encoded = block(encoded, token_mask)
        membership = torch.nn.functional.one_hot(zones, SLOTS).to(encoded.dtype) * token_mask[..., None]
        counts = membership.sum(1)
        pooled = membership.transpose(1, 2).bmm(encoded) / counts.clamp_min(1)[..., None]
        h_num = squash(header[:, HEADER_NUM].float())
        head = self.header(
            torch.cat((h_num, self.id_emb(self.ids(header[:, HEADER_IDS])).flatten(1)), dim=-1)
        )
        state = self.pool(torch.cat((pooled.flatten(1), counts.log1p(), head), dim=-1))
        val_feat = self.val_mlp(torch.cat((state, h_num), dim=-1))
        return self.heads(val_feat)

    @torch.inference_mode()
    def predict_probs(self, states: list[StateOnlyPosition], device: str | torch.device) -> np.ndarray:
        """Return `(B, 4)` sigmoid probabilities `[win_run, win_combat, exit_hp, reach_next]`."""
        batch = tuple(t.to(device) for t in collate_states(states))
        logits = self(*batch)
        return torch.sigmoid(logits).cpu().numpy()


def save_value_checkpoint(path: Path, model: EntityValueNet, meta: dict) -> str:
    payload = dict(
        schema=VALUE_SCHEMA,
        architecture=model.architecture,
        width=int(model.width),
        layers=int(model.layers),
        dropout=float(model.dropout),
        parameters=int(sum(p.numel() for p in model.parameters())),
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        **meta,
    )
    save_pt(path, payload)
    return file_sha256(path)


def load_value_checkpoint(
    path: Path,
    *,
    expected_sha: str | None = None,
    vocab_sha: str | None = None,
) -> tuple[EntityValueNet, dict]:
    path = Path(path)
    if expected_sha is not None and file_sha256(path) != expected_sha:
        raise ValueError(f"SHA256 mismatch for {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("schema") != VALUE_SCHEMA:
        raise ValueError(f"Unsupported value schema in {path}: {ck.get('schema')}")
    if vocab_sha is not None and ck.get("vocab_sha256") != vocab_sha:
        raise ValueError(f"Vocabulary mismatch in {path}")
    model = EntityValueNet(
        ck["architecture"],
        width=int(ck["width"]),
        layers=int(ck["layers"]),
        dropout=float(ck.get("dropout", 0.05)),
    )
    model.load_state_dict(ck["state"], strict=True)
    model.eval().requires_grad_(False)
    return model, ck


@dataclass
class ContiguousValueShard:
    headers: torch.Tensor       # (N, 34) int32
    tok_ints: torch.Tensor      # (T, 5) int32
    tok_feats: torch.Tensor     # (T, 30) float16
    tok_offsets: torch.Tensor   # (N+1,) int64
    targets: torch.Tensor       # (N, 4) float32: [win_run, win_combat, exit_hp, reach_next]
    masks: torch.Tensor         # (N, 4) float32: validity mask per target
    ascensions: torch.Tensor    # (N,) int16
    rooms: torch.Tensor         # (N,) int8 (0=noncombat, 1=normal, 2=elite, 3=boss)
    sources: torch.Tensor       # (N,) int8 (0=greedy, 1=explore)
    seed_ids: list[str]         # length N
    n: int

    def get(self, idx: int) -> tuple[StateOnlyPosition, torch.Tensor, torch.Tensor]:
        t0, t1 = int(self.tok_offsets[idx]), int(self.tok_offsets[idx + 1])
        pos = StateOnlyPosition(
            header=self.headers[idx],
            tok_ints=self.tok_ints[t0:t1],
            tok_feats=self.tok_feats[t0:t1].to(torch.float32),
        )
        return pos, self.targets[idx], self.masks[idx]


def pack_value_shard(
    runs: list[dict],
    entries: list[tuple[StateOnlyPosition, tuple[float, float, float, float], tuple[float, float, float, float], int, int, int, str]],
) -> dict:
    """Pack `(state, targets4, masks4, ascension, room, source, seed)` tuples compactly (float16 feats)."""
    if not entries:
        return dict(
            schema=VALUE_SHARD_SCHEMA,
            runs=runs,
            headers=torch.empty((0, 34), dtype=torch.int32),
            tok_ints=torch.empty((0, 5), dtype=torch.int32),
            tok_feats=torch.empty((0, 30), dtype=torch.float16),
            tok_offsets=torch.zeros(1, dtype=torch.int64),
            targets=torch.empty((0, 4), dtype=torch.float32),
            masks=torch.empty((0, 4), dtype=torch.float32),
            ascensions=torch.empty(0, dtype=torch.int16),
            rooms=torch.empty(0, dtype=torch.int8),
            sources=torch.empty(0, dtype=torch.int8),
            seed_ids=[],
        )
    states, tgts, msks, ascs, rms, srcs, seeds = zip(*entries, strict=True)
    lengths = [len(s.tok_ints) for s in states]
    # Clamp feats to float16 representable range cleanly before casting.
    tf_cat = torch.cat([s.tok_feats for s in states]).clamp(-65000.0, 65000.0).to(torch.float16)
    return dict(
        schema=VALUE_SHARD_SCHEMA,
        runs=runs,
        headers=torch.stack([s.header for s in states]).to(torch.int32),
        tok_ints=torch.cat([s.tok_ints for s in states]).to(torch.int32),
        tok_feats=tf_cat,
        tok_offsets=torch.tensor(np.cumsum([0, *lengths]), dtype=torch.int64),
        targets=torch.tensor(tgts, dtype=torch.float32),
        masks=torch.tensor(msks, dtype=torch.float32),
        ascensions=torch.tensor(ascs, dtype=torch.int16),
        rooms=torch.tensor(rms, dtype=torch.int8),
        sources=torch.tensor(srcs, dtype=torch.int8),
        seed_ids=list(seeds),
    )


def validate_value_shard(c: dict) -> ContiguousValueShard:
    if c.get("schema") != VALUE_SHARD_SCHEMA:
        raise ValueError(f"Unsupported value shard schema: {c.get('schema')}")
    headers = c["headers"]
    tok_ints = c["tok_ints"]
    tok_feats = c["tok_feats"]
    tok_offsets = c["tok_offsets"]
    targets = c["targets"]
    masks = c["masks"]
    ascensions = c["ascensions"]
    rooms = c["rooms"]
    sources = c["sources"]
    seed_ids = c["seed_ids"]
    n = len(headers)
    if (
        len(tok_offsets) != n + 1
        or int(tok_offsets[0]) != 0
        or int(tok_offsets[-1]) != len(tok_ints)
        or int(tok_offsets[-1]) != len(tok_feats)
        or len(targets) != n
        or len(masks) != n
        or len(seed_ids) != n
    ):
        raise ValueError("Corrupted value shard offsets/lengths")
    if n > 0:
        if (
            headers.shape[1] != 34
            or tok_ints.shape[1] != 5
            or tok_feats.shape[1] != 30
            or (headers[:, 0] != 28).any()
            or torch.isin(tok_ints[:, 0], torch.tensor(NONPUBLIC_TOKEN_KINDS, dtype=tok_ints.dtype)).any()
            or not torch.isfinite(targets).all()
            or not torch.isfinite(masks).all()
        ):
            raise ValueError("Nonpublic or nonfinite entries in value shard")
    return ContiguousValueShard(
        headers=headers,
        tok_ints=tok_ints,
        tok_feats=tok_feats,
        tok_offsets=tok_offsets,
        targets=targets,
        masks=masks,
        ascensions=ascensions,
        rooms=rooms,
        sources=sources,
        seed_ids=seed_ids,
        n=n,
    )


def compute_calibration_metrics(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> dict:
    """Compute BCE, Brier, ECE, and exact Mann-Whitney AUROC for binary labels."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(probs)
    if n == 0:
        return dict(n=0, pos_rate=0.0, mean_pred=0.0, bce=0.0, brier=0.0, ece=0.0, auroc=None)
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    bce = float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))
    brier = float(np.mean((probs - labels) ** 2))
    # Expected Calibration Error (equal-width bins on [0, 1]).
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    # Exact rank-based AUROC (handles ties via average ranks).
    n_pos = int((labels > 0.5).sum())
    n_neg = n - n_pos
    auroc = None
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(probs, kind="mergesort")
        sp = probs[order]
        sl = labels[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sp[j] == sp[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[i:j] = avg_rank
            i = j
        sum_pos_ranks = float(ranks[sl > 0.5].sum())
        auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return dict(
        n=int(n),
        pos_rate=float(labels.mean()),
        mean_pred=float(probs.mean()),
        bce=bce,
        brier=brier,
        ece=float(ece),
        auroc=float(auroc) if auroc is not None else None,
    )
