"""Independent candidate policies over public format-28 entities and actions."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot
from torch.nn.utils.rnn import pad_sequence

from .student import VOCAB_SIZE

RAW_SCHEMA = "alphadefect-public-entity-v1"
HEADER_NUM = (1, 6, 7, 8, 9, 10, 11, 12, 18, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33)
HEADER_IDS = (16, 17, 21, 22)
SLOTS = 32


@dataclass
class PublicPosition:
    header: torch.Tensor
    tok_ints: torch.Tensor
    tok_feats: torch.Tensor
    cand_ints: torch.Tensor
    cand_feats: torch.Tensor


def public_position(obs):
    """Do not retain actual hidden draw order, seed, or external metadata."""
    if (int(obs.header[0]) != 28 or obs.num_actions <= 0 or obs.done or obs.stuck or obs.extra
        or np.any(obs.tok_priv) or np.isin(obs.tok_ints[:, 0], (17, 20)).any()):
        raise ValueError("Nonpublic or invalid observation supplied to entity student")
    fields = [torch.from_numpy(np.array(getattr(obs, field), copy=True)) for field in
              ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")]
    return PublicPosition(*fields)


def collate_public(positions):
    if not positions:
        raise ValueError("Empty public batch")
    header = torch.stack([p.header for p in positions]).long()
    tok_ints = pad_sequence([p.tok_ints for p in positions], batch_first=True).long()
    tok_feats = pad_sequence([p.tok_feats for p in positions], batch_first=True).float()
    cand_ints = pad_sequence([p.cand_ints for p in positions], batch_first=True).long()
    cand_feats = pad_sequence([p.cand_feats for p in positions], batch_first=True).float()
    tok_lens = torch.tensor([len(p.tok_ints) for p in positions])
    cand_lens = torch.tensor([len(p.cand_ints) for p in positions])
    tok_mask = torch.arange(tok_ints.shape[1])[None, :] < tok_lens[:, None]
    legal = torch.arange(cand_ints.shape[1])[None, :] < cand_lens[:, None]
    if (any(n <= 0 for n in tok_lens) or any(n <= 0 for n in cand_lens)
        or header.shape[1] != 34 or tok_ints.shape[-1] != 5 or cand_ints.shape[-1] != 5
        or tok_feats.shape[-1] != 30 or cand_feats.shape[-1] != 20):
        raise ValueError("Incompatible format-28 public tensor dimensions")
    return header, tok_ints, tok_feats, cand_ints, cand_feats, tok_mask, legal


def squash(x):
    return x.sign() * x.abs().clamp_max(1e4).log1p()


def referenced(tokens, indices, token_mask):
    """Indices refer only to entities in the same observed frame; -1 is absent."""
    valid = (indices >= 0) & (indices < tokens.shape[1])
    safe = indices.clamp(0, tokens.shape[1] - 1)
    valid = valid & token_mask.gather(1, safe)
    out = tokens.gather(1, safe[..., None].expand(-1, -1, tokens.shape[-1]))
    return out * valid[..., None]


class EntityMLPBlock(nn.Module):
    """Token-wise capacity control with no cross-token attention."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, mask):
        return (x + self.ff(self.norm(x))).masked_fill(~mask[..., None], 0)


class EntityStudent(nn.Module):
    """Share all features and action head between pooled MLP and attention variants."""
    def __init__(self, architecture, *, width=64, layers=2):
        super().__init__()
        if architecture not in ("pool", "attention") or width % 4 or width < 16 or layers < 1:
            raise ValueError("Invalid entity architecture")
        self.architecture, self.width, self.layers = architecture, width, layers
        self.id_emb = nn.Embedding(VOCAB_SIZE, width // 2, padding_idx=0)
        self.kind_emb = nn.Embedding(SLOTS, 8)
        self.zone_emb = nn.Embedding(SLOTS, 8)
        self.action_emb = nn.Embedding(SLOTS, 8)
        self.token = nn.Linear(width // 2 + 16 + 31, width)
        self.owner = nn.Linear(width, width, bias=False)
        self.header = nn.Linear(len(HEADER_NUM) + len(HEADER_IDS) * (width // 2), width)
        if architecture == "attention":
            self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0,
                                                                   activation="gelu", batch_first=True, norm_first=True)
                                         for _ in range(layers)])
        else:
            self.blocks = nn.ModuleList([EntityMLPBlock(width) for _ in range(layers)])
        self.pool = nn.Sequential(nn.Linear(SLOTS * (width + 1) + width, width), nn.LayerNorm(width), nn.GELU())
        self.score = nn.Sequential(nn.Linear(3 * width + width // 2 + 8 + 20, 2 * width), nn.GELU(), nn.Linear(2 * width, 1))

    @staticmethod
    def ids(x):
        # Negative means absent. Other out-of-vocabulary IDs use the existing unknown row.
        return torch.where(x < 0, 0, torch.where(x < VOCAB_SIZE, x, 1))

    def forward(self, header, ti, tf, ci, cf, token_mask, legal):
        kind, vid, zone, owner, extra = ti.unbind(-1)
        zones = zone.clamp(0, SLOTS - 1)
        base = self.token(torch.cat((self.id_emb(self.ids(vid)), self.kind_emb(kind.clamp(0, SLOTS - 1)),
                                     self.zone_emb(zones), squash(tf), squash(extra.float())[..., None]), dim=-1))
        base = base.masked_fill(~token_mask[..., None], 0)
        encoded = base + self.owner(referenced(base, owner, token_mask))
        encoded = encoded.masked_fill(~token_mask[..., None], 0)
        for block in self.blocks:
            if self.architecture == "attention":
                encoded = block(encoded, src_key_padding_mask=~token_mask)
                encoded = encoded.masked_fill(~token_mask[..., None], 0)
            else:
                encoded = block(encoded, token_mask)
        # Pool by public entity zone. Keep counts, not a hidden or absolute token ordering.
        membership = one_hot(zones, SLOTS).to(encoded.dtype) * token_mask[..., None]
        counts = membership.sum(1)
        pooled = membership.transpose(1, 2).bmm(encoded) / counts.clamp_min(1)[..., None]
        head = self.header(torch.cat((squash(header[:, HEADER_NUM].float()),
                                      self.id_emb(self.ids(header[:, HEADER_IDS])).flatten(1)), dim=-1))
        state = self.pool(torch.cat((pooled.flatten(1), counts.log1p(), head), dim=-1))
        action, a, b, key, _ = ci.unbind(-1)
        scores = self.score(torch.cat((state[:, None, :].expand(-1, ci.shape[1], -1),
                                       referenced(encoded, a, token_mask), referenced(encoded, b, token_mask),
                                       self.id_emb(self.ids(key)), self.action_emb(action.clamp(0, SLOTS - 1)), squash(cf)), dim=-1)).squeeze(-1)
        return scores.masked_fill(~legal, -torch.inf)
