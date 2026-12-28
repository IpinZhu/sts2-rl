"""Compact contiguous storage and verified loading for public format-28 corpora."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .entity_student import PublicPosition
from .local_core import file_sha256, read_json


NONPUBLIC_TOKEN_KINDS = (17, 20)


@dataclass
class ContiguousShard:
    headers: torch.Tensor
    tok_ints: torch.Tensor
    tok_feats: torch.Tensor
    cand_ints: torch.Tensor
    cand_feats: torch.Tensor
    tok_offsets: torch.Tensor
    cand_offsets: torch.Tensor
    targets: torch.Tensor
    n: int

    def get(self, idx: int) -> tuple[PublicPosition, torch.Tensor]:
        t0, t1 = int(self.tok_offsets[idx]), int(self.tok_offsets[idx + 1])
        c0, c1 = int(self.cand_offsets[idx]), int(self.cand_offsets[idx + 1])
        pos = PublicPosition(
            self.headers[idx],
            self.tok_ints[t0:t1],
            self.tok_feats[t0:t1],
            self.cand_ints[c0:c1],
            self.cand_feats[c0:c1],
        )
        return pos, self.targets[c0:c1]

    def tok_len(self, idx: int) -> int:
        return int(self.tok_offsets[idx + 1]) - int(self.tok_offsets[idx])


def validate_corpus_dict(c: dict) -> ContiguousShard:
    """Vectorized public-schema validation on a packed `public-corpus-shard-v1` dict."""
    if c.get("schema") != "public-corpus-shard-v1":
        raise ValueError(f"Unsupported corpus schema: {c.get('schema')}")
    headers = c["headers"]
    tok_ints = c["tok_ints"]
    tok_feats = c["tok_feats"]
    cand_ints = c["cand_ints"]
    cand_feats = c["cand_feats"]
    tok_offsets = c["tok_offsets"]
    cand_offsets = c["cand_offsets"]
    targets = c["targets"]
    n = len(headers)
    if (
        len(tok_offsets) != n + 1
        or len(cand_offsets) != n + 1
        or int(tok_offsets[0]) != 0
        or int(cand_offsets[0]) != 0
        or int(tok_offsets[-1]) != len(tok_ints)
        or int(tok_offsets[-1]) != len(tok_feats)
        or int(cand_offsets[-1]) != len(cand_ints)
        or int(cand_offsets[-1]) != len(cand_feats)
        or int(cand_offsets[-1]) != len(targets)
    ):
        raise ValueError("Corrupted corpus offsets")
    if n > 0:
        if (
            headers.shape[1] != 34
            or tok_ints.shape[1] != 5
            or tok_feats.shape[1] != 30
            or cand_ints.shape[1] != 5
            or cand_feats.shape[1] != 20
            or (headers[:, 0] != 28).any()
            or torch.isin(tok_ints[:, 0], torch.tensor(NONPUBLIC_TOKEN_KINDS, dtype=tok_ints.dtype)).any()
            or not torch.isfinite(targets).all()
            or (targets < 0).any()
        ):
            raise ValueError("Nonpublic or nonfinite entries in corpus shard")
        cand_lens = cand_offsets[1:] - cand_offsets[:-1]
        tok_lens = tok_offsets[1:] - tok_offsets[:-1]
        if (cand_lens < 2).any() or (tok_lens <= 0).any():
            raise ValueError("Single-action or empty-token entry in corpus shard")
        if (cand_lens != headers[:, 3]).any() or (tok_lens != headers[:, 2]).any():
            raise ValueError("Header counts disagree with corpus offsets")
    return ContiguousShard(
        headers=headers,
        tok_ints=tok_ints,
        tok_feats=tok_feats,
        cand_ints=cand_ints,
        cand_feats=cand_feats,
        tok_offsets=tok_offsets,
        cand_offsets=cand_offsets,
        targets=targets,
        n=n,
    )


def pack_public_samples(runs: list[dict], samples: list[tuple[dict, PublicPosition, torch.Tensor]]) -> dict:
    """Pack `(meta, PublicPosition, target_probs)` tuples into contiguous tensors."""
    if not samples:
        return dict(
            schema="public-corpus-shard-v1",
            runs=runs,
            meta=[],
            headers=torch.empty((0, 34), dtype=torch.int32),
            tok_ints=torch.empty((0, 5), dtype=torch.int32),
            tok_feats=torch.empty((0, 30), dtype=torch.float32),
            cand_ints=torch.empty((0, 5), dtype=torch.int32),
            cand_feats=torch.empty((0, 20), dtype=torch.float32),
            tok_offsets=torch.zeros(1, dtype=torch.int64),
            cand_offsets=torch.zeros(1, dtype=torch.int64),
            targets=torch.empty(0, dtype=torch.float32),
        )
    meta, positions, targets = zip(*samples, strict=True)
    lengths_t = [len(p.tok_ints) for p in positions]
    lengths_c = [len(p.cand_ints) for p in positions]
    return dict(
        schema="public-corpus-shard-v1",
        runs=runs,
        meta=list(meta),
        headers=torch.stack([p.header for p in positions]),
        tok_ints=torch.cat([p.tok_ints for p in positions]),
        tok_feats=torch.cat([p.tok_feats for p in positions]),
        cand_ints=torch.cat([p.cand_ints for p in positions]),
        cand_feats=torch.cat([p.cand_feats for p in positions]),
        tok_offsets=torch.tensor(np.cumsum([0, *lengths_t]), dtype=torch.int64),
        cand_offsets=torch.tensor(np.cumsum([0, *lengths_c]), dtype=torch.int64),
        targets=torch.cat(targets),
    )


class StratifiedCorpus:
    """Memory-compact multi-shard corpus indexed by named training strata."""

    def __init__(self) -> None:
        self.shards: list[ContiguousShard] = []
        self.strata: dict[str, list[tuple[int, int]]] = {}
        self.seeds: set[str] = set()
        self.shard_hashes: dict[str, str] = {}

    def add_shard(
        self,
        tag: str,
        path: Path,
        *,
        blob: dict | None = None,
        classifier,
        allowed_seeds: set[str] | None = None,
    ) -> Counter:
        """Load one `.pt` shard, validate it, and index every sample into a stratum."""
        path = Path(path)
        self.shard_hashes[tag] = file_sha256(path)
        if blob is None:
            blob = torch.load(path, map_location="cpu", weights_only=True)
        c = blob["corpus"] if "corpus" in blob else blob
        shard = validate_corpus_dict(c)
        meta = c.get("meta", [])
        if len(meta) != shard.n:
            raise ValueError(f"Meta length mismatch in {path}")
        shard_idx = len(self.shards)
        counts = Counter()
        kept_any = False
        for i, m in enumerate(meta):
            seed = m["seed"]
            if allowed_seeds is not None and seed not in allowed_seeds:
                continue
            stratum = classifier(shard, i, m)
            if stratum is None:
                continue
            self.strata.setdefault(stratum, []).append((shard_idx, i))
            self.seeds.add(seed)
            counts[stratum] += 1
            kept_any = True
        if kept_any:
            self.shards.append(shard)
        return counts

    def sample_batch(
        self,
        rng: np.random.Generator,
        quota: dict[str, int],
    ) -> list[tuple[PublicPosition, torch.Tensor, str]]:
        """Sample a stratified minibatch sorted by token length for tight padding."""
        items = []
        for stratum, k in quota.items():
            pool = self.strata.get(stratum)
            if not pool:
                raise ValueError(f"Empty stratum requested: {stratum}")
            picks = rng.integers(0, len(pool), size=k)
            for p in picks.tolist():
                si, ei = pool[p]
                pos, tgt = self.shards[si].get(ei)
                items.append((pos, tgt, stratum))
        items.sort(key=lambda x: len(x[0].tok_ints))
        return items

    def summary(self) -> dict:
        return dict(
            shards=len(self.shards),
            unique_seeds=len(self.seeds),
            total_labels=sum(len(v) for v in self.strata.values()),
            strata={k: len(v) for k, v in sorted(self.strata.items())},
        )


def collate_labeled(
    items: list[tuple[PublicPosition, torch.Tensor, str]],
    device: str | torch.device,
):
    from .entity_student import collate_public

    positions = [x[0] for x in items]
    targets = pad_sequence([x[1] for x in items], batch_first=True).to(device)
    batch = tuple(t.to(device) for t in collate_public(positions))
    return batch, targets


def iter_microbatches(items, *, max_items: int = 64, max_cells: int = 4_000_000):
    """Split a length-sorted batch into attention-memory-safe microbatches."""
    cur, longest = [], 0
    for item in items:
        n_tok = len(item[0].tok_ints)
        proposed = max(longest, n_tok)
        if cur and (len(cur) >= max_items or (len(cur) + 1) * proposed * proposed > max_cells):
            yield cur
            cur, longest = [], 0
        cur.append(item)
        longest = max(longest, n_tok)
    if cur:
        yield cur


def verified_summary_shards(folder: Path, *, summary_name: str = "summary.json") -> list[Path]:
    """Verify every `.pt` shard hash recorded in a completed archive's summary.json."""
    meta = read_json(folder / summary_name)
    if meta.get("status") != "complete":
        raise ValueError(f"Archive incomplete: {folder}")
    paths = []
    for rel, expected in sorted(meta["hashes"].items()):
        p = folder / rel
        if file_sha256(p) != expected:
            raise ValueError(f"Shard digest mismatch: {p}")
        paths.append(p)
    return paths
