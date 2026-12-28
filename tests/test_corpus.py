"""Unit tests for contiguous format-28 corpus packing, validation, and stratified sampling."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from sts2_rl.corpus import (
    StratifiedCorpus,
    collate_labeled,
    iter_microbatches,
    pack_public_samples,
    validate_corpus_dict,
)
from sts2_rl.entity_student import PublicPosition


def make_sample(seed: str, n_tok: int, n_cand: int, *, in_combat: bool, act: int, room: int, source: str):
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    header[2] = n_tok
    header[3] = n_cand
    header[6] = act - 1
    header[11] = int(in_combat)
    tok_ints = torch.zeros((n_tok, 5), dtype=torch.int32)
    tok_ints[:, 0] = 2
    tok_feats = torch.zeros((n_tok, 30), dtype=torch.float32)
    tok_feats[0, 14] = float(room)
    cand_ints = torch.zeros((n_cand, 5), dtype=torch.int32)
    cand_ints[:, 0] = 2
    cand_feats = torch.zeros((n_cand, 20), dtype=torch.float32)
    pos = PublicPosition(header, tok_ints, tok_feats, cand_ints, cand_feats)
    probs = torch.full((n_cand,), 1.0 / n_cand, dtype=torch.float32)
    meta = dict(seed=seed, source=source, act=act, combat=in_combat, room=room)
    return meta, pos, probs


class CorpusTest(unittest.TestCase):
    def test_pack_validate_and_stratified_sampling(self):
        samples = [
            make_sample("S1", 10, 3, in_combat=False, act=1, room=0, source="teacher"),
            make_sample("S2", 25, 4, in_combat=True, act=2, room=3, source="G2"),
            make_sample("S3", 15, 2, in_combat=True, act=1, room=2, source="teacher"),
        ]
        packed = pack_public_samples([], samples)
        shard = validate_corpus_dict(packed)
        self.assertEqual(shard.n, 3)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shard.pt"
            torch.save(dict(corpus=packed), p)
            corpus = StratifiedCorpus()
            counts = corpus.add_shard(
                "t0",
                p,
                classifier=lambda sh, idx, m: "strategy" if not m["combat"] else f"room{m['room']}",
            )
            self.assertEqual(dict(counts), {"strategy": 1, "room3": 1, "room2": 1})
            rng = np.random.default_rng(0)
            batch = corpus.sample_batch(rng, {"strategy": 2, "room3": 2, "room2": 2})
            self.assertEqual(len(batch), 6)
            lengths = [len(x[0].tok_ints) for x in batch]
            self.assertEqual(lengths, sorted(lengths))
            mbs = list(iter_microbatches(batch, max_items=3))
            self.assertEqual(sum(len(m) for m in mbs), 6)
            inputs, targets = collate_labeled(mbs[0], "cpu")
            self.assertEqual(inputs[0].shape[0], len(mbs[0]))
            self.assertEqual(targets.shape[0], len(mbs[0]))

    def test_rejects_nonpublic_tokens(self):
        meta, pos, probs = make_sample("S1", 5, 2, in_combat=False, act=1, room=0, source="teacher")
        pos.tok_ints[2, 0] = 20  # ORACLE nonpublic token
        packed = pack_public_samples([], [(meta, pos, probs)])
        with self.assertRaises(ValueError):
            validate_corpus_dict(packed)


if __name__ == "__main__":
    unittest.main()
