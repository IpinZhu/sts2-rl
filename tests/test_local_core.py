"""Unit tests for decoupled local_core helpers and scaled EntityStudent I/O."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from sts2_rl.entity_student import EntityStudent, PublicPosition, RAW_SCHEMA
from sts2_rl.local_core import (
    assert_disjoint_seeds,
    decide_band,
    exact_two_sided_sign_p,
    load_entity_checkpoint,
    paired_win_summary,
    save_entity_checkpoint,
    stable_greedy_select,
)


def dummy_position(n_tok=4, n_cand=3):
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    header[2] = n_tok
    header[3] = n_cand
    tok_ints = torch.zeros((n_tok, 5), dtype=torch.int32)
    tok_ints[:, 0] = 2
    tok_feats = torch.zeros((n_tok, 30), dtype=torch.float32)
    cand_ints = torch.zeros((n_cand, 5), dtype=torch.int32)
    cand_ints[:, 0] = 2
    cand_feats = torch.zeros((n_cand, 20), dtype=torch.float32)
    return PublicPosition(header, tok_ints, tok_feats, cand_ints, cand_feats)


class LocalCoreTest(unittest.TestCase):
    def test_scaled_entity_checkpoint_roundtrip(self):
        torch.manual_seed(7)
        model = EntityStudent("attention", width=128, layers=4).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_526_657)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "Unified.pt"
            digest = save_entity_checkpoint(
                ckpt,
                model,
                dict(arm="Unified", vocab_sha256="abc123", train_seeds=["S1"], validation_seeds=["V1"]),
            )
            loaded, meta = load_entity_checkpoint(
                ckpt, expected_sha=digest, vocab_sha="abc123", expected_arm="Unified"
            )
            self.assertEqual(meta["width"], 128)
            self.assertEqual(meta["layers"], 4)
            self.assertEqual(meta["schema"], RAW_SCHEMA)
            pos = [dummy_position(5, 4), dummy_position(3, 2)]
            c1, _, _ = stable_greedy_select(model, pos)
            c2, _, _ = stable_greedy_select(loaded, pos)
            self.assertEqual(c1, c2)

    def test_decide_band_prefers_first_within_tolerance(self):
        vals = np.array([[1.00000, 1.00008, 0.2], [0.1, 2.0, 2.0005]], dtype=np.float32)
        choices, border = decide_band(vals, tolerance=1e-4)
        self.assertEqual(choices.tolist(), [0, 2])
        self.assertTrue(bool(border[0]))
        self.assertFalse(bool(border[1]))

    def test_paired_win_summary_and_bounds(self):
        rows = [
            {"Base": "lost", "New": "won"},
            {"Base": "lost", "New": "won"},
            {"Base": "won", "New": "lost"},
            {"Base": "won", "New": "won"},
            {"Base": "won", "New": "truncated"},
        ]
        summary = paired_win_summary(rows, "Base", "New")
        self.assertEqual(summary["complete_pairs"], 4)
        self.assertEqual(summary["unknown_pairs"], 1)
        self.assertEqual(summary["gained"], 2)
        self.assertEqual(summary["lost"], 1)
        self.assertEqual(summary["net"], 1)
        # Unknown pair has Base=won, New in {0,1} -> diff in {-1, 0} -> bounds [0, 1]
        self.assertEqual(summary["net_bounds"], [0, 1])
        self.assertAlmostEqual(exact_two_sided_sign_p(2, 1), 1.0)
        self.assertAlmostEqual(exact_two_sided_sign_p(10, 0), 2.0 / 1024.0, places=9)

    def test_assert_disjoint_seeds_detects_overlap(self):
        assert_disjoint_seeds(["A1", "A2"], ["B1", "B2"])
        with self.assertRaises(ValueError):
            assert_disjoint_seeds(["A1", "A2"], ["A2", "B1"])


if __name__ == "__main__":
    unittest.main()
