"""Unit tests for Stage 1A/1B strictly-NoSL Public Value Network & self-play corpus."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts import collect_value_corpus as vcol
from scripts import train_public_value_net as vtrain
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import assert_disjoint_seeds
from sts2_rl.value_net import (
    EntityValueNet,
    StateOnlyPosition,
    collate_states,
    compute_calibration_metrics,
    load_value_checkpoint,
    pack_value_shard,
    save_value_checkpoint,
    validate_value_shard,
)


def _dummy_state(act0: int = 0, n_tok: int = 5) -> StateOnlyPosition:
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    header[6] = act0
    tok_ints = torch.zeros((n_tok, 5), dtype=torch.int32)
    tok_ints[:, 0] = 1
    tok_feats = torch.randn((n_tok, 30), dtype=torch.float32)
    return StateOnlyPosition(header, tok_ints, tok_feats)


class PublicValueNetTests(unittest.TestCase):
    def test_seed_namespaces_strictly_disjoint_from_all_prior(self):
        assert_disjoint_seeds(
            vcol.all_prior_seeds_before_vmp(),
            vcol.A10_TRAIN_SEEDS,
            vcol.A10_VALID_SEEDS,
            vcol.A0_TRAIN_SEEDS,
            vcol.A0_VALID_SEEDS,
            vcol.MPC_CALIB_SEEDS,
            vcol.MPC_A10_EVAL_SEEDS,
            vcol.MPC_A0_EVAL_SEEDS,
        )
        self.assertEqual(len(vcol.A10_TRAIN_SEEDS), 4096)
        self.assertEqual(len(vcol.A10_VALID_SEEDS), 512)
        self.assertEqual(len(vcol.A0_TRAIN_SEEDS), 1024)
        self.assertEqual(len(vcol.A0_VALID_SEEDS), 128)

    def test_warm_start_from_entity_student_and_roundtrip_checkpoint(self):
        torch.manual_seed(7)
        pol = EntityStudent("attention", width=16, layers=2)
        vnet = EntityValueNet("attention", width=16, layers=2)
        n_loaded = vnet.load_policy_trunk(pol)
        self.assertGreater(n_loaded, 10)
        self.assertTrue(torch.equal(vnet.id_emb.weight, pol.id_emb.weight))
        self.assertTrue(torch.equal(vnet.token.weight, pol.token.weight))

        states = [_dummy_state(0, 4), _dummy_state(2, 7)]
        probs = vnet.predict_probs(states, "cpu")
        self.assertEqual(probs.shape, (2, 4))
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "val.pt"
            sha = save_value_checkpoint(p, vnet, dict(vocab_sha256="abc", teacher_used=False))
            vnet2, ck = load_value_checkpoint(p, expected_sha=sha, vocab_sha="abc")
            self.assertFalse(ck["teacher_used"])
            probs2 = vnet2.predict_probs(states, "cpu")
            np.testing.assert_allclose(probs, probs2, atol=1e-6)

    def test_value_shard_pack_validate_and_reject_nonpublic_tokens(self):
        s0, s1 = _dummy_state(0, 4), _dummy_state(2, 6)
        entries = [
            (s0, (1.0, 1.0, 0.85, 1.0), (1.0, 1.0, 1.0, 1.0), 10, 3, 0, "VMPT000000"),
            (s1, (0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 1.0), 0, 0, 1, "VMP0000000"),
        ]
        blob = pack_value_shard([], entries)
        sh = validate_value_shard(blob)
        self.assertEqual(sh.n, 2)
        p0, t0, m0 = sh.get(0)
        self.assertTrue(torch.equal(p0.header, s0.header))
        self.assertAlmostEqual(float(t0[2]), 0.85, places=5)
        self.assertEqual(float(m0[1]), 1.0)

        # Reject nonpublic token kind 17 / 20.
        bad = dict(blob)
        bad_ti = blob["tok_ints"].clone()
        bad_ti[0, 0] = 17
        bad["tok_ints"] = bad_ti
        with self.assertRaises(ValueError):
            validate_value_shard(bad)

    def test_calibration_metrics_and_episode_labeling(self):
        probs = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0.0, 0.0, 1.0, 1.0])
        m = compute_calibration_metrics(probs, labels)
        self.assertAlmostEqual(m["auroc"], 1.0, places=6)
        self.assertLess(m["brier"], 0.05)

        # Non-normal episodes (truncated/engine_failed) must yield zero value entries!
        s = _dummy_state(1, 4)
        raw = [(s, True, 2, 1, 0, 0)]
        self.assertEqual(
            vcol._finalize_episode_entries(raw, outcome="truncated", final_act=1, ascension=10, source_flag=0, seed="S", combat_exits={}),
            [],
        )
        ok = vcol._finalize_episode_entries(
            raw, outcome="lost", final_act=2, ascension=10, source_flag=0, seed="S", combat_exits={0: (True, 0.6)}
        )
        self.assertEqual(len(ok), 1)
        tgts, msks = ok[0][1], ok[0][2]
        self.assertEqual(tgts, (0.0, 1.0, 0.6, 1.0))  # lost run, won combat at 60% HP, reached Act 3!
        self.assertEqual(msks, (1.0, 1.0, 1.0, 1.0))

    def test_strata_quota_sums_to_batch_size(self):
        self.assertEqual(sum(vtrain.STRATA_QUOTA.values()), vtrain.DEFAULT_CFG["batch_size"])
        self.assertEqual(vtrain.classify_value_state(10, 2, 3), "a10_boss_act3")
        self.assertEqual(vtrain.classify_value_state(10, 0, 0), "a10_strat_act1")
        self.assertEqual(vtrain.classify_value_state(0, 1, 2), "a0_boss_elite")


if __name__ == "__main__":
    unittest.main()
