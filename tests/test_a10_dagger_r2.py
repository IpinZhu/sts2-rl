"""Unit tests for Round-2 A10 on-policy DAgger pipeline."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import eval_a10_unified_r2 as r2_eval
from scripts import eval_rq2_on_strong as rq2_strong
from scripts import train_a10_unified_r2 as r2_train
from sts2_rl.local_core import assert_disjoint_seeds


def _fake_shard(act0: int, in_combat: bool, room: int):
    headers = torch.zeros((1, 34), dtype=torch.int32)
    headers[0, 0] = 28
    headers[0, 6] = act0
    headers[0, 11] = 1 if in_combat else 0
    tok_feats = torch.zeros((1, 30), dtype=torch.float32)
    tok_feats[0, 14] = float(room)
    tok_offsets = torch.tensor([0, 1], dtype=torch.int64)
    return SimpleNamespace(headers=headers, tok_feats=tok_feats, tok_offsets=tok_offsets)


class A10DaggerR2Tests(unittest.TestCase):
    def test_seed_disjointness_from_all_prior_runs(self):
        assert_disjoint_seeds(
            r2_col.all_prior_seeds_before_r2(),
            r2_col.A10_TRAIN_SEEDS,
            r2_col.A10_VALID_SEEDS,
            r2_col.A10_EVAL_SEEDS,
            r2_col.A0_EVAL_SEEDS,
        )
        self.assertEqual(len(r2_col.A10_TRAIN_SEEDS), 1024)
        self.assertEqual(len(r2_col.A10_VALID_SEEDS), 128)
        self.assertEqual(len(r2_col.A10_EVAL_SEEDS), 1024)
        self.assertEqual(len(r2_col.A0_EVAL_SEEDS), 1024)

    def test_strong_rq2_seed_disjointness(self):
        prior_and_r2 = (
            r2_col.all_prior_seeds_before_r2()
            | set(r2_col.A10_TRAIN_SEEDS)
            | set(r2_col.A10_VALID_SEEDS)
            | set(r2_col.A10_EVAL_SEEDS)
            | set(r2_col.A0_EVAL_SEEDS)
        )
        assert_disjoint_seeds(prior_and_r2, rq2_strong.A10_SEEDS, rq2_strong.A0_SEEDS)
        self.assertEqual(len(rq2_strong.A10_SEEDS), 512)
        self.assertEqual(len(rq2_strong.A0_SEEDS), 512)

    def test_strata_quota_emphasizes_act3_double_boss(self):
        self.assertEqual(sum(r2_train.STRATA_QUOTA.values()), r2_train.CFG["batch_size"])
        self.assertEqual(r2_train.STRATA_QUOTA["a10_boss_act3"], 48)
        self.assertEqual(sum(v for k, v in r2_train.STRATA_QUOTA.items() if k.startswith("a10_")), 192)
        self.assertEqual(sum(v for k, v in r2_train.STRATA_QUOTA.items() if k.startswith("a0_")), 64)

    def test_classifiers(self):
        self.assertEqual(r2_train.classify_a10_r2(_fake_shard(2, True, 3), 0, dict(source="r1_student")), "a10_boss_act3")
        self.assertEqual(r2_train.classify_a10_r2(_fake_shard(0, False, 0), 0, dict(source="r1_student")), "a10_strategy_student")
        self.assertEqual(r2_train.classify_a10_r2(_fake_shard(1, True, 2), 0, dict(source="teacher")), "a10_elite_act1_act2")
        self.assertEqual(r2_train.classify_a0_anchor(_fake_shard(2, True, 3), 0, {}), "a0_boss")
        self.assertEqual(r2_train.classify_a0_anchor(_fake_shard(0, False, 0), 0, {}), "a0_strategy")

    def test_r2_eval_summary(self):
        def mk(seed, outcome, act, floor, room, final):
            return dict(
                run=dict(seed=seed, outcome=outcome, reason=None, act=act, floor=floor, decisions=90),
                tape=[0],
                boss_entries=[True, act >= 1, final],
                last_room=room,
            )
        seeds = ["LZNE000000", "LZNE000001"]
        batch = dict(
            R1=[mk(seeds[0], "lost", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
            R2=[mk(seeds[0], "won", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
        )
        rows = r2_eval.flatten_batch(batch, seeds)
        sm = r2_eval.summarize_rows(rows, 10)
        self.assertEqual(sm["paired"]["net"], 1)
        self.assertEqual(sm["arms"]["R1"]["deaths"]["act3_boss"], 1)


if __name__ == "__main__":
    unittest.main()
