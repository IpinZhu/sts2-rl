"""Unit tests for v0.115.0 A10 cross-ascension migration pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from scripts import collect_a10_migration_corpus as col
from scripts import eval_a10_unified as ev
from scripts import train_a10_unified as tr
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


class A10MigrationTests(unittest.TestCase):
    def test_seed_namespaces_strictly_disjoint(self):
        assert_disjoint_seeds(
            col.all_prior_v115_seeds(),
            col.A10_TRAIN_SEEDS,
            col.A10_VALID_SEEDS,
            col.A0_TRAIN_SEEDS,
            col.A0_VALID_SEEDS,
            col.A10_EVAL_SEEDS,
            col.A0_EVAL_SEEDS,
        )
        self.assertEqual(len(col.A10_TRAIN_SEEDS), 768)
        self.assertEqual(len(col.A10_VALID_SEEDS), 96)
        self.assertEqual(len(col.A0_TRAIN_SEEDS), 256)
        self.assertEqual(len(col.A0_VALID_SEEDS), 64)
        self.assertEqual(len(col.A10_EVAL_SEEDS), 1024)
        self.assertEqual(len(col.A0_EVAL_SEEDS), 1024)

    def test_strata_quota_and_classification(self):
        self.assertEqual(sum(tr.STRATA_QUOTA.values()), tr.CFG["batch_size"])
        a10_total = sum(v for k, v in tr.STRATA_QUOTA.items() if k.startswith("a10_"))
        a0_total = sum(v for k, v in tr.STRATA_QUOTA.items() if k.startswith("a0_"))
        self.assertEqual(a10_total, 192)
        self.assertEqual(a0_total, 64)

        cases = [
            # (asc, act0, in_combat, room, source, expected)
            (10, 0, False, 0, "teacher", "a10_strategy_teacher"),
            (10, 1, False, 0, "unified_a0", "a10_strategy_student"),
            (10, 0, True, 1, "teacher", "a10_normal_teacher"),
            (10, 2, True, 1, "unified_a0", "a10_normal_student"),
            (10, 0, True, 2, "unified_a0", "a10_elite_act1_act2"),
            (10, 1, True, 2, "teacher", "a10_elite_act1_act2"),
            (10, 2, True, 2, "teacher", "a10_normal_teacher"),
            (10, 0, True, 3, "teacher", "a10_boss_act1"),
            (10, 1, True, 3, "unified_a0", "a10_boss_act2"),
            (10, 2, True, 3, "teacher", "a10_boss_act3"),
            (0, 0, False, 0, "teacher", "a0_strategy"),
            (0, 1, True, 1, "unified_a0", "a0_normal"),
            (0, 0, True, 2, "teacher", "a0_elite"),
            (0, 2, True, 3, "unified_a0", "a0_boss"),
        ]
        for asc, act0, ic, room, src, expected in cases:
            sh = _fake_shard(act0, ic, room)
            got = tr.classify_sample(sh, 0, dict(ascension=asc, source=src))
            self.assertEqual(got, expected)

    def test_lr_schedule_bounds(self):
        cfg = tr.CFG
        self.assertAlmostEqual(tr.lr_at_step(0, cfg), cfg["lr"] / cfg["warmup_updates"])
        self.assertAlmostEqual(tr.lr_at_step(cfg["warmup_updates"] - 1, cfg), cfg["lr"])
        self.assertAlmostEqual(tr.lr_at_step(cfg["updates"], cfg), cfg["min_lr"])

    def test_should_record_keeps_elites_bosses_and_strides_normal(self):
        def mk_obs(n_act: int, in_combat: bool, room: int):
            tf = torch.zeros((1, 30), dtype=torch.float32)
            tf[0, 14] = float(room)
            return SimpleNamespace(num_actions=n_act, in_combat=in_combat, tok_feats=tf)

        self.assertEqual(col.should_record(mk_obs(1, False, 0), 0), (False, 0))
        self.assertEqual(col.should_record(mk_obs(3, False, 0), 0), (True, 0))
        self.assertEqual(col.should_record(mk_obs(4, True, 2), 1), (True, 1))
        self.assertEqual(col.should_record(mk_obs(4, True, 3), 1), (True, 1))
        self.assertEqual(col.should_record(mk_obs(4, True, 1), 0), (True, 1))
        self.assertEqual(col.should_record(mk_obs(4, True, 1), 1), (False, 2))
        self.assertEqual(col.should_record(mk_obs(4, True, 1), 2), (True, 3))

    def test_eval_flatten_and_summary(self):
        def mk_res(seed, outcome, act, floor, room, final):
            return dict(
                run=dict(seed=seed, outcome=outcome, reason=None, act=act, floor=floor, decisions=100),
                tape=[0, 1],
                boss_entries=[act >= 0, act >= 1, final],
                last_room=room,
            )

        seeds = ["LZME000000", "LZME000001", "LZME000002"]
        batch = dict(
            Unified128x4=[
                mk_res(seeds[0], "lost", 0, 16, 3, False),
                mk_res(seeds[1], "won", 2, 50, 3, True),
                mk_res(seeds[2], "lost", 2, 50, 3, True),
            ],
            UnifiedA0A10=[
                mk_res(seeds[0], "won", 2, 50, 3, True),
                mk_res(seeds[1], "won", 2, 50, 3, True),
                mk_res(seeds[2], "won", 2, 50, 3, True),
            ],
        )
        rows = ev.flatten_batch(batch, seeds)
        sm = ev.summarize_rows(rows, ascension=10)
        self.assertEqual(sm["paired"]["control"], 1)
        self.assertEqual(sm["paired"]["treatment"], 3)
        self.assertEqual(sm["paired"]["net"], 2)
        self.assertEqual(sm["arms"]["Unified128x4"]["deaths"]["act1_boss"], 1)
        self.assertEqual(sm["arms"]["Unified128x4"]["deaths"]["act3_boss"], 1)

    def test_shell_runner_uses_lf_line_endings(self):
        raw = (Path(__file__).resolve().parents[1] / "scripts/run_server_a10_migration.sh").read_bytes()
        self.assertNotIn(b"\r", raw, "Linux shell runner must use LF line endings, not CRLF")
        self.assertNotIn(b"\x00", raw)


if __name__ == "__main__":
    unittest.main()
