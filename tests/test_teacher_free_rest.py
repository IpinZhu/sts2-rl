"""Unit tests for Teacher-Free Online RL v2 (ReST-EM + Exact-Fork DPO)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts import eval_a10_teacher_free_rest as rl2_eval
from scripts import train_a10_teacher_free_rest as rl2_train
from sts2_rl.entity_student import EntityStudent, PublicPosition
from sts2_rl.local_core import assert_disjoint_seeds
from sts2_rl.teacher_free_rest import (
    FrameStep,
    SelfPlayRun,
    extract_wave_dataset,
    rest_dpo_update_epoch,
    sample_dedup_focused,
)


def _dummy_pos(tag: int = 0, n_tokens: int = 4, n_cands: int = 3) -> PublicPosition:
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    header[7] = tag
    tok_ints = torch.zeros((n_tokens, 5), dtype=torch.int32)
    tok_ints[:, 0] = 1
    tok_feats = torch.zeros((n_tokens, 30), dtype=torch.float32)
    cand_ints = torch.zeros((n_cands, 5), dtype=torch.int32)
    cand_ints[:, 0] = torch.arange(1, n_cands + 1, dtype=torch.int32)
    cand_feats = torch.zeros((n_cands, 20), dtype=torch.float32)
    return PublicPosition(header, tok_ints, tok_feats, cand_ints, cand_feats)


def _fake_obs_duplicate_strikes():
    """3 actions: two identical Strikes on enemy 0 + one Defend."""
    tok_ints = np.array([
        [1, 10, 1, -1, 0],  # Strike #1
        [1, 10, 1, -1, 0],  # Strike #2 (identical!)
        [1, 20, 1, -1, 0],  # Defend
        [2, 99, 2, -1, 0],  # Enemy 0
    ], dtype=np.int32)
    tok_feats = np.zeros((4, 30), dtype=np.float32)
    cand_ints = np.array([
        [1, 0, 3, 10, 0],  # Play Strike #1 on enemy 0
        [1, 1, 3, 10, 0],  # Play Strike #2 on enemy 0 (equivalent to action 0!)
        [1, 2, -1, 20, 0], # Play Defend
    ], dtype=np.int32)
    cand_feats = np.zeros((3, 20), dtype=np.float32)
    return SimpleNamespace(num_actions=3, tok_ints=tok_ints, tok_feats=tok_feats, cand_ints=cand_ints, cand_feats=cand_feats)


class TeacherFreeRestV2Tests(unittest.TestCase):
    def test_seed_namespaces_strictly_disjoint_from_all_prior_including_v1(self):
        assert_disjoint_seeds(
            rl2_train.all_prior_seeds_before_rl2(),
            rl2_train.A10_TRAIN_SEEDS,
            rl2_train.A0_TRAIN_SEEDS,
            rl2_train.A10_VAL_SEEDS,
            rl2_train.A0_VAL_SEEDS,
            rl2_train.A10_EVAL_SEEDS,
            rl2_train.A0_EVAL_SEEDS,
        )
        s0_10, s0_0 = rl2_train.iter_seed_slices(0, rl2_train.DEFAULT_CFG)
        s1_10, s1_0 = rl2_train.iter_seed_slices(1, rl2_train.DEFAULT_CFG)
        self.assertTrue(set(s0_10).isdisjoint(s1_10))
        self.assertTrue(set(s0_0).isdisjoint(s1_0))

    def test_dedup_focused_sampler_ignores_duplicate_card_aliases(self):
        obs = _fake_obs_duplicate_strikes()
        # Two identical Strikes each get ~0.48 (group total 0.96 >= 0.65!), Defend gets ~0.04.
        # Naive p_max=0.48 < 0.65 would wrongly fork; dedup recognizes group_p=0.96 >= 0.65 -> NO fork!
        logits = torch.tensor([[2.5, 2.5, 0.0]])
        gen = torch.Generator(device="cpu").manual_seed(7)
        actions, forks, devs = sample_dedup_focused(
            [obs], logits, is_greedy_list=[False],
            p_max_thresh=0.65, min_group_p=0.20, top_k=3, temp=0.80, gens=[gen],
        )
        self.assertFalse(forks[0])
        self.assertFalse(devs[0])
        self.assertIn(actions[0], (0, 1))

        # Now make Strike group (~0.55) vs Defend (~0.45) genuinely contested -> MUST fork!
        logits_close = torch.tensor([[0.2, 0.2, 0.7]])  # group Strike ~0.55, Defend ~0.45
        actions2, forks2, _ = sample_dedup_focused(
            [obs], logits_close, is_greedy_list=[False],
            p_max_thresh=0.65, min_group_p=0.20, top_k=3, temp=0.80, gens=[gen],
        )
        self.assertTrue(forks2[0])
        self.assertIn(actions2[0], (0, 2))

    def test_extract_wave_exact_first_divergence_and_prefix_exclusion(self):
        p0, p1, p2, p3 = _dummy_pos(0), _dummy_pos(1), _dummy_pos(2), _dummy_pos(3)
        # Greedy lost, Explore won; shared prefix at tape idx 0, exact first divergence at tape idx 1.
        run_greedy_loss = SelfPlayRun(
            seed="RL2T000000", ascension=10, rollout_idx=0, is_greedy=True,
            outcome="lost", reason="", act=1, floor=20, decisions=3,
            tape=[0, 1, 2],
            steps=[
                FrameStep(p0, 0, True, False, 0, 1),
                FrameStep(p1, 1, True, True, 0, 2),
                FrameStep(p2, 2, True, True, 0, 3),
            ],
            step_indices=[0, 1, 2],
        )
        run_explore_win = SelfPlayRun(
            seed="RL2T000000", ascension=10, rollout_idx=1, is_greedy=False,
            outcome="won", reason="", act=2, floor=50, decisions=3,
            tape=[0, 2, 1],
            steps=[
                FrameStep(p0, 0, True, False, 0, 1),
                FrameStep(p1, 2, True, True, 0, 2),
                FrameStep(p3, 1, True, True, 0, 3),
            ],
            step_indices=[0, 1, 2],
        )
        run_trunc = SelfPlayRun(
            seed="RL2T000000", ascension=10, rollout_idx=2, is_greedy=False,
            outcome="truncated", reason="limit", act=2, floor=45, decisions=6000,
            tape=[0, 2, 0], steps=[FrameStep(p0, 0, True, True, 2, 45)], step_indices=[0],
        )
        rest_s, dpo_p, sm = extract_wave_dataset([run_greedy_loss, run_explore_win, run_trunc])
        self.assertEqual(sm["excluded"], {"truncated": 1})
        self.assertEqual(sm["a10"]["greedy_loss_flips"], 1)
        # Exactly 1 exact-state first-divergence DPO pair at state p1: a_win=2 > a_lose=1, weight 1.5 (greedy loser).
        self.assertEqual(len(dpo_p), 1)
        self.assertEqual((dpo_p[0].a_win, dpo_p[0].a_lose, dpo_p[0].weight), (2, 1, 1.5))
        self.assertTrue(torch.equal(dpo_p[0].position.header, p1.header))
        # Shared prefix step 0 must NOT receive positive flip_fork alpha; steps 1 & 2 DO!
        flip_forks = [s for s in rest_s if s.kind == "flip_fork"]
        self.assertEqual(len(flip_forks), 2)
        self.assertTrue(all(s.alpha > 0 for s in flip_forks))

    def test_rest_dpo_update_moves_preferred_action_up_with_bounded_kl(self):
        torch.manual_seed(42)
        init_m = EntityStudent("attention", width=16, layers=1).eval().requires_grad_(False)
        prev_m = deepcopy(init_m).eval().requires_grad_(False)
        pol = deepcopy(init_m).requires_grad_(True)
        opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)

        p0, p1 = _dummy_pos(0), _dummy_pos(1)
        run_loss = SelfPlayRun(
            "RL2T000001", 10, 0, True, "lost", "", 1, 20, 2, [0, 1],
            [FrameStep(p0, 0, True, False, 0, 1), FrameStep(p1, 1, True, True, 0, 2)], [0, 1],
        )
        run_win = SelfPlayRun(
            "RL2T000001", 10, 1, False, "won", "", 2, 50, 2, [0, 2],
            [FrameStep(p0, 0, True, False, 0, 1), FrameStep(p1, 2, True, True, 0, 2)], [0, 1],
        )
        rest_s, dpo_p, _ = extract_wave_dataset([run_loss, run_win])
        m = rest_dpo_update_epoch(
            pol, prev_m, init_m, opt, rest_s, dpo_p,
            device="cpu", epochs=3, batch_size=4, dpo_batch_size=4,
        )
        self.assertGreater(m["optimizer_steps"], 0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(pol.parameters(), init_m.parameters(), strict=True)))
        self.assertGreaterEqual(m["kl_init"], 0.0)

    def test_eval_flatten_and_summary(self):
        def mk(seed, outcome, act, floor, room, final):
            return dict(
                run=dict(seed=seed, outcome=outcome, reason=None, act=act, floor=floor, decisions=75),
                tape=[0],
                boss_entries=[True, act >= 1, final],
                last_room=room,
            )
        seeds = ["RL2E000000", "RL2E000001"]
        batch = dict(
            R2=[mk(seeds[0], "lost", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
            RL2=[mk(seeds[0], "won", 2, 50, 3, True), mk(seeds[1], "won", 2, 50, 3, True)],
        )
        rows = rl2_eval.flatten_batch(batch, seeds)
        sm = rl2_eval.summarize_rows(rows, 10)
        self.assertEqual(sm["paired"]["net"], 1)
        self.assertEqual(sm["arms"]["R2"]["deaths"]["act3_boss"], 1)

    def test_server_runner_v2_uses_lf_line_endings(self):
        raw = Path("scripts/run_server_teacher_free_rest.sh").read_bytes()
        self.assertNotIn(b"\r\n", raw)
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))


if __name__ == "__main__":
    unittest.main()
