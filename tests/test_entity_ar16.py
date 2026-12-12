from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

p = Path(__file__).resolve().parents[1] / "scripts/study_entity_ar16.py"
spec = importlib.util.spec_from_file_location("ar16_test_driver", p)
ar16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar16)


def row(seed, act, outcome="lost", floor=5, decisions=20):
    return dict(seed=seed, outcome=outcome, act=act, floor=floor, decisions=decisions)


def frame(floor, act=0, eligible=2):
    return SimpleNamespace(
        floor=floor, act=act, num_actions=eligible, header=[act, floor],
        tok_ints=np.array([[15, 0, 1, 1, 0]], dtype=np.int32),
        tok_feats=np.zeros((1, 2), dtype=np.float32),
        cand_ints=np.array([[4, 10], [4, 11]], dtype=np.int32)[:eligible],
        cand_feats=np.zeros((eligible, 2), dtype=np.float32),
        decision_kind="combat",
    )


class AR16Tests(unittest.TestCase):
    def test_common_seeds_cohorts_exclude_unknown(self):
        joined = {
            "a": {"G2": row("a", 2, "won"), "F3": row("a", 0), "N3": row("a", 0)},
            "b": {"G2": row("b", 0), "F3": row("b", 1), "N3": row("b", 2)},
            "c": {"G2": row("c", 0, "truncated"), "F3": row("c", 1), "N3": row("c", 1)},
            "d": {"G2": row("d", 1), "F3": row("d", 1), "N3": row("d", 0, floor=8)},
        }
        result = ar16.build_cohorts(joined, 1)
        self.assertEqual(result["cohort_counts"], dict(F3_regression=1, F3_rescue=1,
                                                       N3_regression=2, N3_rescue=1))
        self.assertEqual(result["cohort_seeds"]["N3_regression"], ["a", "d"])
        self.assertEqual(result["shared_regressions"], 1)
        self.assertEqual(result["shared_rescues"], 1)
        self.assertEqual(result["unknown_seeds"], 1)
        self.assertEqual(result["act1_death_floors"]["N3"], {"5": 1, "8": 1})
        self.assertEqual(len(result["sampled"]["N3_regression"]), 1)

    def test_first_split_requires_identical_public_frame(self):
        obs = frame(6)
        base = ar16.candidate_record(obs, 0, {"floor": 6})
        same = ar16.candidate_record(obs, 1, {"floor": 6})
        other = ar16.candidate_record(frame(7), 1, {"floor": 7})
        split = ar16.first_divergence([base, base], [base, same])
        self.assertEqual(split["status"], "verified_first_action_split")
        self.assertEqual(split["prefix_length"], 1)
        self.assertEqual(split["g2_candidate_ints"], [4, 10])
        self.assertEqual(split["alternative_candidate_ints"], [4, 11])
        self.assertEqual(ar16.first_divergence([base], [other])["status"], "public_state_mismatch")
        self.assertEqual(ar16.first_divergence([base], [base])["status"], "no_act1_split")

    def test_reproduction_mismatch_stays_out_of_split_summary(self):
        seed = "AR15E000001"
        traced = {
            "G2": {seed: dict(reproduced=True, actual={"act": 1}, trace=[])},
            "N3": {seed: dict(reproduced=False, actual={"act": 1}, trace=[])},
        }
        joined = {seed: {"G2": row(seed, 1), "N3": row(seed, 0)}}
        summary, _ = ar16.summarize_splits({"N3_regression": [seed]}, traced, joined)
        self.assertEqual(summary["N3_regression"]["statuses"], {"replay_outcome_mismatch": 1})
        self.assertEqual(summary["N3_regression"]["first_split_floors"], {})

    def test_replay_uses_legal_mask_and_act1_tracking(self):
        class Tensor:
            def __init__(self, data):
                self.data = np.array(data)
            def masked_fill(self, mask, value):
                return Tensor(np.where(mask, value, self.data))
            def argmax(self, dim=-1):
                return self.data.argmax(axis=dim)

        class Engine:
            def __init__(self):
                self.calls = []
            def call(self, requests):
                self.calls.append(requests)
                step = len(self.calls)
                if step == 1:
                    return {0: (frame(1, eligible=1), None)}
                if step == 2:
                    return {0: (frame(2), None)}
                if step == 3:
                    return {0: (frame(17, act=1, eligible=1), None)}
                return {0: (frame(18, act=1), "won")}

        train = SimpleNamespace(
            Game=lambda seed: SimpleNamespace(seed=seed, decisions=0),
            episode=lambda g, result, reason: row(g.seed, g.act, result, g.floor, g.decisions),
            outcome=lambda obs, err, n, cap: (err, None),
            request=lambda seed: {"op": "reset", "seed": seed},
            set_frame=lambda g, obs: (setattr(g, "act", obs.act), setattr(g, "floor", obs.floor)),
        )

        class Model:
            def parameters(self):
                yield SimpleNamespace(device="cpu")
            def __call__(self, *args):
                return Tensor([[0., 1., 5.]])  # Largest padded entry is illegal.

        ar7 = SimpleNamespace(Sample=lambda *args: args,
                              batch_positions=lambda samples, dev: (np.array([[True, True, False]]),))
        modules = {
            "torch": SimpleNamespace(inference_mode=nullcontext, inf=float("inf")),
            "scripts.train_alphadefect_ppo": train,
            "scripts.study_teacher_guidance": SimpleNamespace(check_budget=lambda args: None, check_visible=lambda obs: None),
            "sts2_rl.entity_student": SimpleNamespace(public_position=lambda obs: obs),
        }
        engine = Engine()
        with patch.dict(sys.modules, modules):
            rows, traces = ar16.replay_batch(engine, ["seed"], Model(), ar7, object(), {"max_decisions": 6000})
        self.assertEqual(rows, [row("seed", 1, "won", 18, 3)])
        self.assertEqual([r["action"] for r in traces[0]], [0, 1])
        self.assertEqual(engine.calls[2], {0: {"op": "step", "action": 1}})


if __name__ == "__main__":
    unittest.main()
