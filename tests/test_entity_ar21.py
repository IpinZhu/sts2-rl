from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from scripts import study_entity_ar19_paired as ar19
from scripts import study_entity_ar20 as ar20
from scripts import study_entity_ar21 as ar21
from scripts.study_entity_ar16 import public_digest
from scripts.study_entity_followup import summarize
from sts2_rl.entity_student import EntityStudent, collate_public, public_position
from test_entity_ar19_paired import Engine
from test_entity_ar7 import obs


class FrozenAlternate(torch.nn.Module):
    def __init__(self, choice):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
        self.scores[choice] = 1
        self.scores[2] = 100  # Padded third score must never be an action.

    def forward(self, header, *unused):
        return self.scores.repeat(header.shape[0], 1)


class PublicEngine(Engine):
    def __init__(self, n):
        super().__init__(n)
        self.frames = {count: obs(count) for count in (1, 2)}
        for frame in self.frames.values():
            frame.tok_feats.fill(0)
            frame.cand_feats.fill(0)

    def call(self, batch):
        replies = {}
        for lane, (frame, error) in super().call(batch).items():
            public = dict(vars(self.frames[frame.num_actions]), act=frame.act, floor=frame.floor,
                          in_combat=frame.in_combat)
            replies[lane] = SimpleNamespace(**public), error
        return replies


def capture(arm, seeds, wrong_prefix=False):
    engine = PublicEngine(len(seeds))
    captured = {}
    alternate = ar21.Act2Policy(FrozenAlternate(int(arm == "Fresh_act2")))

    def rollout(engine, seeds):
        replies = engine.call({i: dict(op="reset", seed=s) for i, s in enumerate(seeds)})
        while replies:
            replies = engine.call({i: dict(op="step", action=0) for i in replies})

    trace_arm = ar19.G if arm == "G2" else ar19.J
    ar19.instrument_rollout(rollout, trace_arm, alternate, lambda obs: None,
                             public_digest, captured)(engine, seeds)
    if wrong_prefix:
        captured[seeds[0]]["prefix_hash"] = "mismatched"
    changed = int(arm == "Fresh_act2")
    assert engine.actions == [[0, changed, 0, changed, 0] for _ in seeds]
    return [dict(row=dict(seed=s, outcome="won" if changed else "lost", act=2, floor=48, decisions=5),
                 trace=captured[s]) for s in seeds]


class Act2ReplayTests(unittest.TestCase):
    def test_real_public_codec_batches_frozen_student(self):
        model = EntityStudent("attention").eval().requires_grad_(False)
        frames = [obs(2), obs(1)]
        for frame in frames:
            frame.act = 1
        with torch.inference_mode():
            expected = model(*collate_public([public_position(frame) for frame in frames]))
        values = ar21.Act2Policy(model).probabilities(frames)
        self.assertEqual(values, [expected[0, :2].tolist(), expected[1, :1].tolist()])

    def test_gated_forward_keeps_g2_outside_act2_and_excludes_padding(self):
        for arm in ar21.ARMS:
            rows = capture(arm, ["A", "B"])
            for result in rows:
                override = result["trace"]["first_override"]
                if arm == "Fresh_act2":
                    self.assertEqual(override["step"], 1)
                    self.assertEqual(override["teacher"], 1)
                else:
                    self.assertIsNone(override)

    def test_mismatch_excluded_from_only_affected_pairs(self):
        seeds = ["A", "B"]
        arms = {arm: dict(zip(seeds, capture(arm, seeds, wrong_prefix=(arm == "Fresh_act2"))))
                for arm in ar21.ARMS}
        ref = {seed: arms["G2"][seed]["row"] for seed in seeds}
        report = ar21.compare(ar19, arms, dict(G2=ref, Old=ref, Fresh=ref))
        self.assertEqual(report["control_archive_exact"], 2)
        comparisons = report["comparisons"]
        wins = comparisons[ar21.PRIMARY]["wins"]
        self.assertEqual((wins["gained"], wins["unknown_pairs"]), (1, 1))
        self.assertEqual(wins["planned_delta_bounds_pp"], [0., 100.])
        self.assertEqual(comparisons["Old_act2_minus_G2"]["wins"]["unknown_pairs"], 0)

    def test_end_to_end_pilot_resume_and_summary(self):
        seeds = ar21.SEEDS[:8]
        ref = {r["row"]["seed"]: r["row"] for r in capture("G2", seeds)}
        archive = dict(G2=ref, Old=ref, Fresh=ref)
        with TemporaryDirectory() as d, patch.object(ar21, "SEEDS", seeds):
            args = SimpleNamespace(out=Path(d), deadline=None, attempt="T")
            driver = SimpleNamespace(summarize=summarize)
            def batch(arm, offset, subset):
                return capture(arm, subset)
            first = ar21.run_batches(args, ar19, ar20, driver, archive, batch, {"test": 1})
            self.assertTrue((args.out / "ready-T.json").is_file())
            self.assertEqual(first["comparisons"][ar21.PRIMARY]["wins"]["gained"], len(seeds))
            with patch("builtins.print"):
                second = ar21.run_batches(args, ar19, ar20, driver, archive,
                                          lambda *unused: self.fail("Expected cached runs"), {"test": 1})
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
