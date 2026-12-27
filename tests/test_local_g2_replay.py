from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts import study_local_g2_replay as study
from scripts import local_g2_replay_data as source
from test_entity_ar7 import example
from test_entity_ar11 import samples_for


class MatchedReplayTests(TestCase):
    def test_only_last_quarter_changes(self):
        groups = [[(name, i) for i in range(83)] for name in ("teacher", "student", "g2")]
        control = study.Replay(*groups[:2], [], "Control")
        mixed = study.Replay(*groups, "Mixed")
        for step in (0, 1280, 2559):
            a, b = control.batch(step), mixed.batch(step)
            self.assertEqual(a[:48], b[:48])
            self.assertEqual(Counter(k for k, i in a), dict(teacher=32, student=32))
            self.assertEqual(Counter(k for k, i in b), dict(teacher=32, student=16, g2=16))
            self.assertEqual(b, mixed.batch(step))
        with self.assertRaises(ValueError):
            study.Replay(*groups[:2], [], "Mixed")

    def test_seeds_are_disjoint_and_match_full_budget(self):
        old = dict(train_seeds=["old"], validation_seeds=["oldVal"])
        source.check_splits(old, old)
        online = [s for n in range(12) for s in study.round_seeds(n)]
        self.assertEqual(len(set(online)), 384)
        self.assertEqual(len(set(study.HOLDOUT)), 512)
        for overlap in (online[-1], study.HOLDOUT[-1], "LGRC000000", "LGRA000003"):
            with self.assertRaises(ValueError):
                source.check_splits(old, dict(old, validation_seeds=[overlap]))

    def test_interrupt_resume_and_reject_cross_arm_checkpoint(self):
        def collect(engines, seeds, model, args, cfg):
            outcomes = ["won", "lost"]
            rows = [dict(seed=s, outcome=o, decisions=8) for s, o in zip(seeds, outcomes, strict=True)]
            return rows, samples_for(model, cfg, outcomes)

        cfg = dict(study.CFG, updates=2, critic_warmup_updates=1, minimum_complete_runs=2,
                   runs_per_update=2, samples_per_update=2, minibatch=2)
        label = SimpleNamespace(public=example(), target=torch.tensor([0.25, 0.75]))
        replay = study.Replay([label], [label], [label], "Mixed")
        model = study.arch.build("A3", ()).eval()
        plan = dict(arm="Mixed", source={"vocab_sha256": "v"})
        with TemporaryDirectory() as temp, patch.object(study, "CFG", cfg), \
                patch.object(study.arch, "Engines", return_value=nullcontext()), \
                patch.object(study.ar7, "collect_episodes", side_effect=collect) as play:
            args = SimpleNamespace(out=Path(temp), student_device="cpu", envs=2, deadline=None)

            def fit(arm="Mixed"):
                return study.fit(args, arm, model, dict(plan, arm=arm), lambda _: replay, ["train"], ["val"])

            with patch.object(study, "check_budget",
                              side_effect=[None, None, study.arch.BudgetElapsed]):
                with self.assertRaises(study.arch.BudgetElapsed):
                    fit()
            self.assertEqual(play.call_count, 1)
            with self.assertRaisesRegex(ValueError, "different arm"):
                fit("Control")
            _, report = fit()
            self.assertEqual(report["actor_steps"], 1)
            self.assertEqual(report["teacher_samples"], 64)
            self.assertEqual(fit()[1], report)
            self.assertEqual(play.call_count, 2)
            self.assertEqual(study.arch.digest(args.out / "Mixed.pt"), report["checkpoint_sha256"])
