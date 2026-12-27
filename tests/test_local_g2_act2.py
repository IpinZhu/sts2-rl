from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts import eval_local_g2_act3
from scripts import train_local_g2_act2 as study
from sts2_rl.entity_student import EntityStudent, collate_public
from test_entity_ar7 import example


def position(act):
    item = example()
    item.header[6] = act
    return item


class ActTwoTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @torch.inference_mode()
    def test_only_second_act_routes_to_specialist(self):
        g2 = EntityStudent("attention").eval()
        other = EntityStudent("attention").eval()
        batch = collate_public([position(i) for i in range(3)])
        greedy = study.SecondActPolicy(g2, other).eval()(*batch)
        baseline = g2(*batch)
        torch.testing.assert_close(greedy[[0, 2]], baseline[[0, 2]])
        torch.testing.assert_close(greedy[1], other(*batch)[1])
        sampler = study.SecondActPolicy(g2, study.ar7.EntityActorCritic(other), sampling=True).eval()
        scores, _ = sampler(*batch)
        torch.testing.assert_close(scores[1], greedy[1])
        for i in (0, 2):
            self.assertEqual(int(torch.isfinite(scores[i]).sum()), 1)
            self.assertEqual(int(scores[i].argmax()), int(baseline[i].argmax()))

    def test_only_complete_act_two_samples(self):
        def episode(status):
            return study.ar7.finish_episode([study.ar7.Sample(position(i), 0, 0., 0.) for i in range(3)], status)

        complete = episode("won") + episode("lost")
        rows = complete + episode("engine_failed") + episode("truncated")
        self.assertEqual([s.target for s in study.eligible(rows, False)], [1., 0.])
        with self.assertRaises(ValueError):
            study.eligible(episode("won"), False)
        self.assertEqual(len(study.eligible(episode("won"), True)), 1)
        self.assertFalse(set(study.TRAIN + study.HOLDOUT) & set(study.confirm.SEEDS))

    @torch.inference_mode()
    def test_exploratory_switch_preserves_first_two_acts(self):
        g2 = EntityStudent("attention").eval()
        mixed = EntityStudent("attention").eval()
        model = eval_local_g2_act3.ThirdActPolicy(g2, mixed).eval()
        for acts in ((0, 1), (0, 1, 2)):
            batch = collate_public([position(i) for i in acts])
            actual = model(*batch)
            torch.testing.assert_close(actual[:2], g2(*batch)[:2])
            if 2 in acts:
                torch.testing.assert_close(actual[2], mixed(*batch)[2])

    def test_ppo_export_reloads_without_mutating_g2(self):
        def collect(engines, seeds, sampler, args, cfg):
            outcomes = ["won", "lost"]
            rows = [dict(seed=s, outcome=outcome) for s, outcome in zip(seeds, outcomes, strict=True)]
            positions = [position(1), position(1)]
            with torch.inference_mode():
                logits, values = sampler.eval()(*collate_public(positions))
                lp = (logits / cfg["temperature"]).log_softmax(-1)
            return rows, [study.ar7.Sample(p, i, float(lp[i, i]), float(values[i]), float(1-i))
                          for i, p in enumerate(positions)]

        cfg = dict(study.CFG, updates=2, runs_per_update=4, minimum_complete_runs=4, critic_warmup_updates=1)
        with TemporaryDirectory() as tmp, patch.multiple(study, ENVS=4, TRAIN_ENVS=2, CFG=cfg, TRAIN=study.TRAIN[:8]), \
                patch.object(study.arch, "Engines", return_value=nullcontext()), \
                patch.object(study.ar7, "collect_episodes", side_effect=collect) as calls:
            args = SimpleNamespace(out=Path(tmp), student_device="cpu")
            g2 = EntityStudent("attention").eval().requires_grad_(False)
            before = deepcopy(g2.state_dict())
            ck = dict(train_seeds=["old"], validation_seeds=["val"])
            plan = dict(arm="Act2", vocab_sha256="dummy")
            policy, receipt = study.fit(args, g2, ck, plan)
            self.assertEqual(receipt["actor_steps"], 1)
            self.assertEqual(receipt["eligible"], 8)
            self.assertEqual(receipt, study.fit(args, g2, ck, plan)[1])
            self.assertEqual(calls.call_count, 4)
            self.assertTrue(all(torch.equal(p, before[k]) for k, p in g2.state_dict().items()))
            self.assertTrue(any(not torch.equal(p, before[k]) for k, p in policy.specialist.state_dict().items()))
            with self.assertRaisesRegex(ValueError, "plan changed"):
                study.fit(args, g2, ck, dict(plan, rng=1))
