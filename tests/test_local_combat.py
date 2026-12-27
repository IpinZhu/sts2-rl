from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from scripts import stable_g2 as stable
from scripts import eval_local_combat as evaluation
from scripts import train_local_combat as train
from test_entity_ar7 import obs


def frame(act, combat, n=2, **kw):
    o = obs(n, **kw)
    o.act, o.in_combat = act, combat
    o.header[6], o.header[11] = act, int(combat)
    return o


class FakeEngines:
    def __init__(self):
        self.actions = []
        self.frames = iter([frame(0, True), frame(1, False), frame(1, True, n=1),
                            frame(1, True), frame(2, True), frame(2, False, done=True, won=True)])

    def call(self, commands):
        if commands[0]["op"] == "step":
            self.actions.append(commands[0]["action"])
        return {0: (next(self.frames), None)}


class CombatTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_ties_mask_and_singleton_boundary(self):
        scores = np.array([[0, .0000033, -np.inf], [-np.inf, -2., -1.], [0., .000101, -2.]])
        actions, boundary = stable.decide(scores)
        self.assertEqual(actions.tolist(), [0, 2, 1])
        self.assertEqual(boundary.tolist(), [False, False, True])
        with np.errstate(invalid="ignore"), self.assertRaises(ValueError):
            stable.decide(np.array([[-np.inf, -np.inf]]))
        g2 = stable.arch.build("A3", ()).eval()
        positions = [stable.arch.public_position(frame(0, True)) for _ in range(2)]
        counts = Counter()
        with patch.object(g2, "forward", side_effect=[torch.tensor(scores[:2, :2]),
                                                     torch.tensor([[1., 0.]])]) as run:
            stable.greedy(g2, positions, counts)
            self.assertEqual(run.call_count, 1)
        with patch.object(g2, "forward", side_effect=[torch.tensor(scores[1:, :2]),
                                                     torch.tensor([[1., 0.]])]):
            self.assertEqual(stable.greedy(g2, positions, counts), [1, 0])
        self.assertEqual(counts["rescored"], 1)

    def test_only_second_act_multi_choice_combat_collects_rewards(self):
        g2 = stable.arch.build("A3", ()).eval()
        actor = stable.ar7.EntityActorCritic(deepcopy(g2))
        with patch.object(stable.arch, "check_visible"):
            data, samples = stable.play(FakeEngines(), ["s"], g2, actor, training=True)
        self.assertEqual(data["traces"][0]["combat"], 1)
        self.assertEqual([s.target for s in samples], [1.])
        with patch.object(train, "SEEDS", ["s"]), patch.dict(train.CFG, minimum_complete_runs=1):
            self.assertTrue(train.validate_round(data, samples, 0))
            samples[0].position.header = samples[0].position.header.clone()
            samples[0].position.header[11] = 0
            with self.assertRaises(ValueError):
                train.validate_round(data, samples, 0)

    def test_stable_routing_and_prefix_audit(self):
        g2 = stable.arch.build("A3", ()).eval()
        specialist = deepcopy(g2)
        def greedy(model, positions, _):
            return [int(model is specialist)] * len(positions)
        engine = FakeEngines()
        with patch.object(stable.arch, "check_visible"), patch.object(stable, "greedy", greedy):
            original = deepcopy(engine)
            control, _ = stable.play(original, ["s"], g2, capture=True)
            variant, _ = stable.play(engine, ["s"], g2, specialist)
        self.assertEqual(engine.actions, [0, 0, 0, 1, 0])
        a, b = [(r["runs"][0], r["traces"][0]) for r in [control, variant]]
        self.assertIsNone(evaluation.audit_pair(a, b))
        b[1]["first"]["proposed"] = 1
        self.assertEqual(evaluation.audit_pair(a, b), "different_prefix")
        b[0]["outcome"] = "truncated"
        self.assertEqual(evaluation.audit_pair(a, b), "unknown")

    def test_independent_train_and_evaluation_schedules(self):
        self.assertEqual([s for n in range(train.CFG["updates"]) for s in train.seeds(n)], train.SEEDS)
        parts = [i for a, (lo, hi) in evaluation.SLICES.items() if a != "G2" for i in range(lo, hi)]
        self.assertEqual(parts, list(range(2048)))
        self.assertEqual(len(set(train.TEST + train.SEEDS)), 4096)
        self.assertFalse(set(stable.REPEAT) & set(train.TEST + train.SEEDS))
