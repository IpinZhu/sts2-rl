from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from scripts import study_entity_ar11 as ar11
from scripts import study_entity_ar19_paired as ar19
from scripts import study_entity_ar20 as ar20
from scripts import study_entity_followup as driver
from sts2_rl.entity_student import EntityStudent
from test_entity_ar7 import example


def labels(source):
    return [SimpleNamespace(source=source, act=1, combat=combat, public=example(),
                            target=torch.tensor(prob))
            for combat, prob in [(True, [.9, .1]), (False, [.1, .9])]]


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_batches_change_only_the_act2_source(self):
        old = sum((labels(source) for source in ("teacher", "student", "a3")), [])
        replay = ar11.ReplayPool(old)
        batches = [ar20.samples_for_step(23, replay, ar20.act2_pools(data))
                   for data in (old, labels("fresh"))]
        self.assertEqual([id(s) for s in batches[0][:32]], [id(s) for s in batches[1][:32]])
        for batch in batches:
            self.assertEqual(len(batch), 64)
            self.assertEqual(sum(s.combat for s in batch[32:]), 16)
        self.assertTrue(all(s.source == "fresh" for s in batches[1][32:]))

    def test_teacher_labels_leave_commands_unchanged(self):
        frames = [SimpleNamespace(act=act, in_combat=combat, num_actions=n)
                  for act, combat, n in [(0, False, 2), (1, False, 2), (1, True, 2),
                                         (1, True, 2), (1, True, 2), (1, True, 2),
                                         (1, False, 1), (2, True, 2)]]
        actions = []
        captured = []
        def call(cmds):
            if cmds[0]["op"] == "step":
                actions.append(cmds[0]["action"])
            return {0: (frames[len(actions)], None)} if len(actions) < len(frames) else {}
        def rollout(engine, seeds):
            replies = engine.call({0: {"op": "reset", "seed": seeds[0]}})
            while replies:
                replies = engine.call({0: {"op": "step", "action": 0}})
            return [], []
        engines = SimpleNamespace(call=call, describe=lambda *a: {"pr": [.1, .9]})
        teacher = SimpleNamespace(probabilities=lambda obs: [[.1, .9] for _ in obs])
        run = ar20.observe_labels(rollout, teacher, lambda obs: None, lambda obs: obs, captured)
        run(engines, ["AR20S000000"])
        self.assertEqual(actions, [0] * len(frames))
        self.assertEqual([m["step"] for m, _, _ in captured], [1, 2, 5])
        self.assertTrue(all(m["act"] == 1 and "pr" not in m for m, _, _ in captured))

    def test_fit_uses_g2_without_mutating_and_reloads_export(self):
        old = sum((labels(source) for source in ("teacher", "student", "a3")), [])
        replay = ar11.ReplayPool(old)
        pools = ar20.act2_pools(labels("fresh"))
        g2 = EntityStudent("attention")
        frozen = {k: v.clone() for k, v in g2.state_dict().items()}
        with TemporaryDirectory() as root:
            args = SimpleNamespace(out=Path(root), updates=1, student_device="cpu", deadline=None, attempt="T")
            train = (args, driver, ar11, ar19, g2, "Fresh", replay, pools, "test-vocab", "test-plan")
            model, report = ar20.fit(*train)
            loaded, repeated = ar20.fit(*train)
            self.assertEqual(report, repeated)
            self.assertEqual(report["sample_draws"], 64)
            self.assertTrue(any(not torch.equal(v, frozen[k]) for k, v in model.state_dict().items()))
            self.assertTrue(all(torch.equal(v, frozen[k]) for k, v in g2.state_dict().items()))
            self.assertTrue(all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
