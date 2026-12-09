import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sts2_rl.entity_student import EntityStudent, PublicPosition, collate_public, public_position
from scripts.study_entity_architecture import build, pack, microbatches


def example():
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    ti = torch.tensor([[1, 0, 0, -1, 0], [2, 13, 1, -1, 0], [4, 25, 3, 1, 0], [2, 32, 2, -1, 0]])
    tf = torch.randn(4, 30)
    ci = torch.tensor([[2, 2, 3, 25, 0], [1, -1, -1, 0, 0]])
    cf = torch.randn(2, 20)
    return PublicPosition(header, ti, tf, ci, cf)


class EntityStudentTests(unittest.TestCase):
    def test_parameter_matching(self):
        powers = tuple(range(2, 10))
        counts = [sum(p.numel() for p in build(arm, powers).parameters()) for arm in ("A0", "A1", "A2", "A3")]
        self.assertGreater(counts[1], 3 * counts[0])
        self.assertLess(max(counts[1:]) / min(counts[1:]), 1.02)

    def test_mask_and_gradient(self):
        p = example()
        q = PublicPosition(p.header, p.tok_ints, p.tok_feats, p.cand_ints[:1], p.cand_feats[:1])
        batch = collate_public([p, q])
        for architecture in ("pool", "attention"):
            model = EntityStudent(architecture)
            logits = model(*batch)
            self.assertTrue(torch.isfinite(logits[batch[-1]]).all())
            self.assertTrue(torch.isneginf(logits[~batch[-1]]).all())
            loss = -logits.log_softmax(-1)[:, 0].mean()
            loss.backward()
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in model.parameters() if w.grad is not None))

    def test_entity_permutation_with_references_remapped(self):
        p = example()
        order = torch.tensor([2, 0, 3, 1])
        inverse = order.argsort()
        ti = p.tok_ints[order].clone()
        ci = p.cand_ints.clone()
        mask = ti[:, 3] >= 0
        ti[mask, 3] = inverse[ti[mask, 3]]
        for col in (1, 2):
            mask = ci[:, col] >= 0
            ci[mask, col] = inverse[ci[mask, col]]
        q = PublicPosition(p.header, ti, p.tok_feats[order], ci, p.cand_feats)
        for architecture in ("pool", "attention"):
            model = EntityStudent(architecture).eval()
            with torch.inference_mode():
                a, b = model(*collate_public([p, q]))
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_private_frame_refused(self):
        p = example()
        obs = SimpleNamespace(**{k: v.numpy() for k, v in vars(p).items()}, num_actions=2, done=False,
                              stuck=False, extra=None, tok_priv=np.ones((4, 2)))
        with self.assertRaises(ValueError):
            public_position(obs)
        obs.tok_priv.fill(0)
        public_position(obs)
        obs.tok_ints = obs.tok_ints.copy()
        obs.tok_ints[0, 0] = 17
        with self.assertRaises(ValueError):
            public_position(obs)

    def test_pack_keeps_only_public_tensors(self):
        p = example()
        blob = pack([], [(dict(seed="AR0T", step=0), p, torch.tensor([0.3, 0.7]))])
        self.assertNotIn("tok_priv", blob)
        self.assertEqual(blob["tok_offsets"].tolist(), [0, 4])
        self.assertEqual(blob["cand_offsets"].tolist(), [0, 2])

    def test_microbatch_preserves_all_examples_and_budget(self):
        samples = [SimpleNamespace(public=example()) for _ in range(35)]
        chunks = list(microbatches(samples, EntityStudent("attention")))
        self.assertEqual([len(p) for p in chunks], [16, 16, 3])
        self.assertEqual([id(s) for chunk in chunks for s in chunk], [id(s) for s in samples])


if __name__ == "__main__":
    unittest.main()
