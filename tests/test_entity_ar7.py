from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical

from scripts.study_entity_ar7 import (EntityActorCritic, Sample, PPO, batch_positions,
    collect_episodes, finish_episode, micro_indices, ppo_update, verify_ar6, verify_seed_groups,
    FROZEN, AR5_SUMMARY, AR5_MANIFEST, AR6_SHA, COLLECTORS, fit_arm, seed_group, canonical, digest)
from scripts import study_entity_ar6_frozen as ar6
from scripts.study_entity_architecture import save_pt
from scripts.study_entity_followup import load_entity
from sts2_rl.entity_student import EntityStudent, PublicPosition


def example(n=2):
    header = torch.zeros(34, dtype=torch.int32)
    header[0] = 28
    ti = torch.tensor([[1, 0, 0, -1, 0], [2, 13, 1, -1, 0], [4, 25, 3, 1, 0]])
    ci = torch.tensor([[2, 2, 1, 25, 0], [1, -1, -1, 0, 0]])[:n]
    return PublicPosition(header, ti, torch.randn(3, 30), ci, torch.randn(n, 20))


def obs(n=2, done=False, won=False):
    p = example(n)
    return SimpleNamespace(**{k: v.numpy() for k, v in vars(p).items()},
                           num_actions=n, done=done, victory=won, hp=50 if won or not done else 0,
                           stuck=False, extra=None, tok_priv=np.zeros((3, 2)), act=0,
                           floor=1, in_combat=True)


class FakeEngines:
    def __init__(self):
        self.count = [0, 0, 0, 0]
        self.replaced = []

    def call(self, commands):
        replies = {}
        for i, cmd in commands.items():
            if cmd["op"] == "reset":
                self.count[i] = 0
                replies[i] = (obs(1 if i == 1 else 2), None)
            else:
                self.count[i] += 1
                if i == 3:
                    replies[i] = (None, "invalid transition")
                else:
                    done = i in (0, 1) and self.count[i] == 2
                    replies[i] = (obs(done=done, won=done and i == 0), None)
        return replies

    def replace(self, index):
        self.replaced.append(index)


class EntityAR7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_actor_logits_identical_and_detached_value(self):
        actor = EntityStudent("attention")
        model = EntityActorCritic(deepcopy(actor))
        samples = [Sample(example(2), 0, 0., 0.), Sample(example(1), 0, 0., 0.)]
        batch = batch_positions(samples, torch.device("cpu"))
        actor.eval(); model.eval()
        with torch.no_grad():
            expected = actor(*batch)
        logits, values = model(*batch)
        torch.testing.assert_close(logits.detach(), expected, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.isneginf(logits[~batch[-1]]).all())
        values.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.policy.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.value.parameters()))

    def test_unknown_runs_do_not_receive_loss_labels(self):
        samples = [Sample(example(), 0, 0., 0.) for _ in range(2)]
        self.assertEqual(finish_episode(samples, "engine_failed"), [])
        self.assertEqual(finish_episode(samples, "truncated"), [])
        self.assertEqual([s.target for s in finish_episode(samples, "won")], [1., 1.])
        self.assertEqual([s.target for s in finish_episode(samples, "lost")], [0., 0.])

    def test_collection_excludes_unknown_and_forced_actions(self):
        engine = FakeEngines()
        actor = EntityStudent("attention")
        model = EntityActorCritic(actor)
        with patch("scripts.study_teacher_guidance.check_visible"):
            rows, samples = collect_episodes(engine, ["a", "b", "c", "d"], model,
                SimpleNamespace(deadline=None), dict(PPO, max_decisions=2))
        self.assertEqual([r["outcome"] for r in rows], ["won", "lost", "truncated", "engine_failed"])
        self.assertEqual([s.target for s in samples].count(1.), 2)
        self.assertEqual([s.target for s in samples].count(0.), 1)
        self.assertEqual(engine.replaced, [3])
        # Actual backward uses tensors gathered under inference_mode.
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        result = ppo_update(model, deepcopy(actor).eval(), optimizer, samples,
                            dict(PPO, epochs=1, minibatch=3))
        self.assertTrue(all(np.isfinite(v) for v in result.values()))

    def test_critic_warmup_leaves_actor_unchanged_then_policy_updates(self):
        torch.manual_seed(7)
        actor = EntityStudent("attention")
        reference = deepcopy(actor).eval().requires_grad_(False)
        model = EntityActorCritic(deepcopy(actor)).eval()
        samples = [Sample(example(), i % 2, 0., 0., float(i % 2)) for i in range(12)]
        with torch.no_grad():
            logits, values = model(*batch_positions(samples, torch.device("cpu")))
            dist = Categorical(logits=logits / PPO["temperature"])
            actions = torch.tensor([s.action for s in samples])
            for s, lp, v in zip(samples, dist.log_prob(actions).tolist(), values.tolist()):
                s.logp, s.value = lp, v
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        cfg = dict(PPO, epochs=1, minibatch=6)
        value_before = deepcopy(model.value.state_dict())
        ppo_update(model, reference, optimizer, samples, cfg, warmup=True)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.policy.parameters(), reference.parameters())))
        self.assertTrue(any(not torch.equal(v, value_before[k]) for k, v in model.value.state_dict().items()))
        ppo_update(model, reference, optimizer, samples, cfg)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(model.policy.parameters(), reference.parameters())))

    def test_microbatch_bound_and_preserved_indices(self):
        samples = [Sample(example(), 0, 0., 0.) for _ in range(35)]
        parts = list(micro_indices(samples, list(range(35))))
        self.assertEqual([len(p) for p in parts], [16, 16, 3])
        self.assertEqual([i for part in parts for i in part], list(range(35)))

    def test_seed_collision_rejected(self):
        old = dict(train_seeds=["AR1T000000"], validation_seeds=["AR1VS000000"])
        a3 = dict(new_train_seeds=[f"AR3S{i:06X}" for i in range(128)])
        verify_seed_groups(old, a3, ar6)
        old["train_seeds"].append("AR7PE000001")
        with self.assertRaisesRegex(ValueError, "collision"):
            verify_seed_groups(old, a3, ar6)

    def test_dagger_matched_collectors_and_c1_initialization(self):
        original = dict(train_seeds=["old-t"], validation_seeds=["old-v"])
        actor = EntityStudent("attention").eval()
        calls = []
        fake = SimpleNamespace(FROZEN={"A3": "original"}, source_paths=lambda a, o, k: {"teacher": k},
                               load_policy=lambda *args: SimpleNamespace(power_ids=[]),
                               save_pt=save_pt, load_entity=load_entity)

        def collect(a, phase, prefix, n, teacher, collector):
            calls.append((a.out.name, phase, prefix, n))
            return phase

        def corpus(paths, powers):
            train = paths["teacher"] == "train"
            seeds = ({"old-t"} | seed_group("AR7S", 128)) if train else ({"old-v"} | seed_group("AR7VS", 32))
            return [], {}, {}, seeds

        def fit(a, arm, init, train, val, vocab, dataset):
            self.assertEqual(arm, "B1")
            self.assertEqual(fake.FROZEN["A3"], FROZEN["C1"])
            for p, q in zip(init.parameters(), actor.parameters()):
                self.assertTrue(torch.equal(p, q))
            path = a.out / "B1.pt"
            save_pt(path, dict(schema=ar6_schema, arm=arm, vocab_sha256=vocab, architecture="attention",
                width=64, layers=2, updates=4096, state=init.state_dict(), init_sha256=FROZEN["C1"],
                data_sha256=canonical(dataset), train_seeds=dataset["old_train_seeds"]+dataset["new_train_seeds"],
                validation_seeds=dataset["validation_seeds"]))
            return init, dict(updates=4096, parameters=387521, checkpoint_sha256=digest(path))

        from sts2_rl.entity_student import RAW_SCHEMA as ar6_schema
        fake.collect_cohort, fake.load_corpus, fake.fit_continuation = collect, corpus, fit
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            args = SimpleNamespace(out=Path(folder), student_device="cpu", init=None, deadline=None)
            for arm, collector in COLLECTORS.items():
                model, result = fit_arm(args, fake, arm, actor, deepcopy(actor), original, "v", None)
                self.assertEqual(result["collector"], collector)
                self.assertEqual(fake.FROZEN["A3"], "original")
                self.assertEqual(digest(args.out/f"{arm}.pt"), result["checkpoint_sha256"])
        self.assertEqual([c[1:] for c in calls[:2]], [c[1:] for c in calls[2:]])

    def test_report_requires_exact_ar6_counts(self):
        provenance = {"test": "hash"}
        plan = dict(schema="ar6-frozen-dagger-confirm-v1", driver_sha256=AR6_SHA, checkpoints=FROZEN.copy(),
                    engine_sha256=ar6.ENGINE, vocabulary_sha256=ar6.VOCAB,
                    ar5_summary_sha256=AR5_SUMMARY, ar5_manifest_sha256=AR5_MANIFEST,
                    evaluation="greedy", eval_prefix="AR6E", planned_seeds=2048, envs=4,
                    student_device="cuda", engine_timeout=45, primary_comparison="C1_minus_C0",
                    primary_metric="whole_run_wins", source_provenance=provenance)
        report = dict(status="complete", audit="source_qualified_not_new_mutation_test", plan=deepcopy(plan),
            evaluation={a: dict(outcomes=dict(won=w), complete=c, unknown=u) for a, w, c, u in
                        (("B1",670,2047,1),("C0",746,2048,0),("C1",813,2048,0))},
            comparisons={a: dict(wins=dict(complete_pairs=c, unknown_pairs=u, gained=g, lost=l))
                         for a,c,u,g,l in (("C1_minus_C0",2048,0,343,276),
                                           ("C1_minus_B1",2047,1,410,268),
                                           ("C0_minus_B1",2047,1,366,290))})
        verify_ar6(plan, report, provenance)
        report["evaluation"]["B1"]["unknown"] = 0
        with self.assertRaises(ValueError):
            verify_ar6(plan, report, provenance)


if __name__ == "__main__":
    unittest.main()
