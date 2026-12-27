from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import collect_local_boss_distill as data
from scripts import eval_local_boss_distill as evaluation
from scripts import train_local_boss_distill as train
from scripts import run_local_boss_student as direct


def frame():
    header = np.zeros(34, dtype=np.int32)
    header[[0, 2, 3, 6, 11, 16]] = [28, 1, 2, 2, 1, 123]
    features = np.zeros((1, 30), dtype=np.float32)
    features[0, 14] = 3
    return SimpleNamespace(header=header, tok_ints=np.zeros((1, 5), dtype=np.int32),
                           tok_feats=features, tok_priv=np.zeros((1, 2)),
                           cand_ints=np.zeros((2, 5), dtype=np.int32), cand_feats=np.zeros((2, 20)),
                           num_actions=2, act=2, in_combat=True, done=False, stuck=False, extra=None)


def reference(seed, outcome="won", reached=True):
    return dict(run=dict(seed=seed, outcome=outcome), anchor="entrance" if reached else None,
                boss=1 if reached else None, choices=[0] if reached else [])


def intervention(ref, outcome):
    return dict(seed=ref["run"]["seed"], anchor=ref["anchor"], control=dict(run=ref["run"], matched=True),
                candidate=dict(run=dict(seed=ref["run"]["seed"], outcome=outcome), matched=True),
                changed=True)


class BossDistillTests(TestCase):
    def test_no_split_overlap_or_legacy_seeds(self):
        all_seeds = data.TRAIN + data.VALID + data.TEST
        self.assertEqual(len(set(all_seeds)), len(all_seeds))
        self.assertCountEqual(all_seeds, sum(data.PARTS.values(), []))
        self.assertFalse(set(all_seeds).intersection(data.prior.SEEDS))

    def test_public_labels_and_failed_trajectory_rejection(self):
        samples = []
        data.add_sample(samples, "teacher", "s", frame(), [0.75, 0.25])
        blob = dict(corpus=data.arch.pack([], samples), rows=[dict(reference("s"), boss=123)],
                    teacher=[dict(run=dict(seed="s", outcome="lost"), matched=True)])
        examples = list(train.unpack(blob))
        self.assertEqual(examples[0][1].target.tolist(), [0.75, 0.25])
        blob["teacher"][0]["run"]["outcome"] = "truncated"
        with self.assertRaises(ValueError):
            list(train.unpack(blob))
        blob["teacher"][0]["run"]["outcome"] = "won"
        blob["corpus"]["tok_ints"][0, 0] = 17
        with self.assertRaises(ValueError):
            list(train.unpack(blob))

    def test_earlier_combat_and_forced_decisions_are_not_labels(self):
        for change in ("act", "room", "forced"):
            o = frame()
            if change == "act":
                o.act = 1
            elif change == "room":
                o.tok_feats[0, 14] = 2
            else:
                o.num_actions = 1
            with self.assertRaises(ValueError):
                data.add_sample([], "G2", "s", o, [0.5, 0.5])

    def test_branch_rejects_changed_public_prefix(self):
        o = frame()
        fake = SimpleNamespace(call=lambda _: {0: (o, None)})
        ref = dict(reference("s"), tape=[1])
        o.floor = 48
        with patch.object(data.arch, "check_visible"), self.assertRaisesRegex(ValueError, "handoff mismatch"):
            data.branch(fake, [ref], None, specialist=object())

    @patch.object(evaluation.handoff, "vocab", return_value=["", "boss"])
    def test_full_run_denominator_and_replay_checks(self, _):
        refs = [reference("a", "lost", False), reference("b", "truncated", False),
                reference("c", "lost"), reference("d"), reference("e")]
        cases = [intervention(r, b) for r, b in zip(refs[2:], ["won", "won", "engine_failed"])]
        summary = evaluation.summarize(evaluation.merge(refs, cases))
        self.assertEqual(summary["full"]["complete_pairs"], 3)
        self.assertEqual(summary["full"]["gained"], 1)
        self.assertEqual(summary["full"]["lost"], 0)
        self.assertEqual(summary["final_fights"]["complete_pairs"], 2)
        self.assertEqual(set(summary["excluded"]), {"b", "e"})
        with self.assertRaises(ValueError):
            evaluation.merge(refs, cases[:-1])
        with self.assertRaises(ValueError):
            evaluation.merge(refs, cases + cases[:1])
        cases[0]["anchor"] = "different"
        with self.assertRaises(ValueError):
            evaluation.merge(refs, cases)

    def test_control_actions_must_repeat(self):
        ref = reference("s")
        result = dict(run=ref["run"], matched=True, suffix="abc", choices=[1])
        with patch.object(train.data, "branch", return_value=([result], [])):
            with self.assertRaisesRegex(ValueError, "Unstable G2 replay"):
                evaluation.compare_batch(None, [ref], None, None)

    def test_direct_execution_hands_back_after_boss(self):
        normal, final, after, terminal = [frame() for _ in range(4)]
        normal.tok_feats[0, 14] = 2
        after.in_combat = False
        terminal.done = terminal.victory = True
        for o in (normal, final, after, terminal):
            o.floor = 48
        sequence = iter([normal, final, after, terminal])
        models = []
        engine = SimpleNamespace(call=lambda commands: {0: (next(sequence), None)})

        def greedy(model, positions, counters):
            models.append(model)
            return [int(model == "Boss")]

        with (patch.object(direct.arch, "check_visible"), patch.object(direct.stable, "greedy", greedy)):
            rows = direct.play(engine, ["s"], "G2", "Boss")
        self.assertEqual(models, ["G2", "Boss", "G2"])
        self.assertEqual(rows[0]["choices"], [1])
        self.assertEqual(rows[0]["run"]["outcome"], "won")
