from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from scripts import audit_local_boss_losses as audit
from scripts import eval_local_boss_ppo as evaluation
from scripts import local_boss_ppo_data as study
from scripts import train_local_boss_ppo as trainer


class BossTrainingTests(TestCase):
    def test_unseen_seeds(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        study.check_split(ck, ck)
        self.assertEqual(len(set(study.TEST)), 4096)
        self.assertEqual([study.TEST[0], study.TEST[-1]], ["LZPE000000", "LZPE000FFF"])
        with self.assertRaises(ValueError):
            study.check_split(dict(ck, train_seeds=study.TEST[-1:]), ck)
        with self.assertRaises(ValueError):
            study.check_split(ck, dict(ck, validation_seeds=study.TEST[:1]))

    def test_schedule(self):
        rows = [dict(seed=i) for i in range(1356)]
        batches = trainer.schedule(rows)
        self.assertEqual(batches, trainer.schedule(rows))
        self.assertEqual(len(batches), 64)
        for batch in batches:
            self.assertEqual(len({r["seed"] for r in batch}), 64)
        counts = Counter(r["seed"] for batch in batches for r in batch)
        self.assertEqual(Counter(counts.values()), {3: 1328, 4: 28})

    def test_entry_check_before_sampling(self):
        engines = Mock()
        engines.call.return_value = {0: (Mock(), None)}
        entries = [dict(seed="train", tape=[0], anchor="expected")]
        with (patch.object(study.arch, "outcome", return_value=(None, None)),
              patch.object(study.arch, "set_frame"), patch.object(study.arch, "check_visible"),
              patch.object(study.data, "boss", return_value=True),
              patch.object(study.data.handoff, "digest_frame", return_value="different"),
              self.assertRaisesRegex(ValueError, "Boss entry changed")):
            trainer.rollout(engines, entries, None, torch.nn.Linear(1, 1))
        engines.call.assert_called_once()

    def test_training_scope_and_unknowns(self):
        runs = [dict(seed=i, outcome="lost", sampled=1) for i in range(64)]
        runs[-1]["outcome"] = "engine_failed"
        pos = SimpleNamespace(header={6: 2, 11: 1}, tok_feats={(0, 14): 3}, cand_ints=[0, 1])
        sample = SimpleNamespace(position=pos, target=0)
        trainer.validate(runs, [sample]*63, runs)
        with self.assertRaises(ValueError):
            trainer.validate(runs, [sample]*64, runs)
        pos.header[11] = 0
        with self.assertRaises(ValueError):
            trainer.validate(runs, [sample]*63, runs)


def fight(seed, before="lost", after="won"):
    def result(outcome, choice):
        return dict(run=dict(seed=seed, outcome=outcome), choices=[choice], matched=True, suffix=str(choice))
    ref = dict(result("lost", 0), anchor="frame", boss=1)
    return ref, dict(anchor="frame", control=result("lost", 0), Distilled=result(before, 0), PPO=result(after, 1))


@patch.object(study.data.handoff, "vocab", return_value=["", "boss"])
class BossEvaluationTests(TestCase):
    def test_death_classification_uses_last_public_room(self, _):
        group = [dict(run=dict(seed=str(i), outcome="lost"), trajectory="same") for i in range(2)]
        engines = Mock()
        engines.call.side_effect = [
            {0: (SimpleNamespace(act=1, floor=35, in_combat=True, tok_feats={(0, 14): 3}, header={16: 1}), None),
             1: (SimpleNamespace(act=1, floor=33, in_combat=True, tok_feats={(0, 14): 2}, header={16: 1}), None)},
            {}]

        def play(observer, seeds, g2):
            observer.call({0: {}, 1: {}})
            observer.call({0: {}, 1: {}})
            return dict(runs=[r["run"] for r in group], traces=[dict(trajectory="same")]*2), []

        with patch.object(study.data.stable, "play", side_effect=play):
            result = audit.replay(engines, group, None)
        self.assertEqual([r["boss"] for r in result], ["boss", ""])

    def test_death_rerun_rejects_changed_trajectory(self, _):
        run = dict(seed="a", outcome="lost")
        batch = dict(runs=[run], traces=[dict(trajectory="changed")])
        with (patch.object(study.data.stable, "play", return_value=(batch, [])),
              self.assertRaisesRegex(ValueError, "rerun mismatch")):
            audit.replay(Mock(), [dict(run=run, trajectory="same")], None)

    def test_paired_denominators(self, _):
        refs, pairs = zip(fight("a"), fight("b", "won", "lost"), fight("c"), fight("d", after="engine_failed"))
        early = [dict(run=dict(seed=s, outcome=status), anchor=None)
                 for s, status in [("e", "lost"), ("f", "truncated")]]
        report = evaluation.summarize(evaluation.merge([*refs, *early], pairs))
        full = report["full"]
        self.assertEqual((full["Distilled"], full["PPO"], full["delta_pp"]), (1, 2, 25))
        self.assertEqual((full["gained"], full["lost"], full["unknown_pairs"]), (2, 1, 2))
        self.assertEqual(report["final_fights"]["complete_pairs"], 3)
        self.assertEqual([r["seed"] for r in report["excluded"]], ["d", "f"])

    def test_reject_invalid_replays(self, _):
        for field in ("anchor", "control", "matched", "unchanged"):
            ref, pair = fight("a")
            if field == "anchor":
                pair["anchor"] = "changed"
            elif field == "control":
                pair["control"]["choices"] = [2]
            elif field == "matched":
                pair["PPO"]["matched"] = False
            else:
                pair["PPO"]["choices"] = [0]
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluation.merge([ref], [pair])

    def test_direct_control(self, _):
        ref, pair = fight("a")
        row = dict(pair["PPO"], anchor=ref["anchor"])
        evaluation.check_direct([ref], [pair], [row])
        with self.assertRaises(ValueError):
            evaluation.check_direct([ref], [pair], [dict(row, choices=[3])])
