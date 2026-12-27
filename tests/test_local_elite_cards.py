from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from scripts import analyze_local_elite_cards as stats
from scripts import local_elite_cards as study


def frame(room=2, act=0, combat=True, decision="COMBAT", floor=6):
    o = SimpleNamespace(act=act, floor=floor, hp=40, max_hp=80, num_actions=2,
                        decision=SimpleNamespace(name=decision), in_combat=combat, stuck=False, done=False,
                        header=np.zeros(34), tok_feats=np.zeros((1, 30)), tok_ints=np.zeros((1, 5)),
                        extra=None, tok_priv=np.zeros((1, 2)), cand_ints=np.zeros((2, 5)), cand_feats=np.zeros((2, 20)))
    o.header[[0, 2, 3, 6]] = [28, 1, 2, act]
    o.tok_feats[0, 14] = room
    o.cand_ints[:, 0] = [7, 8] if decision == "CARD_REWARD" else [1, 2]
    return o


def triple():
    game = dict(run=dict(seed="s", outcome="lost", reason=None, decisions=2, act=0, floor=6),
                tape=[0, 0], fights=[dict(room=2, act=1, hp=40, exit_hp=0)], last_room=2,
                teacher_steps=[], entries=[None]*3,
                targets=[dict(step=1, arm="Elite", digest="same", floor=6, act=1, action_kind=1)])
    result = {k: [deepcopy(game)] for k in study.ARMS}
    result["Elite"][0].update(teacher_steps=[1], tape=[0, 1])
    return result


class EliteCardsTests(TestCase):
    def test_new_openings(self):
        ck = dict(train_seeds=[], validation_seeds=[])
        study.check_split({"first": ck}, ck)
        self.assertEqual(len(set(study.SEEDS)), 2048)
        self.assertFalse(set(study.SEEDS).intersection(study.prior.SEEDS))
        with self.assertRaises(ValueError):
            study.check_split({}, dict(ck, train_seeds=study.SEEDS[:1]))

    def test_reward_boundary(self):
        history = [dict(act=1, floor=6, exit_hp=27)]
        o = frame(combat=False, decision="CARD_REWARD")
        self.assertEqual(study.target(o, history), "Cards")
        self.assertIsNone(study.target(o, []))
        self.assertIsNone(study.target(o, [dict(act=1, floor=6)]))
        for key, value in [("act", 1), ("floor", 7), ("num_actions", 1), ("in_combat", True),
                           ("decision", SimpleNamespace(name="REWARDS"))]:
            altered = deepcopy(o)
            setattr(altered, key, value)
            if key == "in_combat":
                altered.tok_feats[0, 14] = 1
            self.assertIsNone(study.target(altered, history))
        o.cand_ints[0, 0] = 4
        with self.assertRaisesRegex(ValueError, "card reward"):
            study.target(o, history)

    def test_only_elite_first_two_acts(self):
        for act in range(3):
            for room in (1, 2, 3):
                expected = "Elite" if room == 2 and act < 2 else None
                self.assertEqual(study.target(frame(room, act), []), expected)

    def test_boss_controllers_preserved(self):
        for arm in study.ARMS:
            end = frame(act=2)
            end.done = end.victory = True
            seq = iter([frame(), frame(3), frame(2, 1), frame(3, 1), frame(2, 2), frame(3, 2), end])
            engines = SimpleNamespace(call=lambda _: {0: (next(seq), None)})
            teacher = Mock()
            teacher.probabilities.return_value = [np.array([0.1, 0.9])]
            with patch.object(study.arch, "check_visible"), patch.object(study.early, "entry", return_value={"index": 1}), \
                    patch.object(study, "greedy", return_value=[0]) as choose:
                game, = study.play(engines, ["s"], ["G2", "A", "B", "C"], arm, None if arm == "Base" else teacher)
            expected = ["A", "B", "G2", "C"] if arm == "Elite" else ["G2", "A", "G2", "B", "G2", "C"]
            self.assertEqual([x.args[0] for x in choose.call_args_list], expected)
            self.assertEqual(game["teacher_steps"], [0, 2] if arm == "Elite" else [])

    def test_first_change_matches_public_state_and_scope(self):
        study.validate(triple(), ["s"])
        for key, value in [("digest", "changed"), ("floor", 8), ("act", 2)]:
            data = triple()
            data["Elite"][0]["targets"][0][key] = value
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                study.validate(data, ["s"])
        data = triple()
        data["Cards"][0]["tape"][0] = 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.validate(data, ["s"])

    def test_incomplete_triples_and_denominators(self):
        rows = stats.flatten(triple(), [])
        for unknown in ("engine_failed", "truncated"):
            data = triple()
            data["Cards"][0]["run"]["outcome"] = unknown
            result = stats.summarize(rows+stats.flatten(data, []))
            self.assertEqual(result["full"]["Elite"]["unknown_pairs"], 1)
            self.assertEqual(result["metrics"]["Base"]["elite1"]["per_fight"], 40)
            self.assertEqual(result["metrics"]["Cards"]["elite1"]["deaths"], 1)
            self.assertEqual(result["outcomes"]["Cards"][unknown], 1)

    def test_multiple_comparisons(self):
        rows = [dict(Base="lost", Elite="won", Cards="won", valid=True)]*8
        full = {k: stats.compare(rows, "Base", k) for k in ("Elite", "Cards")}
        stats.holm(full)
        self.assertEqual(full["Cards"]["holm_p"], 4/256)
        self.assertEqual(full["Elite"]["gained"], 8)

    def test_compare_only_identical_first_elite_entries(self):
        data = triple()
        f = data["Elite"][0]["fights"][0]
        f["exit_hp"] = 12
        rows = stats.flatten(data, [])
        self.assertEqual(stats.summarize(rows)["first_elite"]["saved"], 12)
        f["hp"] = 41
        with self.assertRaisesRegex(ValueError, "entry mismatch"):
            stats.flatten(data, [])

    def test_card_switch_on_identical_options(self):
        data = triple()
        for k in study.ARMS:
            g = data[k][0]
            g["targets"][0].update(arm="Cards", action_kind=8 if k == "Cards" else 7)
            g["tape"][1] = int(k == "Cards")
            g["teacher_steps"] = [1] if k == "Cards" else []
        study.validate(data, ["s"])
        self.assertEqual(stats.flatten(data, [])[0]["card_change"], "pick_to_alternative")
