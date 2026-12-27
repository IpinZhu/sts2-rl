from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import analyze_local_act3_resources as analysis
from scripts import collect_local_act3_resources as collect


def entry(hp=23):
    return dict(hp=hp, max_hp=80, gold=100, slots=3, potions=[7], relics=[[4, [0, 0, 0, 0, 1]]],
                cards=[[5, 1, 0, 0], [5, 0, 0, 0]])


class Act3ResourcesTests(TestCase):
    def test_public_inventory_excludes_offers_and_hand(self):
        protocol = SimpleNamespace(TokenKind=SimpleNamespace(GLOBAL=1, CARD=4, RELIC=5, POTION=6),
                                   Zone=SimpleNamespace(ALLY=1, DECK=7))
        obs = SimpleNamespace(hp=20, max_hp=75, gold=88, floor=33, decision=SimpleNamespace(name="MAP"),
                              tok_ints=np.array([[1, 0, 0, -1, 0], [4, 5, 7, -1, 2], [4, 6, 3, -1, 0],
                                                 [5, 4, 1, -1, 0], [5, 9, 8, -1, 0], [6, 7, 1, -1, 0],
                                                 [6, 8, 8, -1, 0]]), tok_feats=np.zeros((7, 22)))
        obs.tok_feats[0, 11:13] = 3, 1
        obs.tok_feats[1, [3, 13]] = 1, 2
        with patch.dict("sys.modules", {"sts2env.protocol": protocol}), patch.object(collect.arch, "check_visible"):
            result = collect.snapshot(obs)
            self.assertEqual(result["cards"], [[5, 1, 2, 2]])
            self.assertEqual(result["potions"], [7])
            self.assertEqual([i for i, _ in result["relics"]], [4])
            obs.tok_feats[0, 12] = 2
            with self.assertRaises(ValueError):
                collect.snapshot(obs)

    def test_entry_not_overwritten_by_first_fight(self):
        def frame(act, hp, floor, battle):
            return SimpleNamespace(act=act, hp=hp, max_hp=80, floor=floor, in_combat=battle, gold=120,
                                   done=False, stuck=False, tok_ints=np.array([[1, 0]]), tok_feats=np.zeros((1, 22)))
        replies = iter([frame(1, 20, 33, False), frame(2, 20, 33, False), frame(2, 80, 35, True),
                        frame(2, 60, 35, True)])
        obs = collect.Observer(SimpleNamespace(call=lambda _: {0: (next(replies), None)}), 1)
        with patch.object(collect, "snapshot", side_effect=lambda o: entry(o.hp)):
            for _ in range(4):
                obs.call({})
        row = obs.records[0]
        self.assertEqual(row["entry"]["hp"], 20)
        self.assertEqual([f["hp"] for f in row["fights"]], [80])

    def test_composition_and_duplicate_counts(self):
        a = entry()
        b = deepcopy(a)
        b["cards"].reverse()
        self.assertFalse(analysis.differences(a, b)["any"])
        b["cards"][0][1] = 1
        b["relics"][0][1][4] = 0
        b["potions"].append(7)
        changed = analysis.differences(a, b)
        self.assertTrue(changed["variants"] and changed["relic_states"] and changed["potions"])
        self.assertFalse(changed["cards"] or changed["relics"])
        self.assertFalse(analysis.differences(a, entry(50))["carry"])

    def test_replay_checksum_and_row_required(self):
        ref = [({"seed": "S"}, {"trajectory": "t"})]
        row = dict(run=ref[0][0], trajectory="t", entry=entry(), before=entry())
        collect.validate([row], ref)
        for bad in ([], [dict(row, trajectory="bad")], [dict(row, run={"seed": "T"})]):
            with self.assertRaises(ValueError):
                collect.validate(bad, ref)

    def test_selection_and_paired_denominators(self):
        entities = {4: dict(key="RELIC.A"), 5: dict(key="CARD.B", type="Attack", rarity="Basic"),
                    7: dict(key="POTION.C", rarity="Rare")}

        def row(hp, win, boss=True):
            fight = dict(hp=80, max_hp=80, gold=100, potions=1, room=3 if boss else 1)
            return dict(entry=entry(hp), fights=[fight], run=dict(outcome="won" if win else "lost"))

        data = {"G2": {"x": row(30, True), "y": row(50, False)}, "Combat": {
            "x": row(40, False, False), "y": row(60, True), "z": row(5, True)}}
        metrics = {a: {s: analysis.describe(r, entities) for s, r in rows.items()} for a, rows in data.items()}
        report = analysis.summarize(data, metrics, entities)
        self.assertEqual(report["unique"]["Combat"]["wins"], 1)
        self.assertEqual(report["common"]["metrics"]["hp"]["delta"], 10)
        self.assertEqual(report["common"]["metrics"]["boss_hp"]["n"], 1)
        self.assertEqual(report["common"]["right"]["pre_boss_losses"], 1)
        self.assertEqual(report["common"]["net"], 0)
        self.assertEqual(report["both_boss"]["net"], 1)
        self.assertEqual(report["loser_vs_winner"]["metrics"]["hp"]["delta"], 0)
        self.assertEqual(report["items"]["CARD.B"]["right"], 4)

    def test_boss_deficits_are_disjoint_and_directional(self):
        a = dict(boss_hp=80, boss_potions=2, won=1)
        b = dict(boss_hp=70, boss_potions=1, won=0)
        groups = analysis.deficits([(a, b), (b, a), (a, dict(b, boss_hp=80)), (a, dict(b, boss_potions=3))],
                                   "boss_hp", "boss_potions")
        self.assertEqual([g["n"] for g in groups.values()], [1, 1, 1, 1])
        self.assertEqual(groups["both"]["net"], -1)
        self.assertEqual(groups["neither"]["net"], 1)
