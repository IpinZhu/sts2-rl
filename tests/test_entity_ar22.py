from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import study_entity_ar19_paired as ar19
from scripts import study_entity_ar20 as ar20
from scripts import study_entity_ar22 as ar22


class Engine:
    frames = [(0, 1, False), (1, 18, False), (1, 19, True), (1, 19, True),
              (1, 19, False), (2, 35, False)]

    def __init__(self, size, divergent=False):
        self.tapes = [[] for _ in range(size)]
        self.divergent = divergent

    def call(self, requests):
        replies = {}
        for i, req in requests.items():
            tape = self.tapes[i]
            if req["op"] == "step":
                tape.append(req["action"])
            if len(tape) == len(self.frames):
                replies[i] = None, None
                continue
            act, floor, combat = self.frames[len(tape)]
            frame = SimpleNamespace(act=act, floor=floor, in_combat=combat, num_actions=2,
                                    hp=20 + 3*sum(tape), max_hp=80, gold=100,
                                    cand_ints=[[1, 0], [2, 1]], stuck=False, done=False,
                                    marker=(self.divergent and not tape))
            replies[i] = frame, None
        return replies

    def describe(self, obs, action, probabilities):
        return dict(pot=[["Potion"]])


def rollout(engine, seeds):
    observed = engine.call({i: dict(op="reset", seed=s) for i,s in enumerate(seeds)})
    while any(obs is not None for obs, _ in observed.values()):
        proposed = {i: dict(op="step", action=0) for i,(obs,_) in observed.items() if obs is not None}
        observed = engine.call(proposed)
        assert all(d["action"] == 0 for d in proposed.values())
    return [dict(seed=seed, outcome="won" if any(tape) else "lost", act=2, floor=48, decisions=len(tape))
            for seed, tape in zip(seeds, engine.tapes, strict=True)], []


def run(seeds, targets=None, divergent=False):
    engine = Engine(len(seeds), divergent)
    captured = {}
    teacher = SimpleNamespace(probabilities=lambda obs: [[.1, .9] for _ in obs]) if targets is None else None
    wrapped = ar22.instrument(rollout, teacher, lambda obs: None,
                               lambda obs: sha256(repr(vars(obs)).encode()).hexdigest(),
                               captured, targets)
    rows, _ = wrapped(engine, seeds)
    return [dict(row=row, trace=captured[row["seed"]]) for row in rows], engine.tapes


class SingleActionTests(TestCase):
    def test_samples_one_per_category_and_branch_changes_one_action(self):
        seeds = ["X", "Y"]
        controls, tapes = run(seeds)
        self.assertEqual(tapes, [[0]*6]*2)
        for c, possible in (("combat", (2,3)), ("strategy", (1,4))):
            targets = {s: r["trace"]["sites"][c] for s,r in zip(seeds,controls,strict=True)}
            for seed in seeds:
                self.assertEqual(targets[seed]["step"], min(possible, key=lambda i: ar22.sampling_key(seed,c,i)))
            branches, tapes = run(seeds, targets)
            for seed, tape in zip(seeds, tapes, strict=True):
                self.assertEqual([i for i, action in enumerate(tape) if action == 1], [targets[seed]["step"]])
            archive = {r["row"]["seed"]:r["row"] for r in controls}
            summary, cases = ar22.result_pairs(ar19,c,controls,branches,archive)
            self.assertEqual(summary["wins"]["gained"],2)
            self.assertEqual(summary["resources_when_both_enter_act3"]["hp_delta_median"],3)
            if c == "combat":
                self.assertEqual(summary["fight_wins"]["complete_pairs"],2)
                self.assertEqual(summary["resources_when_both_win_fight"]["hp_delta_median"],3)
            self.assertEqual(len(cases),2)

    def test_prefix_mismatch_is_unapplied_and_unknown(self):
        base, _ = run(["X"])
        changed, tapes = run(["X"], {"X":base[0]["trace"]["sites"]["combat"]}, divergent=True)
        self.assertFalse(changed[0]["trace"]["applied"])
        self.assertEqual(tapes, [[0]*6])
        report, _ = ar22.result_pairs(ar19,"combat",base,changed,{"X":base[0]["row"]})
        self.assertEqual(report["excluded"], {"prefix_mismatch":1})
        self.assertEqual(report["wins"]["unknown_pairs"],1)

    def test_runner_qualifies_pilot_and_uses_cached_pairs(self):
        seeds = [f"X{i}" for i in range(8)]
        base, _ = run(seeds)
        archive = {record["row"]["seed"]:record["row"] for record in base}
        with TemporaryDirectory() as root:
            args = SimpleNamespace(out=Path(root), deadline=None, attempt="T")
            plan = {"experiment":"test"}
            with patch("builtins.print"):
                first = ar22.run_batches(args, ar19, ar20, plan, archive,
                                         lambda a,o,b,t: run(b,t)[0])
                cached = ar22.run_batches(args, ar19, ar20, plan, archive,
                                          lambda *xs: self.fail("Expected to resume cached replays"))
            self.assertEqual(first,cached)
            self.assertTrue((args.out/"ready-T.json").is_file())
            self.assertEqual(first["control_archive_exact"],8)
            self.assertEqual(first["comparisons"]["combat"]["wins"]["gained"],8)
