from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

p = Path(__file__).resolve().parents[1] / "scripts/study_entity_ar16_exact.py"
spec = importlib.util.spec_from_file_location("exact", p)
exact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exact)


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def record(seed, outcome="lost", act=0, floor=17, decisions=100):
    return dict(seed=seed, outcome=outcome, act=act, floor=floor, decisions=decisions)


class ExactReplayTests(unittest.TestCase):
    def test_previous_replay_distinguishes_terminal_and_count(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a = record("a", decisions=None)
            b = record("b")
            write(root/"replay-G2/000000.json", [
                dict(seed="a", archived=a, actual=dict(a, decisions=102)),
                dict(seed="b", archived=b, actual=dict(b, outcome="won", floor=50, act=2)),
            ])
            stats = exact.diagnose_previous(root, ["G2"])["G2"]
            self.assertEqual(stats["terminal_matches"], 1)
            self.assertEqual(stats["decisions_only_mismatches"], 1)
            self.assertEqual(stats["different_fields"], {"outcome": 1, "floor": 1, "act": 1, "decisions": 1})

    def test_hook_observes_decision_before_step_and_ignores_other_slots(self):
        calls = []
        frames = {
            0: SimpleNamespace(num_actions=2, floor=6),
            1: SimpleNamespace(num_actions=1, floor=7),
        }
        def engine_call(engine, requests):
            calls.append(requests)
            return {slot: (frames[slot], None) for slot in requests}
        def candidate(obs, action, location):
            return (obs.floor, action, location["floor"])
        hook, traces, resets = exact.candidate_trace(engine_call, {"a"}, {"a", "b"}, candidate, lambda _: None)
        engine = object()
        hook(engine, {0: {"op": "reset", "seed": "a"}, 1: {"op": "reset", "seed": "b"}})
        hook(engine, {0: {"op": "step", "action": 1}, 1: {"op": "step", "action": 0}})
        self.assertEqual(traces, {"a": [(6, 1, 6)]})
        self.assertEqual(resets, {"a": 1, "b": 1})
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(RuntimeError, "outside"):
            hook(engine, {0: {"op": "reset", "seed": "other"}})
        self.assertEqual(len(calls), 2)

    def test_evaluator_preserves_full_batches_and_resumes(self):
        class Engines:
            def call(self, requests):
                return {i: (SimpleNamespace(floor=6, num_actions=2), None) for i in requests}

        seeds = [f"AR15E{i:06X}" for i in range(12)]
        selected = {seeds[1], seeds[10]}
        reset_blocks = []
        counts = Counter()
        ar16 = SimpleNamespace(SEEDS=seeds, replay_signature=lambda row: row,
                               candidate_record=lambda obs, a, loc: dict(action=a, floor=loc["floor"]))
        modules = {
            "scripts.train_alphadefect_ppo": SimpleNamespace(Engines=Engines),
            "scripts.study_teacher_guidance": SimpleNamespace(check_visible=lambda obs: None),
        }

        def evaluate(args, models, contrasts):
            self.assertEqual(list(models), ["G2"])
            self.assertEqual(args.prefix, "AR15")
            self.assertEqual(args.eval_count, 12)
            engine = Engines()
            for offset in range(0, 12, 4):
                path = args.out/"eval-G2"/f"{offset:06d}.json"
                block = seeds[offset:offset+4]
                if path.exists():
                    self.assertEqual([r["seed"] for r in exact.read(path)["runs"]], block)
                    continue
                reset_blocks.append(block)
                counts[offset] += 1
                if offset == 8 and counts[offset] == 1:
                    raise InterruptedError("budget expired")
                engine.call({i: dict(op="reset", seed=seed) for i, seed in enumerate(block)})
                engine.call({i: dict(op="step", action=1) for i in range(4)})
                write(path, dict(runs=[record(seed) for seed in block]))

        with TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            p = Path(folder)
            out, source = p/"out", p/"archive"
            out.mkdir()
            for offset in range(0, 12, 4):
                write(source/"eval-G2"/f"{offset:06d}.json", dict(runs=[record(s) for s in seeds[offset:offset+4]]))
            joined = {s: {"G2": record(s)} for s in seeds}
            args = SimpleNamespace(out=out)
            driver = SimpleNamespace(evaluate=evaluate)
            with self.assertRaises(InterruptedError):
                exact.replay_via_evaluator(args, ar16, driver, "G2", object(), source, selected, joined, write)
            self.assertTrue((out/"exact-G2/000000.json").exists())
            result = exact.replay_via_evaluator(args, ar16, driver, "G2", object(), source, selected, joined, write)
            self.assertEqual(set(result), selected)
            self.assertTrue(all(row["reproduced"] for row in result.values()))
            self.assertEqual(counts, {0: 1, 8: 2})
            self.assertNotIn(seeds[4:8], reset_blocks)
            self.assertEqual(result[seeds[1]]["trace"], [{"action": 1, "floor": 6}])


if __name__ == "__main__":
    unittest.main()
