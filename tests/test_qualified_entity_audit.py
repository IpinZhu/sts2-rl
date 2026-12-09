from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import qualified_entity_audit as q
from scripts.build_qualified_entity_driver import build_driver


def probe_summary():
    rows = [dict(prefix=k, mutations=[dict(salt=s, rewards=r, public_differences=[],
                                          changed_cells=[], hidden_changed=True, probability_delta=0.0)
                                     for s in (173, 941, 2027) for r in (False, True)])
            for k in (6, 7)]
    return dict(status="complete", diagnostic_only=True, original_path_reproduced=True,
                inplace_candidate_passed=True, errors={}, original_engine_sha256=q._ORIG_ENGINE_SHA,
                diagnostic_engine_sha256=q._DIAG_ENGINE_SHA, results={"inplace": rows})


class QualifiedAuditTests(unittest.TestCase):
    def test_all_twelve_exact_diagnostic_trials_required(self):
        report = probe_summary()
        q._verify_inplace_probe(report)
        report["results"]["inplace"][1]["mutations"][0]["public_differences"] = ["tok_feats"]
        with self.assertRaises(ValueError):
            q._verify_inplace_probe(report)
        report = probe_summary()
        report["results"]["inplace"][0]["mutations"].pop()
        with self.assertRaises(ValueError):
            q._verify_inplace_probe(report)

    def test_normal_equivalence_includes_hidden_and_terminal_fields(self):
        obs = SimpleNamespace(header=np.zeros(34), tok_ints=np.zeros((1, 5)), tok_feats=np.zeros((1, 30)),
                              cand_ints=np.zeros((1, 5)), cand_feats=np.zeros((1, 20)), tok_priv=np.zeros((1, 2)),
                              done=False, stuck=False, victory=False, num_actions=1, hp=80, floor=1,
                              act=0, decision="MAP", extra=None)
        b = SimpleNamespace(**vars(obs))
        self.assertEqual(q._q_public_diff(obs, b), [])
        b.tok_priv = np.ones((1, 2))
        b.done = True
        self.assertEqual(q._q_public_diff(obs, b), ["tok_priv", "done"])

    def test_reseed_environment_restored_even_on_error(self):
        with patch.dict(os.environ, {"STS2_RESEED_DIAG_MODE": "original"}):
            with self.assertRaises(RuntimeError):
                with q._q_reseed_mode():
                    self.assertEqual(os.environ["STS2_RESEED_DIAG_MODE"], "inplace")
                    raise RuntimeError("test")
            self.assertEqual(os.environ["STS2_RESEED_DIAG_MODE"], "original")

    def test_source_only_reseed_may_differ(self):
        original_method = "    internal static void Reseed(uint seed, bool keepTop = false)\n    {\n        Old();\n    }"
        new_method = original_method.replace("Old();", "Inplace();")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            left, right = (Path(folder) / k for k in ("original", "copy"))
            for root, method in ((left, original_method), (right, new_method)):
                path = root / "engine/Sts2Headless" / q._REL_CODE
                path.parent.mkdir(parents=True)
                path.write_text("before\n" + method + "\nafter\n", encoding="utf-8")
                (path.parent / "Other.cs").write_text("same", encoding="utf-8")
            self.assertEqual(q._verify_diagnostic_source(left, right, new_method), 2)
            (right / "engine/Sts2Headless/Engine/Other.cs").write_text("different")
            with self.assertRaises(ValueError):
                q._verify_diagnostic_source(left, right, new_method)

    def test_qualified_driver_keeps_original_unchanged(self):
        root = Path(__file__).resolve().parents[1] / "scripts"
        base = (root / "study_entity_followup.py").read_text(encoding="utf-8")
        extra = (root / "qualified_entity_audit.py").read_text(encoding="utf-8")
        result = build_driver(base, extra)
        self.assertIn("args.audit_engine_info = verify_qualified_engine", result)
        self.assertIn("verified = qualified_audit(args,", result)
        self.assertIn("validate_qualified_report(args, verified)", result)
        self.assertIn("collect_cohort(args", result)
        self.assertEqual((root / "study_entity_followup.py").read_text(encoding="utf-8"), base)
        with self.assertRaises(ValueError):
            build_driver(base.replace("args = parser.parse_args()", "args = different()"), extra)


if __name__ == "__main__":
    unittest.main()
