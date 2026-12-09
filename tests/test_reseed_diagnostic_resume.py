import unittest

from scripts.resume_reseed_engine_diagnostic import (
    COPY_BEGIN, COPY_END, OLD_BASELINE, OLD_BUILD, revise_controller,
)


def controller_stub():
    return ("def run_controller():\n" + OLD_BASELINE + "\n"
            + COPY_BEGIN + "    copy_original_engine()\n" + COPY_END
            + OLD_BUILD + "\n    probe(copy,'original',payload)\n")


class ReseedResumeTests(unittest.TestCase):
    def test_reuse_copy_and_pass_documented_build_properties(self):
        result = revise_controller(controller_stub())
        self.assertIn("reuse-diagnostic-copy", result)
        self.assertIn("copy.parent!=upstream.parent", result)
        self.assertIn("replacement(orig_cs.read_text", result)
        self.assertIn("-p:Sts2GameVersion=v0.114.0", result)
        self.assertIn("-p:Sts2GameDir=", result)
        self.assertNotIn("copy_original_engine", result)
        self.assertNotIn("probe(upstream,'baseline',payload)", result)
        self.assertIn("probe(copy,'original',payload)", result)

    def test_reject_changed_controller(self):
        with self.assertRaises(ValueError):
            revise_controller(controller_stub().replace(OLD_BUILD, "    unexpected_build()"))

    def test_reject_ambiguous_controller(self):
        with self.assertRaises(ValueError):
            revise_controller(controller_stub().replace(COPY_BEGIN, COPY_BEGIN * 2))


if __name__ == "__main__":
    unittest.main()
