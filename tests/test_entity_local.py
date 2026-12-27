import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from scripts import train_entity_local as local
from scripts import train_alphadefect_ppo as ppo


class AtomicWriteTests(TestCase):
    @staticmethod
    def windows_error(code):
        error = PermissionError("replace blocked")
        error.winerror = code
        return error

    def test_temporary_reader_holds_old_snapshot_until_retry(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "progress.json"
            path.write_text("old", encoding="utf-8")
            write = Mock(side_effect=lambda p: p.write_text("new", encoding="utf-8"))
            replace = Path.replace
            errors = iter((5, 32, 33))

            def busy(pending, target):
                self.assertEqual(target.read_text(encoding="utf-8"), "old")
                code = next(errors, None)
                if code is not None:
                    raise self.windows_error(code)
                return replace(pending, target)

            with patch.object(Path, "replace", busy), patch.object(ppo, "sleep") as wait:
                ppo.atomic_write(path, write)
            write.assert_called_once_with(path.with_suffix(".json.tmp"))
            self.assertEqual(wait.call_count, 3)
            self.assertEqual(path.read_text(encoding="utf-8"), "new")
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_permanent_failure_surfaces_and_preserves_old_snapshot(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "progress.json"
            path.write_text("old", encoding="utf-8")
            for error, retries in ((self.windows_error(5), 7), (PermissionError(), 0)):
                with patch.object(Path, "replace", side_effect=error), patch.object(ppo, "sleep") as wait:
                    with self.assertRaises(PermissionError) as raised:
                        ppo.write_json(path, {"status": "running"})
                self.assertIs(raised.exception, error)
                self.assertEqual(wait.call_count, retries)
                self.assertEqual(path.read_text(encoding="utf-8"), "old")


class LocalRuntimeTests(TestCase):
    def test_io_migration_preserves_manifest_and_rejects_other_changes(self):
        driver = "scripts/train_entity_local.py"
        writer = "scripts/train_alphadefect_ppo.py"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            backup = path.with_name("manifest.local-v2.json")
            old = {"config": {"device": "cuda"}, "code": {
                driver: local.LOCAL_DRIVER_V2, writer: local.PPO_BEFORE_RETRY, "model": "a"}}
            local.arch.write_json(path, old)
            code = {driver: "new", writer: local.PPO_WITH_RETRY, "model": "a"}
            plan = dict(old, code=code)
            for change in (dict(plan, config={"device": "cpu"}),
                           dict(plan, code={**code, writer: "other"}),
                           dict(plan, code={**code, "model": "b"})):
                with self.assertRaises(ValueError):
                    local.check_manifest(path, change)
                self.assertFalse(backup.exists())
                self.assertEqual(local.arch.read(path), old)
            local.check_manifest(path, plan)
            local.check_manifest(path, plan)
            self.assertEqual(local.arch.read(backup), old)
            self.assertEqual(local.arch.read(path), plan)
            with self.assertRaises(ValueError):
                local.check_manifest(path, old)

    def test_no_gpu_does_not_silently_reuse_cpu_run(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GPU available"):
                local.check_gpu()

    def test_migrate_only_known_cpu_driver(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            key = "scripts/train_entity_local.py"
            old = {"config": {"device": "cpu"}, "code": {key: local.CPU_DRIVER_V1, "trainer": "abc"}}
            local.arch.write_json(path, old)
            plan = dict(old, code={key: "new", "trainer": "abc"})
            for change in (dict(plan, config={"device": "cuda"}), dict(plan, code={key: "new", "trainer": "def"})):
                with self.assertRaises(ValueError):
                    local.check_manifest(path, change)
                self.assertEqual(local.arch.read(path), old)
            local.check_manifest(path, plan)
            self.assertEqual(local.arch.read(path.with_name("manifest.cpu-v1.json")), old)
            self.assertEqual(local.arch.read(path), plan)
            with self.assertRaises(ValueError):
                local.check_manifest(path, old)


class LocalVocabularyTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old = Path(tmp.name) / "old"
        self.new = Path(tmp.name) / "new"
        self.old.write_bytes(b"<pad>\nCARD.A\n")
        self.new.write_bytes(self.old.read_bytes() + b"POWER.MOCK_AFTER_CARD_DRAWN_POWER\n")
        sha = hashlib.sha256(b"<pad>\r\nCARD.A\r\n").hexdigest()
        with_hash = patch.object(local, "OLD_VOCAB", sha)
        with_hash.start()
        self.addCleanup(with_hash.stop)

    def test_only_new_embedding_is_zeroed(self):
        model = local.arch.build("A0", ())
        before = model.entity.weight.detach().clone()
        with patch.object(local.arch, "load_policy", return_value=model) as load, \
                patch.object(local, "vocabulary_power_ids", return_value=()):
            result = local.initial_policy(Path("student.pt"), self.old, self.new)
        load.assert_called_once_with(Path("student.pt"), local.OLD_VOCAB)
        before[2].zero_()
        self.assertTrue(torch.equal(before, result.entity.weight))
        self.assertFalse(result.training)

    def test_reordered_ids_rejected(self):
        self.new.write_bytes(b"CARD.A\n<pad>\nPOWER.MOCK_AFTER_CARD_DRAWN_POWER\n")
        with self.assertRaisesRegex(ValueError, "migration"):
            local.initial_policy(Path("unused"), self.old, self.new)

    def test_unknown_source_rejected_even_if_prefix_matches(self):
        self.old.write_bytes(b"<pad>\nCARD.B\n")
        self.new.write_bytes(self.old.read_bytes() + b"POWER.MOCK_AFTER_CARD_DRAWN_POWER\n")
        with self.assertRaisesRegex(ValueError, "migration"):
            local.initial_policy(Path("unused"), self.old, self.new)
