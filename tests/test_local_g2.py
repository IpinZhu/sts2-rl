from copy import deepcopy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts import eval_local_g2 as base
from scripts import train_local_g2 as pilot


class TransferTests(TestCase):
    def test_append_only_migration_keeps_old_actions_and_weights(self):
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            old.write_bytes(b"<pad>\n<unk>\nCARD.A\n")
            new.write_bytes(old.read_bytes() + (base.NEW_POWER + "\n").encode())
            sha = hashlib.sha256(old.read_bytes().replace(b"\n", b"\r\n")).hexdigest()
            original = base.arch.build("A3", ()).eval()
            model = deepcopy(original)
            with patch.object(base.local, "OLD_VOCAB", sha):
                self.assertEqual(base.migrate(model, old, new), 3)
                new.write_bytes(b"<pad>\nCARD.A\n<unk>\n" + (base.NEW_POWER + "\n").encode())
                with self.assertRaisesRegex(ValueError, "migration"):
                    base.migrate(model, old, new)
            expected = deepcopy(original.state_dict())
            expected["id_emb.weight"][3].zero_()
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, expected[key]))
            position = base.arch.PublicPosition(
                torch.zeros(34), torch.tensor([[1, 2, 1, -1, 0]]), torch.zeros(1, 30),
                torch.tensor([[0, 0, -1, 2, 0], [1, -1, -1, 1, 0]]), torch.zeros(2, 20))
            batch = base.arch.to_batch([position], model, "cpu")
            with torch.inference_mode():
                self.assertTrue(torch.equal(original(*batch), model(*batch)))

    def test_incompatible_plan_or_unidentified_archive_cannot_resume(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / ".training.lock").touch()
            base.bind(out, {"id": 1})
            base.bind(out, {"id": 1})
            with self.assertRaises(ValueError):
                base.bind(out, {"id": 2})
            self.assertEqual(base.arch.read(out / "manifest.json"), {"id": 1})
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "latest.pt").touch()
            with self.assertRaises(ValueError):
                base.bind(out, {"id": 1})

    def test_no_holdout_or_online_seed_in_replay(self):
        source = dict(train_seeds=["src"], validation_seeds=["old-val"])
        replay = dict(train_seeds=["local"], validation_seeds=["val"])
        train, valid = pilot.check_splits(source, replay, ["eval"], pilot.CFG)
        self.assertEqual(len(train), 66)
        self.assertEqual(valid, ["old-val", "val"])
        for conflict in ("src", "old-val", "local", "val", "LGPT000000"):
            with self.assertRaises(ValueError):
                pilot.check_splits(source, replay, [conflict], pilot.CFG)
        with self.assertRaises(ValueError):
            pilot.check_splits(source, dict(replay, train_seeds=["LGPT000001"]), ["eval"], pilot.CFG)

    def test_replay_is_balanced_and_reproducible_by_step(self):
        data = [SimpleNamespace(source=key, i=i) for key in ("teacher", "student") for i in range(8)]
        replay = pilot.LocalReplay(data)
        batch = replay.batch(0)
        self.assertEqual(batch, replay.batch(0))
        self.assertNotEqual(batch, replay.batch(1))
        self.assertEqual(len(batch), 64)
        self.assertEqual(sum(e.source == "teacher" for e in batch), 32)
        with self.assertRaises(ValueError):
            pilot.LocalReplay(data[:8])
