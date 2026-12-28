"""Protocol and framing unit tests for the live STS2 v0.115.0 mod inference server."""

import io
import json
import socket
import struct
import threading
import unittest

import numpy as np

from scripts.serve_live_mod import LiveModServer, LivePolicyAdvisor, _read_packet, _write_packet
from sts2_rl.entity_student import EntityStudent


def build_fake_format28_frame(num_actions: int = 3) -> bytes:
    """Construct a valid strictly-public binary Format-28 frame matching Observation.Serialize()."""
    header = np.zeros(34, dtype=np.int32)
    header[0] = 28
    header[1] = 1  # COMBAT
    header[2] = 3  # 3 tokens
    header[3] = num_actions
    header[6] = 0  # act 1
    header[7] = 5  # floor 5
    header[8] = 65
    header[9] = 80
    header[11] = 1  # in_combat

    tok_ints = np.array([
        [1, 0, 0, -1, 0],     # GLOBAL
        [2, 10, 1, -1, 0],    # ALLY player
        [2, 20, 2, -1, 0],    # ENEMY
    ], dtype=np.int32)
    tok_feats = np.zeros((3, 22), dtype=np.float32)  # V28 writes 22 feats per token
    tok_feats[0, 14] = 1.0
    tok_feats[1, 0] = 65.0
    tok_feats[2, 0] = 40.0
    tok_priv = np.zeros((3, 2), dtype=np.float32)

    cand_ints = np.zeros((num_actions, 5), dtype=np.int32)
    cand_ints[0] = [2, 1, 2, 0, 0]
    cand_ints[1] = [2, 1, -1, 0, 0]
    cand_ints[2] = [1, -1, -1, 0, 0]
    cand_feats = np.zeros((num_actions, 14), dtype=np.float32)  # V28 writes 14 feats per cand

    labels = json.dumps(["出 痛击 → 颚虫", "出 防御", "结束回合"], ensure_ascii=False).encode("utf-8")
    return (
        header.tobytes()
        + tok_ints.tobytes()
        + tok_feats.tobytes()
        + tok_priv.tobytes()
        + cand_ints.tobytes()
        + cand_feats.tobytes()
        + struct.pack("<i", len(labels))
        + labels
    )


class _DummyAdvisor(LivePolicyAdvisor):
    def __init__(self):
        from scripts.serve_live_mod import _ensure_protocol_import
        from sts2_rl.stall_guard import CombatStallGuard, GuardConfig

        self._parse = _ensure_protocol_import()
        self.device = "cpu"
        self.model = EntityStudent("attention", width=32, layers=1).eval().requires_grad_(False)
        self.model_label = "Dummy-32x1"
        self.use_guard = True
        self._guard = CombatStallGuard(GuardConfig())
        self._lock = threading.Lock()
        self._last_floor = -1
        self._last_act = -1


class _MemorySocket:
    def __init__(self):
        self._buf = io.BytesIO()

    def sendall(self, data: bytes) -> None:
        pos = self._buf.tell()
        self._buf.seek(0, io.SEEK_END)
        self._buf.write(data)
        self._buf.seek(pos)

    def recv_into(self, view, n: int) -> int:
        chunk = self._buf.read(n)
        k = len(chunk)
        view[:k] = chunk
        return k


class LiveModServerTest(unittest.TestCase):
    def test_advise_bytes_format28_scoring_and_probs(self):
        advisor = _DummyAdvisor()
        frame = build_fake_format28_frame(3)
        resp = advisor.advise_bytes(frame)
        self.assertIsNone(resp["error"])
        self.assertIn(resp["action"], (0, 1, 2))
        self.assertEqual(len(resp["top"]), 3)
        self.assertAlmostEqual(sum(c["prob"] for c in resp["top"]), 1.0, places=4)
        self.assertEqual(resp["model"], "Dummy-32x1")
        self.assertEqual(resp["_meta"]["decision"], "COMBAT")

    def test_packet_framing_roundtrip(self):
        mem = _MemorySocket()
        payload = build_fake_format28_frame(3)
        _write_packet(mem, payload)
        self.assertEqual(_read_packet(mem), payload)

    def test_live_tcp_roundtrip_if_loopback_permitted(self):
        advisor = _DummyAdvisor()
        try:
            server = LiveModServer(advisor, host="127.0.0.1", port=0, verbose=False)
        except PermissionError:
            self.skipTest("Loopback socket bind restricted in sandbox")
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            frame = build_fake_format28_frame(3)
            try:
                with socket.create_connection(("127.0.0.1", server.bound_port), timeout=5) as sock:
                    _write_packet(sock, frame)
                    resp = json.loads(_read_packet(sock).decode("utf-8"))
            except PermissionError:
                self.skipTest("Loopback socket connect restricted in sandbox")
            self.assertIsNone(resp["error"])
            self.assertIn(resp["action"], (0, 1, 2))
            self.assertEqual(len(resp["top"]), 3)
        finally:
            server.close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
