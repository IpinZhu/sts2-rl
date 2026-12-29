"""Local TCP inference server for the live STS2 v0.115.0 Sts2RlBridge mod.

Listens on 127.0.0.1:18528, receives length-prefixed binary Format-28 observations
produced by `Sts2RlBridge.dll`, scores legal actions with the frozen `Unified-128x4.pt`
network (strict NoSL public features only), optionally applies `CombatStallGuard`,
and replies with JSON containing the chosen action and top-K probability breakdown.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import socket
import struct
import sys
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import confirm_unified_student as confirm
from scripts import train_unified_student as training
from sts2_rl.entity_student import public_position
from sts2_rl.local_core import (
    TOLERANCE,
    UPSTREAM,
    VOCAB_PATH,
    decide_band,
    file_sha256,
    load_entity_checkpoint,
    score_positions,
)
from sts2_rl.stall_guard import CombatStallGuard, GuardConfig


def _ensure_protocol_import():
    py_dir = str(UPSTREAM / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from sts2env.protocol import parse

    return parse


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("client disconnected")
        got += k
    return bytes(buf)


def _read_packet(sock: socket.socket) -> bytes:
    head = _recv_exact(sock, 4)
    (n,) = struct.unpack("<i", head)
    if n <= 0 or n > 16 * 1024 * 1024:
        raise ValueError(f"Invalid packet length {n}")
    return _recv_exact(sock, n)


def _write_packet(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("<i", len(payload)) + payload)


class LivePolicyAdvisor:
    """Thread-safe Format-28 scorer backed by frozen `Unified-128x4`."""

    def __init__(
        self,
        model_path: Path = training.MODEL_PATH,
        *,
        expected_sha: str | None = confirm.FROZEN_MODEL_SHA,
        device: str = "cpu",
        use_guard: bool = True,
        model_label: str = "Unified-128x4",
    ):
        self._parse = _ensure_protocol_import()
        vocab_sha = file_sha256(VOCAB_PATH)
        model, _ = load_entity_checkpoint(
            model_path,
            expected_sha=expected_sha,
            vocab_sha=vocab_sha,
            expected_arm=training.CFG["arm"] if expected_sha == confirm.FROZEN_MODEL_SHA else None,
        )
        if device == "cuda" and not torch.cuda.is_available():
            print("[live] CUDA/ROCm unavailable, falling back to CPU", flush=True)
            device = "cpu"
        self.device = device
        self.model = model.to(device).eval().requires_grad_(False)
        self.model_label = model_label
        self.use_guard = bool(use_guard)
        self._guard = CombatStallGuard(GuardConfig())
        self._lock = threading.Lock()
        self._last_floor = -1
        self._last_act = -1

    @torch.inference_mode()
    def advise_bytes(self, frame_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        obs = self._parse(frame_bytes)
        n_act = int(obs.num_actions)
        if n_act <= 0:
            return dict(action=-1, top=[], model=self.model_label, guard=None, latency_ms=0.0, error="无合法动作")

        pos = public_position(obs)
        with self._lock:
            if int(obs.act) < self._last_act or (int(obs.act) == self._last_act and int(obs.floor) < self._last_floor):
                self._guard = CombatStallGuard(GuardConfig())
            self._last_act = int(obs.act)
            self._last_floor = int(obs.floor)

            logits = score_positions(self.model, [pos], self.device)[0, :n_act]
            shifted = logits - float(np.max(logits))
            exps = np.exp(shifted)
            probs = exps / float(np.sum(exps))

            raw_choice = int(decide_band(logits[None, :], TOLERANCE)[0][0])
            chosen = raw_choice
            guard_mode = None
            if self.use_guard and obs.in_combat:
                self._guard.observe(obs)
                adj, guard_mode = self._guard.filter_scores(obs, logits)
                if guard_mode is not None:
                    chosen = int(decide_band(adj[None, :], TOLERANCE)[0][0])
                self._guard.record_action(obs, chosen, raw_choice=raw_choice, trigger=guard_mode)
            elif self.use_guard and not obs.in_combat:
                self._guard.observe(obs)

        order = np.argsort(-probs, kind="stable").tolist()
        labels = obs.labels if obs.labels and len(obs.labels) == n_act else [f"Action #{i}" for i in range(n_act)]
        top = [
            dict(index=int(idx), label=str(labels[idx]), prob=float(probs[idx]))
            for idx in order[:5]
        ]
        # Ensure chosen action is always visible at the top if guard overrode greedy
        if chosen not in [c["index"] for c in top[:3]]:
            top.insert(0, dict(index=int(chosen), label=str(labels[chosen]), prob=float(probs[chosen])))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return dict(
            action=int(chosen),
            top=top[:5],
            model=self.model_label,
            guard=guard_mode,
            latency_ms=round(latency_ms, 2),
            error=None,
            _meta=dict(
                act=int(obs.act) + 1,
                floor=int(obs.floor),
                hp=int(obs.hp),
                max_hp=int(obs.max_hp),
                decision=obs.decision.name,
            ),
        )


class LiveModServer:
    """Multi-client localhost TCP server for Sts2RlBridge.dll."""

    def __init__(self, advisor: LivePolicyAdvisor, host: str = "127.0.0.1", port: int = 18528, *, verbose: bool = True):
        self.advisor = advisor
        self.host = host
        self.port = port
        self.verbose = verbose
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(0.5)
        self.bound_port = int(self._sock.getsockname()[1])

    def serve_forever(self) -> None:
        if self.verbose:
            print(
                f"[live] STS2-RL Live Mod Server listening on {self.host}:{self.bound_port} "
                f"(model={self.advisor.model_label}, device={self.advisor.device}, guard={self.advisor.use_guard})",
                flush=True,
            )
            print("[live] In-game hotkeys: F8=AutoPlay ON/OFF | F9=Step 1 | F6=Speed | F7=Hide HUD", flush=True)
        try:
            while not self._stop.is_set():
                try:
                    conn, addr = self._sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
                t.start()
        finally:
            self.close()

    def _handle_client(self, conn: socket.socket, addr) -> None:
        if self.verbose:
            print(f"[live] Game connected from {addr[0]}:{addr[1]}", flush=True)
        try:
            with conn:
                while not self._stop.is_set():
                    frame = _read_packet(conn)
                    try:
                        reply = self.advisor.advise_bytes(frame)
                    except Exception as exc:
                        reply = dict(
                            action=-1,
                            top=[],
                            model=self.advisor.model_label,
                            guard=None,
                            latency_ms=0.0,
                            error=f"推理出错: {exc}",
                        )
                    meta = reply.pop("_meta", None)
                    if self.verbose and meta is not None:
                        top_str = " | ".join(f"{c['label']} ({c['prob']*100:.1f}%)" for c in reply["top"][:3])
                        g = f" [guard:{reply['guard']}]" if reply.get("guard") else ""
                        print(
                            f"[A{meta['act']} F{meta['floor']:02d} HP {meta['hp']}/{meta['max_hp']} {meta['decision']}] "
                            f"{reply['latency_ms']:.1f}ms{g} -> {top_str}",
                            flush=True,
                        )
                    _write_packet(conn, json.dumps(reply, ensure_ascii=False).encode("utf-8"))
        except (ConnectionError, OSError):
            if self.verbose:
                print(f"[live] Game disconnected ({addr[0]}:{addr[1]})", flush=True)

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except Exception:
            pass


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18528)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Inference device (default: cpu = ~2ms on 9950X with zero game GPU contention)")
    parser.add_argument("--no-guard", action="store_true", help="Disable public-history CombatStallGuard")
    parser.add_argument("--model", type=Path, default=training.MODEL_PATH)
    opt = parser.parse_args()

    expected_sha = confirm.FROZEN_MODEL_SHA if opt.model.resolve() == training.MODEL_PATH.resolve() else None
    advisor = LivePolicyAdvisor(
        opt.model,
        expected_sha=expected_sha,
        device=opt.device,
        use_guard=not opt.no_guard,
        model_label=opt.model.stem,
    )
    server = LiveModServer(advisor, host=opt.host, port=opt.port, verbose=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[live] Shutting down server.", flush=True)
        server.close()


if __name__ == "__main__":
    main()
