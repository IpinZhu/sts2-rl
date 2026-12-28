"""Run sampled public-input & hidden-state perturbation NoSL audit on Unified-128x4."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import study_teacher_guidance as tg
from scripts import train_unified_student as training
from sts2_rl.entity_student import collate_public, public_position
from sts2_rl.local_core import (
    load_entity_checkpoint,
    read_json,
    setup_v115_runtime,
    write_json,
)


class StudentProbWrapper:
    def __init__(self, model, device: str):
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)

    @torch.inference_mode()
    def probabilities(self, observations):
        for obs in observations:
            tg.check_visible(obs)
        positions = [public_position(obs) for obs in observations]
        batch = tuple(t.to(self.device) for t in collate_public(positions))
        probs = self.model(*batch).float().softmax(dim=-1).cpu().numpy()
        out = []
        for obs, p in zip(observations, probs, strict=True):
            q = p[: obs.num_actions]
            if not np.isfinite(q).all() or not np.isclose(q.sum(), 1.0, atol=1e-6):
                raise RuntimeError("Student probability outside legal candidate set")
            out.append(q)
        return out


def main():
    args, runtime_info = setup_v115_runtime("cuda", envs=1)
    train_summary = read_json(training.OUT / "summary.json")
    cpu_model, _ = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=train_summary["checkpoint_sha256"],
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    gpu_model, _ = load_entity_checkpoint(
        training.MODEL_PATH,
        expected_sha=train_summary["checkpoint_sha256"],
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=training.CFG["arm"],
    )
    out_dir = training.OUT.parent / "pilot-128x4" / "nosl-audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out = out_dir
    args.prefix = "LZUA"
    args.audit_count = 4
    report = tg.audit(
        args,
        StudentProbWrapper(cpu_model, "cpu"),
        StudentProbWrapper(gpu_model, "cuda"),
    )
    report["checkpoint_sha256"] = train_summary["checkpoint_sha256"]
    report["arm"] = training.CFG["arm"]
    write_json(out_dir / "summary.json", report)
    if report["status"] != "passed":
        raise SystemExit("NoSL perturbation audit failed")
    print(f"[nosl-audit] PASSED {len(report['checks'])}/{len(report['checks'])} anchors", flush=True)


if __name__ == "__main__":
    main()
