"""Guarded offline teacher replay from the teacher-guidance study's training cohorts."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .student import collate, encode

TEACHER_SHA = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"


class TeacherReplay:
    def __init__(self, groups):
        self.groups = [values for values in groups.values() if values]
        if not self.groups:
            raise ValueError("No usable teacher replay labels")
        self.count = sum(len(g) for g in self.groups)

    def loss(self, policy, device, count: int = 64):
        """Balance by act and decision type; use the checkpointed torch RNG."""
        samples = []
        for index in torch.randint(len(self.groups), (count,)).tolist():
            group = self.groups[index]
            samples.append(group[int(torch.randint(len(group), (1,)).item())])
        positions, targets = zip(*samples, strict=True)
        batch = tuple(t.to(device) for t in collate(list(positions)))
        target = pad_sequence(targets, batch_first=True).to(device)
        logits = policy(*batch)
        return -(target * F.log_softmax(logits, dim=-1).masked_fill(~batch[-1], 0)).sum(-1).mean()


def load_teacher_replay(root: Path, vocab: str, engine_hash: str, power_ids):
    """Read training-only batches, not the evaluation or privileged audit frames."""
    h = sha256()

    def checked(path):
        raw = path.read_bytes()
        h.update(path.relative_to(root).as_posix().encode() + b"\0" + sha256(raw).digest())
        return json.loads(raw)

    manifest = checked(root / "manifest.json")
    if (manifest.get("schema") != "teacher-guidance-v1" or manifest.get("teacher_sha256") != TEACHER_SHA
        or manifest.get("vocab_sha256") != vocab or manifest.get("engine_sha256") != engine_hash):
        raise ValueError("Teacher replay environment or teacher hash differs")
    audit = checked(root / "audit.json")
    if audit.get("status") != "passed" or not audit.get("checks") or not all(c.get("passed") for c in audit["checks"]):
        raise ValueError("Teacher replay has no passed sampled audit")
    if checked(root / "summary.json").get("status") != "complete":
        raise ValueError("Teacher guidance study is incomplete")
    prefix = manifest["config"]["prefix"]
    budget = manifest["config"]["collect_count"]
    groups, seeds = defaultdict(list), set()
    for phase, suffix in (("teacher-train", "T"), ("dagger-train", "D")):
        observed = set()
        for path in sorted((root / phase).glob("*.json")):
            for row in checked(path)["rows"]:
                seed = row["seed"]
                if (seed in seeds or seed in observed or not seed.startswith(prefix + suffix)
                    or row["result"]["seed"] != seed):
                    raise ValueError("Duplicate or out-of-cohort teacher replay seed")
                observed.add(seed)
                if row["result"]["outcome"] not in ("won", "lost"):
                    if row["samples"]:
                        raise ValueError("Unexpected labels from an incomplete game")
                    continue
                seen_steps = set()
                for s in row["samples"]:
                    p = torch.tensor(s["teacher_probs"], dtype=torch.float32)
                    n = len(s["c"])
                    if (n <= 1 or len(p) != n or not torch.isfinite(p).all() or (p < 0).any()
                        or abs(float(p.sum()) - 1) > 1e-6 or not 0 <= s["a"] < n
                        or not 0 <= s["teacher_action"] < n or p[s["teacher_action"]] != p.max()
                        or s["act"] not in (0, 1, 2) or type(s["combat"]) is not bool
                        or s["step"] in seen_steps or not 0 <= s["step"] < row["result"]["decisions"]):
                        raise ValueError(f"Invalid teacher replay label: {seed}")
                    seen_steps.add(s["step"])
                    groups[(s["act"], s["combat"])].append((encode(s, power_ids), p))
        expected = {f"{prefix}{suffix}{i:06X}" for i in range(budget)}
        if observed != expected:
            raise ValueError(f"Missing or extra training seeds in {phase}")
        seeds.update(observed)
    return TeacherReplay(groups), h.hexdigest(), seeds
