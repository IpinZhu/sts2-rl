"""Offline Windows A3 distillation on the isolated v0.115.0 runtime."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import monotonic

# HIP uses the process temporary path at its first allocation. Set this before
# importing torch, without changing the caller's environment or other projects.
if __name__ == "__main__" and os.name == "nt":
    temp_root = Path(__file__).resolve().parents[1] / "data/runs/local-runtime/tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ.update({key: str(temp_root) for key in ("TMP", "TEMP", "TMPDIR")})

import torch

from scripts import study_entity_architecture as arch
from scripts.study_entity_followup import evaluate
from sts2_rl.student import vocabulary_power_ids

RUNS = arch.ROOT / "data/runs"
RUNTIME = RUNS / "local-runtime"
PAYLOAD = RUNS / "ppo-picker-6h-20261129/local-entity-architecture-payload-v1"
OLD_VOCAB = "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a"
CPU_DRIVER_V1 = "38dbf7605f2b4e5afc8a9b48377d9e2509768dbf38b6e7fea97d35c0730a128b"
LOCAL_DRIVER_V2 = "c475a844f75701145194996f76c602f39074852eb963411eaf2285a205ecf8c2"
PPO_BEFORE_RETRY = "d74ea1fecfa438b2ef34dea6525750011c16056104f07017b76b212bbbbc3ce8"
PPO_WITH_RETRY = "16b816523c3c642699ea9b76b2e346367706a3723d2377d0f77a2dec484cd92e"


def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/HIP GPU available. Use --device cpu for the separate CPU run.")
    x = torch.full((64, 64), 0.125, device="cuda", requires_grad=True)
    y = x @ x
    y.sum().backward()
    if not (torch.all(y == 1).item() and torch.all(x.grad == 16).item()):
        raise RuntimeError("GPU matrix product or gradient verification failed")
    print(f"GPU verified: {torch.cuda.get_device_name()} / torch {torch.__version__}", flush=True)


def check_manifest(path, plan):
    if path.exists():
        old = arch.read(path)
        if old == plan:
            return
        # Match the entire prior plan, including both sides of the I/O-only
        # change in the shared PPO module. Never accept arbitrary PPO edits.
        driver = "scripts/train_entity_local.py"
        ppo = "scripts/train_alphadefect_ppo.py"
        previous = plan["code"].copy()
        if previous.get(ppo) == PPO_WITH_RETRY:
            previous[ppo] = PPO_BEFORE_RETRY
        cpu_v1 = dict(plan, code={**previous, driver: CPU_DRIVER_V1})
        local_v2 = dict(plan, code={**previous, driver: LOCAL_DRIVER_V2})
        if plan["config"]["device"] == "cpu" and old == cpu_v1:
            backup = "manifest.cpu-v1.json"
        elif plan["code"].get(ppo) == PPO_WITH_RETRY and old == local_v2:
            backup = "manifest.local-v2.json"
        else:
            raise ValueError("Runtime or configuration changed. Preserve the previous run in a separate directory.")
        arch.write_json(path.with_name(backup), old)
    arch.write_json(path, plan)


def initial_policy(checkpoint, old, new):
    # The original Windows checkpoint hashes CRLF bytes. No existing ID may move.
    text = old.read_text(encoding="utf-8")
    original = hashlib.sha256(text.replace("\n", "\r\n").encode()).hexdigest()
    keys = text.splitlines()
    if original != OLD_VOCAB or new.read_text(encoding="utf-8").splitlines() != (
        keys + ["POWER.MOCK_AFTER_CARD_DRAWN_POWER"]
    ):
        raise ValueError("Unexpected vocabulary migration")
    model = arch.load_policy(checkpoint, original)
    if tuple(model.power_ids) != vocabulary_power_ids(new):
        raise ValueError("Power feature IDs changed")
    with torch.no_grad():
        model.entity.weight[len(keys)].zero_()
    return model.eval()


def train(args, vocab):
    initial = initial_policy(args.init, args.upstream.parent / "game-v0.114.0/engine/catalog/vocab.txt",
                             args.upstream / "engine/catalog/vocab.txt").to(args.student_device)
    teacher = arch.audited_teacher(args)
    train_set, validation, data_hash, ts, vs, dataset = arch.collect_dataset(args, teacher, initial)
    del teacher
    model, report = arch.fit(args, "A3", train_set, validation, initial.power_ids, vocab, data_hash, ts, vs)
    del train_set, validation
    evaluation, comparisons = evaluate(args, {"initial": initial, "A3": model}, [("initial", "A3")])
    result = dict(status="complete", audit="passed", game="v0.115.0", smoke=args.smoke,
                  primary_metric="whole_run_wins", primary_comparison="A3_minus_initial",
                  eval_prefix=args.prefix + "E", planned_seeds=args.eval_count, training=report,
                  labels=dataset["train_labels"], evaluation=evaluation, comparisons=comparisons)
    arch.write_json(args.out / "summary.json", result)
    arch.write_json(args.out / "progress.json", {"status": "complete"})
    print(json.dumps(evaluation, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        parser.error("Use a finite, positive time budget")
    kind = "smoke" if args.smoke else "train"
    suffix = "-gpu" if args.device == "cuda" else ""
    args.out = RUNS / f"local-a3-v115-{kind}{suffix}"
    args.upstream = RUNTIME / "upstream/game-v0.115.0"
    args.game_bin = RUNTIME / "game-bin"
    args.dotnet = Path(shutil.which("dotnet") or "dotnet.exe").resolve(strict=True)
    args.teacher = PAYLOAD / "ironclad_ema_v24782.pt"
    args.init = PAYLOAD / "student-00000016.pt"
    args.teacher_device = args.student_device = args.device
    args.prefix = "ARLS" if args.smoke else "ARLT"
    args.envs, args.engine_timeout, args.combat_stride = 4, 45, 3
    args.audit_count, args.collect_count, args.validation_count, args.eval_count = (
        (1, 2, 1, 2) if args.smoke else (4, 128, 32, 256))
    args.fit_updates, args.batch_size = (4, 8) if args.smoke else (4096, 64)
    if arch.digest(args.teacher) != arch.TEACHER_SHA or arch.digest(args.init) != arch.INIT_SHA:
        raise ValueError("Frozen teacher or student changed")
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.115.0":
        raise ValueError("Wrong runtime version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools")]
    torch.set_num_threads(4)
    vocab = arch.vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    plan = dict(schema="local-entity-v115-v1", teacher_sha256=arch.TEACHER_SHA, init_sha256=arch.INIT_SHA,
                vocab_sha256=vocab, game_sha256=arch.digest(args.game_bin / "sts2.dll"),
                engine_sha256=arch.digest(args.upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                torch_version=str(torch.__version__),
                code={p: arch.digest(arch.ROOT / p) for p in (
                    "scripts/train_entity_local.py", "scripts/study_entity_architecture.py",
                    "scripts/study_entity_followup.py", "scripts/study_teacher_guidance.py",
                    "scripts/train_alphadefect_ppo.py", "sts2_rl/entity_student.py", "sts2_rl/student.py")},
                config={k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "max_hours"})
    args.out.mkdir(parents=True, exist_ok=True)
    args.deadline = monotonic() + args.max_hours * 3600
    with arch.run_lock(args.out):
        manifest = args.out / "manifest.json"
        check_manifest(manifest, plan)
        progress = args.out / "progress.json"
        if (args.out / "summary.json").exists():
            print(json.dumps(arch.read(args.out / "summary.json")["evaluation"], indent=2))
            return
        try:
            if args.device == "cuda":
                arch.progress(args, "gpu-check", 0, 1)
                check_gpu()
            train(args, vocab)
        except BaseException as exc:
            state = arch.read(progress) if progress.exists() else {}
            paused = isinstance(exc, (arch.BudgetElapsed, KeyboardInterrupt))
            arch.write_json(progress, dict(state, status="paused" if paused else "failed"))
            if not paused:
                raise
            print("Paused. Run the same command to resume.")


if __name__ == "__main__":
    main()
