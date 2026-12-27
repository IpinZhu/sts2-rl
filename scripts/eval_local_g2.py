"""Replay frozen AR13 G2 on the v0.115.0 local A3 holdout, without a teacher."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import torch

from scripts import train_entity_local as local
from scripts import study_entity_architecture as arch
from scripts.study_entity_ar19_paired import G2_SHA
from scripts.study_entity_followup import evaluation_seeds, load_entity, summarize


SOURCE = local.RUNS / "local-a3-v115-train-gpu"
OUT = local.RUNS / "local-g2-v115-eval"
G2 = local.RUNS / "ppo-picker-6h-20261129/entity-project-ar13-v1/run/G2.pt"
NEW_POWER = "POWER.MOCK_AFTER_CARD_DRAWN_POWER"


def migrate(model, old, new):
    # The fixed 4096-row embedding already reserves space for this ID. All
    # header, token and candidate vocab references use this one table.
    text = old.read_text(encoding="utf-8")
    old_hash = hashlib.sha256(text.replace("\n", "\r\n").encode()).hexdigest()
    keys = text.splitlines()
    if (old_hash != local.OLD_VOCAB or new.read_text(encoding="utf-8").splitlines() != keys + [NEW_POWER]
            or len(keys) >= model.id_emb.num_embeddings):
        raise ValueError("Unexpected format-28 vocabulary migration")
    with torch.no_grad():
        model.id_emb.weight[len(keys)].zero_()
    return len(keys)


def prepare(out, prefix, count):
    upstream = local.RUNTIME / "upstream/game-v0.115.0"
    game = local.RUNTIME / "game-bin"
    vocab = upstream / "engine/catalog/vocab.txt"
    manifest = arch.read(SOURCE / "manifest.json")
    cfg = manifest["config"]
    if (cfg["device"] != "cuda" or cfg["smoke"] or cfg["envs"] != 4 or manifest["torch_version"] != torch.__version__
            or (upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.115.0"
            or arch.digest(game / "sts2.dll") != manifest["game_sha256"]
            or arch.digest(upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll") != manifest["engine_sha256"]
            or arch.digest(vocab) != manifest["vocab_sha256"]
            or any(arch.digest(arch.ROOT / path) != sha for path, sha in manifest["code"].items())):
        raise ValueError("Runtime differs from local A3")
    os.environ.update(STS2_GAME_DIR=str(game), ALPHADEFECT_DOTNET=str(Path(shutil.which("dotnet") or "dotnet.exe")
                      .resolve(strict=True)), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    if os.name == "nt":
        tmp = local.RUNTIME / "tmp"
        tmp.mkdir(exist_ok=True)
        os.environ.update({key: str(tmp) for key in ("TMP", "TEMP", "TMPDIR")})
    sys.path[:0] = [str(upstream / "python"), str(upstream / "tools")]
    torch.set_num_threads(4)
    local.check_gpu()
    model, ck = load_entity(G2, "G2", local.OLD_VOCAB, G2_SHA)
    row = migrate(model, upstream.parent / "game-v0.114.0/engine/catalog/vocab.txt", vocab)
    args = SimpleNamespace(out=out, prefix=prefix, eval_count=count, envs=cfg["envs"], deadline=None,
                           engine_timeout=cfg["engine_timeout"], combat_stride=cfg["combat_stride"],
                           student_device=cfg["device"], upstream=upstream)
    if set(evaluation_seeds(args)).intersection(ck["train_seeds"] + ck["validation_seeds"]):
        raise ValueError("G2 source seed overlap")
    plan = dict(game="v0.115.0", g2_sha256=G2_SHA, zeroed_id=row, vocab_sha256=manifest["vocab_sha256"],
                source_manifest=arch.digest(SOURCE / "manifest.json"), driver=arch.digest(Path(__file__)),
                protocol=arch.digest(upstream / "python/sts2env/protocol.py"), eval_prefix=prefix+"E",
                count=count, envs=args.envs, device=args.student_device, policy="greedy")
    return args, model, ck, plan


def bind(out, plan):
    path = out / "manifest.json"
    if path.exists():
        if arch.read(path) != plan:
            raise ValueError("Run manifest differs. Preserve this run and use a separate directory.")
    elif any(p.name != ".training.lock" for p in out.iterdir()):
        raise ValueError("Unidentified existing output")
    else:
        arch.write_json(path, plan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with arch.run_lock(OUT):
        args, model, _, plan = prepare(OUT, "ARLT", 256)
        seeds = evaluation_seeds(args)
        source = arch.read(SOURCE / "summary.json")
        a3 = [r for i in range(0, args.eval_count, args.envs)
              for r in arch.read(SOURCE / "eval-A3" / f"{i:06d}.json")["runs"]]
        stats, _ = summarize({"A3": a3}, seeds, [])
        if (source["status"] != "complete" or source["audit"] != "passed"
                or source["training"]["checkpoint_sha256"] != arch.digest(SOURCE / "A3.pt")
                or stats["A3"] != source["evaluation"]["A3"]):
            raise ValueError("A3 holdout mismatch")
        plan.update(a3_sha256=arch.digest(SOURCE / "A3.pt"),
                    a3_rows=hashlib.sha256(json.dumps(a3, sort_keys=True).encode()).hexdigest())
        bind(OUT, plan)
        try:
            g2 = arch.evaluate_cohort(args, "G2", None, model.to(args.student_device).eval())
            arms, pairs = summarize({"A3": a3, "G2": g2}, seeds, [("A3", "G2")])
            result = dict(status="complete", plan=plan, evaluation=arms, comparisons=pairs)
            arch.write_json(OUT / "summary.json", result)
            arch.write_json(OUT / "progress.json", {"status": "complete"})
            print(json.dumps(result, indent=2))
        except BaseException as exc:
            path = OUT / "progress.json"
            state = arch.read(path) if path.exists() else {}
            arch.write_json(path, dict(state, status="paused" if isinstance(exc, KeyboardInterrupt) else "failed"))
            raise


if __name__ == "__main__":
    main()
