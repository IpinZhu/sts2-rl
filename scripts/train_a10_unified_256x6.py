"""Train scaled `Unified-A0A10-256x6` (6.58M params) on the exact R2 1.78M A0+A10 corpus.

Pure controlled capacity-scaling experiment against `Unified-A0A10-R2-128x4` (1.53M):
  - Reuses the exact same 1,782,034 training / 225,784 validation soft labels
    (`corpus_digest = 842034c5...`) and 12 balanced strata (no new teacher calls).
  - Scales `EntityStudent` from `width=128, layers=4` (1.53M) to `width=256, layers=6`
    (6,580,737 params, native checkpoint schema compatible with evaluators & Steam Mod).
  - Uses `bf16` autocast for matmuls/attention with exact FP32 log-softmax & KL loss
    so training finishes in ~30-40 min on local RX 7900 XT (20 GB VRAM).
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_a10_unified_r2 as r2_train
from sts2_rl.corpus import StratifiedCorpus, collate_labeled, iter_microbatches
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    RUNS,
    TEACHER_SHA,
    bind_manifest,
    canonical_sha256,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_entity_checkpoint,
    save_pt,
    setup_v115_runtime,
    write_json,
    write_progress,
)


OUT_ROOT = RUNS / "local-a10-unified-256x6-v1"
OUT = OUT_ROOT / "training"
MODEL_PATH = OUT / "Unified-A0A10-256x6.pt"
BEST_PATH = OUT / "Unified-A0A10-256x6-best.pt"
LATEST_PATH = OUT / "latest.pt"

R2_MODEL_PATH = RUNS / "local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
R2_MODEL_SHA = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"

# Strictly disjoint blind evaluation namespaces for 256x6 vs R2.
A10_EVAL_SEEDS_256 = [f"LZXE{i:06X}" for i in range(1024)]
A0_EVAL_SEEDS_256 = [f"LZXC{i:06X}" for i in range(1024)]

CFG = dict(
    arm="UnifiedA0A10_256x6",
    architecture="attention",
    width=256,
    layers=6,
    updates=32768,
    batch_size=256,
    lr=3.0e-4,
    min_lr=1.0e-5,
    warmup_updates=1024,
    weight_decay=2e-4,
    grad_clip=1.0,
    eval_every=4096,
    save_every=2048,
    bf16=True,
    rng=20261231,
)

STRATA_QUOTA = dict(r2_train.STRATA_QUOTA)


def fit_256x6(
    train: StratifiedCorpus,
    valid: StratifiedCorpus,
    r2_ref_val: dict,
    recipe: dict,
    device: str,
) -> dict:
    torch.manual_seed(CFG["rng"])
    model = EntityStudent(CFG["architecture"], width=CFG["width"], layers=CFG["layers"]).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    use_bf16 = bool(CFG["bf16"] and device == "cuda")
    print(
        f"[model] {CFG['arm']} (from scratch, exact R2 1.78M corpus): "
        f"params={param_count:,} bf16={use_bf16}",
        flush=True,
    )
    print(
        f"[ref R2 128x4 val] A10 KL={r2_ref_val['_macro_a10']['teacher_kl']:.4f} "
        f"top1={r2_ref_val['_macro_a10']['top1']:.4f} | "
        f"boss3 KL={r2_ref_val['a10_boss_act3']['teacher_kl']:.4f} "
        f"(top1={r2_ref_val['a10_boss_act3']['top1']:.4f}) | "
        f"A0 KL={r2_ref_val['_macro_a0']['teacher_kl']:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    start_step = 0
    history = []
    best_a10_kl = float("inf")
    best_step = 0

    if LATEST_PATH.exists():
        ck = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        if ck["plan_sha256"] != canonical_sha256(recipe):
            raise ValueError("Training recipe changed; preserve old directory and use a new output path")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["updates"])
        history = list(ck.get("history", []))
        best_a10_kl = float(ck.get("best_a10_kl", float("inf")))
        best_step = int(ck.get("best_step", 0))
        print(
            f"[resume] Resuming 256x6 training from step {start_step}/{CFG['updates']} "
            f"(best A10 KL={best_a10_kl:.4f} @ step {best_step})",
            flush=True,
        )

    t0 = monotonic()
    ema_loss = None
    write_progress(OUT, "train", start_step, CFG["updates"])
    model.train()

    for step in range(start_step, CFG["updates"]):
        cur_lr = r2_train.lr_at_step(step, CFG)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        rng = np.random.default_rng(CFG["rng"] + step)
        batch = train.sample_batch(rng, STRATA_QUOTA)
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)

        for mb in iter_microbatches(batch, max_items=64):
            inputs, targets = collate_labeled(mb, device)
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                logits = model(*inputs)
            # Exact FP32 log-softmax and soft-label CE loss.
            logp = F.log_softmax(logits.float(), dim=-1).masked_fill(~inputs[-1], 0.0)
            loss_part = -(targets.float() * logp).sum() / len(batch)
            if not torch.isfinite(loss_part):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss_part.backward()
            total_loss += loss_part.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"], error_if_nonfinite=True)
        opt.step()

        loss_val = float(total_loss.item())
        ema_loss = loss_val if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_val
        n = step + 1
        if n % 256 == 0 or n == CFG["updates"]:
            elapsed = monotonic() - t0
            rate = (n - start_step) / max(elapsed, 1e-6)
            eta_min = (CFG["updates"] - n) / max(rate, 1e-6) / 60.0
            print(
                f"[train 256x6] {n:>5}/{CFG['updates']} lr={cur_lr:.2e} ce={loss_val:.4f} "
                f"ema={ema_loss:.4f} ({rate:.1f} step/s, ETA {eta_min:.1f}m)",
                flush=True,
            )

        if n % CFG["eval_every"] == 0 or n == CFG["updates"]:
            val_metrics = r2_train.evaluate_validation(valid, model, device)
            model.train()
            a10_kl = float(val_metrics["_macro_a10"]["teacher_kl"])
            b3_kl = float(val_metrics["a10_boss_act3"]["teacher_kl"])
            a0_kl = float(val_metrics["_macro_a0"]["teacher_kl"])
            is_best = a10_kl < best_a10_kl
            if is_best:
                best_a10_kl = a10_kl
                best_step = n
                save_entity_checkpoint(
                    BEST_PATH,
                    model,
                    dict(
                        arm=CFG["arm"],
                        vocab_sha256=recipe["runtime"]["vocab_sha256"],
                        teacher_sha256=TEACHER_SHA,
                        reference_r2_sha256=R2_MODEL_SHA,
                        plan_sha256=canonical_sha256(recipe),
                        updates=n,
                        train_seeds=sorted(train.seeds),
                        validation_seeds=sorted(valid.seeds),
                    ),
                )
            history.append(dict(step=n, lr=cur_lr, ema_ce=ema_loss, is_best=is_best, validation=val_metrics))
            mark = " *NEW BEST*" if is_best else ""
            print(
                f"[val 256x6 @{n:>5}] A10 KL={a10_kl:.4f} (R2 {r2_ref_val['_macro_a10']['teacher_kl']:.4f}) "
                f"top1={val_metrics['_macro_a10']['top1']:.4f} | "
                f"boss3 KL={b3_kl:.4f} (R2 {r2_ref_val['a10_boss_act3']['teacher_kl']:.4f}, "
                f"top1={val_metrics['a10_boss_act3']['top1']:.4f}) | "
                f"A0 KL={a0_kl:.4f} (R2 {r2_ref_val['_macro_a0']['teacher_kl']:.4f}){mark}",
                flush=True,
            )

        if n % CFG["save_every"] == 0 or n == CFG["updates"]:
            save_pt(
                LATEST_PATH,
                dict(
                    plan_sha256=canonical_sha256(recipe),
                    updates=n,
                    best_a10_kl=best_a10_kl,
                    best_step=best_step,
                    state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer=opt.state_dict(),
                    history=history,
                ),
            )
            write_progress(OUT, "train", n, CFG["updates"])

    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Nonfinite final 256x6 parameters")

    model.eval()
    final_val = history[-1]["validation"]
    ckpt_sha = save_entity_checkpoint(
        MODEL_PATH,
        model,
        dict(
            arm=CFG["arm"],
            vocab_sha256=recipe["runtime"]["vocab_sha256"],
            teacher_sha256=TEACHER_SHA,
            reference_r2_sha256=R2_MODEL_SHA,
            plan_sha256=canonical_sha256(recipe),
            updates=CFG["updates"],
            train_seeds=sorted(train.seeds),
            validation_seeds=sorted(valid.seeds),
        ),
    )
    best_sha = file_sha256(BEST_PATH) if BEST_PATH.exists() else ckpt_sha
    return dict(
        checkpoint_sha256=ckpt_sha,
        best_checkpoint_sha256=best_sha,
        best_step=best_step,
        best_a10_kl=best_a10_kl,
        parameters=param_count,
        reference_r2_validation=r2_ref_val,
        final_validation=final_val,
        history=history,
    )


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--updates", type=int, default=CFG["updates"])
    p.add_argument("--lr", type=float, default=CFG["lr"])
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli = p.parse_args()
    CFG["updates"] = int(cli.updates)
    CFG["lr"] = float(cli.lr)
    CFG["bf16"] = not bool(cli.no_bf16)

    args, runtime_info = setup_v115_runtime(cli.device)
    r2_model, _ = load_entity_checkpoint(
        R2_MODEL_PATH,
        expected_sha=R2_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm="UnifiedA0A10_R2_128x4",
    )
    r2_model = r2_model.to(args.student_device)
    train, valid, data_stats = r2_train.load_r2_corpora()
    print("[corpus 256x6] train:", data_stats["train"], flush=True)
    print("[corpus 256x6] valid:", data_stats["validation"], flush=True)

    r2_ref_val = r2_train.evaluate_validation(valid, r2_model, args.student_device)
    del r2_model
    if cli.device == "cuda":
        torch.cuda.empty_cache()

    recipe = dict(
        schema="a10-unified-256x6-train-v1",
        runtime=runtime_info,
        cfg=CFG,
        strata_quota=STRATA_QUOTA,
        teacher_sha256=TEACHER_SHA,
        reference_r2_sha256=R2_MODEL_SHA,
        corpus_digest=data_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(OUT):
        bind_manifest(OUT, recipe)
        if not (OUT / "summary.json").exists():
            result = fit_256x6(train, valid, r2_ref_val, recipe, args.student_device)
            write_json(
                OUT / "summary.json",
                dict(status="complete", plan=recipe, dataset=data_stats, **result),
            )
        summary = read_json(OUT / "summary.json")
        load_entity_checkpoint(
            MODEL_PATH,
            expected_sha=summary["checkpoint_sha256"],
            vocab_sha=runtime_info["vocab_sha256"],
            expected_arm=CFG["arm"],
        )
        write_progress(OUT, "complete", CFG["updates"], CFG["updates"], status="complete")
        fv = summary["final_validation"]
        rv = summary["reference_r2_validation"]
        print(
            f"[done 256x6] sha={summary['checkpoint_sha256'][:16]}... "
            f"A10 KL {rv['_macro_a10']['teacher_kl']:.4f} (R2) -> {fv['_macro_a10']['teacher_kl']:.4f} | "
            f"boss3 KL {rv['a10_boss_act3']['teacher_kl']:.4f} (R2) -> {fv['a10_boss_act3']['teacher_kl']:.4f} | "
            f"A0 KL {rv['_macro_a0']['teacher_kl']:.4f} (R2) -> {fv['_macro_a0']['teacher_kl']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
