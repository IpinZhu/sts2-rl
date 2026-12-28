"""Controlled capacity ablation: train Unified-64x2 (387K) on the exact Unified-128x4 corpus & recipe.

Keeps corpus shards, 8-stratum minibatch sampling, RNG stream, optimizer, LR schedule,
and 16,384 update budget byte-for-byte identical to `train_unified_student.py`, changing
only `(width=64, layers=2)` to isolate network capacity from data & training recipe.
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import confirm_unified_student as confirm
from scripts import train_unified_student as unified
from sts2_rl.corpus import collate_labeled, iter_microbatches
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    TEACHER_SHA,
    bind_manifest,
    canonical_sha256,
    file_sha256,
    load_entity_checkpoint,
    load_frozen_three_boss_baseline,
    managed_run,
    read_json,
    save_entity_checkpoint,
    save_pt,
    setup_v115_runtime,
    write_json,
    write_progress,
)


OUT = unified.OUT.parent / "ablation-64x2"
MODEL_PATH = OUT / "Unified-64x2.pt"
LATEST_PATH = OUT / "latest.pt"

CFG = dict(
    unified.CFG,
    arm="Unified64x2",
    width=64,
    layers=2,
)


def lr_at_step(step: int) -> float:
    warmup = CFG["warmup_updates"]
    total = CFG["updates"]
    if step < warmup:
        return CFG["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return CFG["min_lr"] + (CFG["lr"] - CFG["min_lr"]) * cosine


def fit_ablation(train, valid, baseline_models, model_128, recipe: dict, device: str) -> dict:
    torch.manual_seed(CFG["rng"])
    model = EntityStudent(CFG["architecture"], width=CFG["width"], layers=CFG["layers"]).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[ablation model] {CFG['arm']}: width={CFG['width']}, layers={CFG['layers']}, params={param_count:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    start_step = 0
    history = []

    if LATEST_PATH.exists():
        ck = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        if ck["plan_sha256"] != canonical_sha256(recipe):
            raise ValueError("Ablation training recipe changed")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["updates"])
        history = list(ck.get("history", []))
        print(f"[resume] Resuming from step {start_step}/{CFG['updates']}", flush=True)

    base_val = unified.evaluate_validation(valid, baseline_models=baseline_models, device=device)
    ref128_val = unified.evaluate_validation(valid, single_model=model_128, device=device)
    print(
        f"[refs] base4 macro KL={base_val['_macro']['teacher_kl']:.4f} top1={base_val['_macro']['top1']:.4f} | "
        f"128x4 macro KL={ref128_val['_macro']['teacher_kl']:.4f} top1={ref128_val['_macro']['top1']:.4f}",
        flush=True,
    )

    t0 = monotonic()
    ema_loss = None
    write_progress(OUT, "train", start_step, CFG["updates"])
    model.train()
    for step in range(start_step, CFG["updates"]):
        cur_lr = lr_at_step(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        rng = np.random.default_rng(CFG["rng"] + step)
        batch = train.sample_batch(rng, unified.STRATA_QUOTA)
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for mb in iter_microbatches(batch, max_items=64):
            inputs, targets = collate_labeled(mb, device)
            logp = F.log_softmax(model(*inputs), dim=-1).masked_fill(~inputs[-1], 0.0)
            loss_part = -(targets * logp).sum() / len(batch)
            if not torch.isfinite(loss_part):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss_part.backward()
            total_loss += loss_part.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"], error_if_nonfinite=True)
        opt.step()

        loss_val = float(total_loss.item())
        ema_loss = loss_val if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_val
        n = step + 1
        if n % 512 == 0 or n == CFG["updates"]:
            elapsed = monotonic() - t0
            rate = (n - start_step) / max(elapsed, 1e-6)
            eta_min = (CFG["updates"] - n) / max(rate, 1e-6) / 60.0
            print(
                f"[ablation 64x2] {n:>5}/{CFG['updates']} lr={cur_lr:.2e} ce={loss_val:.4f} ema={ema_loss:.4f} ({rate:.1f} step/s, ETA {eta_min:.1f}m)",
                flush=True,
            )
        if n % CFG["eval_every"] == 0 or n == CFG["updates"]:
            val_metrics = unified.evaluate_validation(valid, single_model=model, device=device)
            model.train()
            history.append(dict(step=n, lr=cur_lr, ema_ce=ema_loss, validation=val_metrics))
            print(
                f"[val @{n}] 64x2 macro CE={val_metrics['_macro']['ce']:.4f} KL={val_metrics['_macro']['teacher_kl']:.4f} top1={val_metrics['_macro']['top1']:.4f} "
                f"(base {base_val['_macro']['teacher_kl']:.4f}, 128x4 {ref128_val['_macro']['teacher_kl']:.4f})",
                flush=True,
            )
            for k, v in val_metrics.items():
                if k != "_macro":
                    b, r = base_val[k], ref128_val[k]
                    print(
                        f"  {k:<24} KL={v['teacher_kl']:.4f} (base {b['teacher_kl']:.4f}, 128x4 {r['teacher_kl']:.4f}) "
                        f"top1={v['top1']:.4f} (base {b['top1']:.4f}, 128x4 {r['top1']:.4f})",
                        flush=True,
                    )
        if n % CFG["save_every"] == 0 or n == CFG["updates"]:
            save_pt(
                LATEST_PATH,
                dict(
                    plan_sha256=canonical_sha256(recipe),
                    updates=n,
                    state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer=opt.state_dict(),
                    history=history,
                ),
            )
            write_progress(OUT, "train", n, CFG["updates"])

    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Nonfinite final 64x2 parameters")

    model.eval()
    ckpt_sha = save_entity_checkpoint(
        MODEL_PATH,
        model,
        dict(
            arm=CFG["arm"],
            vocab_sha256=recipe["runtime"]["vocab_sha256"],
            teacher_sha256=TEACHER_SHA,
            plan_sha256=canonical_sha256(recipe),
            updates=CFG["updates"],
            train_seeds=sorted(train.seeds),
            validation_seeds=sorted(valid.seeds),
        ),
    )
    return dict(
        checkpoint_sha256=ckpt_sha,
        parameters=param_count,
        baseline_validation=base_val,
        unified_128x4_validation=ref128_val,
        final_validation=history[-1]["validation"],
        history=history,
    )


def main():
    args, runtime_info = setup_v115_runtime("cuda")
    baseline_models, baseline_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    model_128, _ = load_entity_checkpoint(
        unified.MODEL_PATH,
        expected_sha=confirm.FROZEN_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=unified.CFG["arm"],
    )
    model_128 = model_128.to(args.student_device)
    train, valid, data_stats = unified.load_all_corpora()
    ref_summary = read_json(unified.OUT / "summary.json")
    if data_stats["corpus_digest"] != ref_summary["plan"]["corpus_digest"]:
        raise ValueError("Corpus digest differs from frozen Unified-128x4 training run")

    recipe = dict(
        schema="unified-ablation-64x2-v1",
        runtime=runtime_info,
        cfg=CFG,
        strata_quota=unified.STRATA_QUOTA,
        teacher_sha256=TEACHER_SHA,
        baseline_weights=baseline_meta["weights"],
        ref_128x4_sha256=confirm.FROZEN_MODEL_SHA,
        corpus_digest=data_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        ref_trainer=file_sha256(Path(unified.__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(OUT):
        bind_manifest(OUT, recipe)
        if not (OUT / "summary.json").exists():
            result = fit_ablation(train, valid, baseline_models, model_128, recipe, args.student_device)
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
        print(
            f"[done 64x2] ckpt={summary['checkpoint_sha256'][:16]}... "
            f"KL={summary['final_validation']['_macro']['teacher_kl']:.4f} "
            f"(base {summary['baseline_validation']['_macro']['teacher_kl']:.4f}, "
            f"128x4 {summary['unified_128x4_validation']['_macro']['teacher_kl']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
