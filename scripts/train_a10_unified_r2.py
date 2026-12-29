"""Train Round-2 `Unified-A0A10-R2-128x4` (1.53M) warm-started from `Unified-A0A10-128x4`.

Combines:
  - Fresh 1,024+128 seed A10 Round-2 on-policy DAgger + Teacher corpus (`LZNT`/`LZNV`)
  - Verified local A0 whole-game + specialist corpora (`local-unified-v115-v1/corpus`,
    A3 teacher, Act 1/2/3 Boss & Elite specialists) as a rich A0 retention anchor
under 12 balanced strata tilted sharply toward the Round-1 bottleneck (Act 3 Double Boss:
48/256 samples per step).
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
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

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import collect_unified_whole_game as a0_whole
from scripts import train_unified_student as a0_train
from sts2_rl.corpus import (
    StratifiedCorpus,
    collate_labeled,
    iter_microbatches,
    verified_summary_shards,
)
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    TEACHER_SHA,
    assert_disjoint_seeds,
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


OUT = r2_col.OUT_ROOT / "training"
MODEL_PATH = OUT / "Unified-A0A10-R2-128x4.pt"
LATEST_PATH = OUT / "latest.pt"

CFG = dict(
    arm="UnifiedA0A10_R2_128x4",
    architecture="attention",
    width=128,
    layers=4,
    updates=20480,
    batch_size=256,
    lr=1.5e-4,
    min_lr=8e-6,
    warmup_updates=512,
    weight_decay=1e-4,
    grad_clip=1.0,
    eval_every=4096,
    save_every=1024,
    rng=20270420,
)

# 192 A10 (75%, tilted toward Act 3 Double Boss & on-policy R1 student states) + 64 A0 anchor (25%).
STRATA_QUOTA = {
    "a10_boss_act3": 48,
    "a10_boss_act2": 24,
    "a10_boss_act1": 24,
    "a10_elite_act1_act2": 28,
    "a10_strategy_student": 24,
    "a10_strategy_teacher": 16,
    "a10_normal_student": 16,
    "a10_normal_teacher": 12,
    "a0_strategy": 16,
    "a0_normal": 16,
    "a0_elite": 16,
    "a0_boss": 16,
}


def classify_a10_r2(shard, idx: int, m: dict) -> str | None:
    act = int(shard.headers[idx, 6]) + 1
    in_combat = bool(int(shard.headers[idx, 11]))
    room = int(round(float(shard.tok_feats[int(shard.tok_offsets[idx]), 14]))) if in_combat else 0
    is_teacher = m.get("source") == "teacher"
    if not in_combat:
        return "a10_strategy_teacher" if is_teacher else "a10_strategy_student"
    if room == 3:
        return f"a10_boss_act{act}" if act in (1, 2, 3) else None
    if room == 2 and act in (1, 2):
        return "a10_elite_act1_act2"
    return "a10_normal_teacher" if is_teacher else "a10_normal_student"


def classify_a0_anchor(shard, idx: int, m: dict) -> str | None:
    in_combat = bool(int(shard.headers[idx, 11]))
    room = int(round(float(shard.tok_feats[int(shard.tok_offsets[idx]), 14]))) if in_combat else 0
    if not in_combat:
        return "a0_strategy"
    if room == 3:
        return "a0_boss"
    if room == 2:
        return "a0_elite"
    return "a0_normal"


def load_r2_corpora() -> tuple[StratifiedCorpus, StratifiedCorpus, dict]:
    train = StratifiedCorpus()
    valid = StratifiedCorpus()
    source_counts = {}

    # 1. Fresh Round-2 A10 DAgger + Teacher corpus (1,024 train + 128 valid seeds).
    a10_tr = set(r2_col.A10_TRAIN_SEEDS)
    a10_va = set(r2_col.A10_VALID_SEEDS)
    c_r2_tr, c_r2_va = Counter(), Counter()
    for part in r2_col.PARTS:
        for path in verified_summary_shards(r2_col.CORPUS_ROOT / part):
            blob = torch.load(path, map_location="cpu", weights_only=True)
            tag = f"a10_r2/{part}/{path.name}"
            c_r2_tr.update(train.add_shard(tag, path, blob=blob, classifier=classify_a10_r2, allowed_seeds=a10_tr))
            c_r2_va.update(valid.add_shard(tag, path, blob=blob, classifier=classify_a10_r2, allowed_seeds=a10_va))
            del blob
    source_counts["a10_r2_train"] = dict(c_r2_tr)
    source_counts["a10_r2_valid"] = dict(c_r2_va)

    # 2. Rich local A0 whole-game corpus (512 train + 64 valid seeds, Teacher + 3-Boss baseline).
    a0_tr = set(a0_whole.TRAIN_SEEDS)
    a0_va = set(a0_whole.VALID_SEEDS)
    c_a0_tr, c_a0_va = Counter(), Counter()
    for part in a0_whole.PARTS:
        for path in verified_summary_shards(a0_whole.CORPUS_ROOT / part):
            blob = torch.load(path, map_location="cpu", weights_only=True)
            tag = f"a0_whole/{part}/{path.name}"
            c_a0_tr.update(train.add_shard(tag, path, blob=blob, classifier=classify_a0_anchor, allowed_seeds=a0_tr))
            c_a0_va.update(valid.add_shard(tag, path, blob=blob, classifier=classify_a0_anchor, allowed_seeds=a0_va))
            del blob
    source_counts["a0_whole_train"] = dict(c_a0_tr)
    source_counts["a0_whole_valid"] = dict(c_a0_va)

    # 3. Verified local A0 Act 1/2/3 Boss + Elite specialist shards (preserving original train/val splits).
    specialist_specs = [
        ("act1_boss", "a0_boss", [f"LZFT{i:06X}" for i in range(2048)], [f"LZFV{i:06X}" for i in range(256)]),
        ("act2_boss", "a0_boss", [f"LZDT{i:06X}" for i in range(2048)], [f"LZDV{i:06X}" for i in range(256)]),
        ("act3_boss", "a0_boss", [f"LZBT{i:06X}" for i in range(2048)], [f"LZBV{i:06X}" for i in range(256)]),
        ("elite", "a0_elite", [f"LZJT{i:06X}" for i in range(1024)], [f"LZJV{i:06X}" for i in range(128)]),
    ]
    for name, stratum, tr_seeds, va_seeds in specialist_specs:
        tr_set, va_set = set(tr_seeds), set(va_seeds)
        c_tr, c_va = Counter(), Counter()
        for part in ("data0", "data1"):
            for path in verified_summary_shards(a0_train.ARCHIVE_DIRS[name] / part):
                blob = torch.load(path, map_location="cpu", weights_only=True)
                tag = f"a0_{name}/{part}/{path.name}"
                c_tr.update(train.add_shard(tag, path, blob=blob, classifier=lambda sh, i, m, s=stratum: s, allowed_seeds=tr_set))
                c_va.update(valid.add_shard(tag, path, blob=blob, classifier=lambda sh, i, m, s=stratum: s, allowed_seeds=va_set))
                del blob
        source_counts[f"a0_{name}_train"] = dict(c_tr)
        source_counts[f"a0_{name}_valid"] = dict(c_va)

    assert_disjoint_seeds(
        train.seeds,
        valid.seeds,
        r2_col.A10_EVAL_SEEDS,
        r2_col.A0_EVAL_SEEDS,
    )
    if set(STRATA_QUOTA) - set(train.strata):
        raise ValueError(f"Missing train strata: {set(STRATA_QUOTA) - set(train.strata)}")
    if set(STRATA_QUOTA) - set(valid.strata):
        raise ValueError(f"Missing valid strata: {set(STRATA_QUOTA) - set(valid.strata)}")

    stats = dict(
        train=train.summary(),
        validation=valid.summary(),
        sources=source_counts,
        train_shard_count=len(train.shard_hashes),
        validation_shard_count=len(valid.shard_hashes),
        corpus_digest=canonical_sha256(dict(train=train.shard_hashes, valid=valid.shard_hashes)),
    )
    return train, valid, stats


@torch.inference_mode()
def evaluate_validation(valid: StratifiedCorpus, model: EntityStudent, device: str, *, max_per_stratum: int = 4096) -> dict:
    model.eval()
    results = {}
    for stratum in sorted(STRATA_QUOTA):
        pool = valid.strata[stratum]
        if len(pool) > max_per_stratum:
            step = len(pool) / max_per_stratum
            indices = [pool[int(i * step)] for i in range(max_per_stratum)]
        else:
            indices = list(pool)
        items = [(*valid.shards[si].get(ei), stratum) for si, ei in indices]
        items.sort(key=lambda x: len(x[0].tok_ints))
        tot = defaultdict(float)
        n_total = 0
        for mb in iter_microbatches(items, max_items=64):
            inputs, targets = collate_labeled(mb, device)
            logits = model(*inputs)
            logp = F.log_softmax(logits, dim=-1).masked_fill(~inputs[-1], 0.0)
            ce = -(targets * logp).sum(dim=-1)
            ent = -(targets * targets.clamp_min(1e-30).log()).sum(dim=-1)
            top1 = (logits.argmax(dim=-1) == targets.argmax(dim=-1)).float()
            tot["ce"] += float(ce.sum().item())
            tot["kl"] += float((ce - ent).sum().item())
            tot["top1"] += float(top1.sum().item())
            n_total += len(mb)
        results[stratum] = dict(
            n=n_total,
            ce=tot["ce"] / n_total,
            teacher_kl=tot["kl"] / n_total,
            top1=tot["top1"] / n_total,
        )

    def _macro(keys: list[str]) -> dict:
        vals = [results[k] for k in keys]
        return dict(
            ce=float(np.mean([v["ce"] for v in vals])),
            teacher_kl=float(np.mean([v["teacher_kl"] for v in vals])),
            top1=float(np.mean([v["top1"] for v in vals])),
        )

    all_keys = sorted(STRATA_QUOTA)
    results["_macro_a10"] = _macro([k for k in all_keys if k.startswith("a10_")])
    results["_macro_a0"] = _macro([k for k in all_keys if k.startswith("a0_")])
    results["_macro"] = _macro(all_keys)
    return results


def lr_at_step(step: int, cfg: dict) -> float:
    warmup = int(cfg["warmup_updates"])
    total = int(cfg["updates"])
    if step < warmup:
        return float(cfg["lr"]) * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(cfg["min_lr"]) + (float(cfg["lr"]) - float(cfg["min_lr"])) * cosine


def fit_r2(train: StratifiedCorpus, valid: StratifiedCorpus, init_model: EntityStudent, recipe: dict, device: str) -> dict:
    torch.manual_seed(CFG["rng"])
    model = EntityStudent(CFG["architecture"], width=CFG["width"], layers=CFG["layers"]).to(device)
    model.load_state_dict(init_model.state_dict(), strict=True)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[model] {CFG['arm']} (warm-start from R1 Unified-A0A10-128x4): params={param_count:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    start_step = 0
    history = []

    if LATEST_PATH.exists():
        ck = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        if ck["plan_sha256"] != canonical_sha256(recipe):
            raise ValueError("Training recipe changed; preserve old directory and use a new output path")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["updates"])
        history = list(ck.get("history", []))
        print(f"[resume] Resuming R2 training from step {start_step}/{CFG['updates']}", flush=True)

    base_val = evaluate_validation(valid, init_model, device)
    print(
        f"[init R1 val] A10 KL={base_val['_macro_a10']['teacher_kl']:.4f} top1={base_val['_macro_a10']['top1']:.4f} "
        f"| boss3 KL={base_val['a10_boss_act3']['teacher_kl']:.4f} | A0 KL={base_val['_macro_a0']['teacher_kl']:.4f}",
        flush=True,
    )

    t0 = monotonic()
    ema_loss = None
    write_progress(OUT, "train", start_step, CFG["updates"])
    model.train()
    for step in range(start_step, CFG["updates"]):
        cur_lr = lr_at_step(step, CFG)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        rng = np.random.default_rng(CFG["rng"] + step)
        batch = train.sample_batch(rng, STRATA_QUOTA)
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
        if n % 256 == 0 or n == CFG["updates"]:
            elapsed = monotonic() - t0
            rate = (n - start_step) / max(elapsed, 1e-6)
            eta_min = (CFG["updates"] - n) / max(rate, 1e-6) / 60.0
            print(
                f"[train R2] {n:>5}/{CFG['updates']} lr={cur_lr:.2e} ce={loss_val:.4f} ema={ema_loss:.4f} "
                f"({rate:.1f} step/s, ETA {eta_min:.1f}m)",
                flush=True,
            )
        if n % CFG["eval_every"] == 0 or n == CFG["updates"]:
            val_metrics = evaluate_validation(valid, model, device)
            model.train()
            history.append(dict(step=n, lr=cur_lr, ema_ce=ema_loss, validation=val_metrics))
            print(
                f"[val R2 @{n}] A10 KL={val_metrics['_macro_a10']['teacher_kl']:.4f} "
                f"(R1 {base_val['_macro_a10']['teacher_kl']:.4f}) top1={val_metrics['_macro_a10']['top1']:.4f} | "
                f"boss3 KL={val_metrics['a10_boss_act3']['teacher_kl']:.4f} "
                f"(R1 {base_val['a10_boss_act3']['teacher_kl']:.4f}) | "
                f"A0 KL={val_metrics['_macro_a0']['teacher_kl']:.4f} "
                f"(R1 {base_val['_macro_a0']['teacher_kl']:.4f})",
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
        raise RuntimeError("Nonfinite final R2 parameters")

    model.eval()
    final_val = history[-1]["validation"]
    ckpt_sha = save_entity_checkpoint(
        MODEL_PATH,
        model,
        dict(
            arm=CFG["arm"],
            vocab_sha256=recipe["runtime"]["vocab_sha256"],
            teacher_sha256=TEACHER_SHA,
            init_student_sha256=r2_col.R1_MODEL_SHA,
            plan_sha256=canonical_sha256(recipe),
            updates=CFG["updates"],
            train_seeds=sorted(train.seeds),
            validation_seeds=sorted(valid.seeds),
        ),
    )
    return dict(
        checkpoint_sha256=ckpt_sha,
        parameters=param_count,
        init_validation=base_val,
        final_validation=final_val,
        history=history,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=CFG["updates"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    opt = parser.parse_args()
    CFG["updates"] = int(opt.updates)

    args, runtime_info = setup_v115_runtime(opt.device)
    init_model, _ = load_entity_checkpoint(
        r2_col.R1_MODEL_PATH,
        expected_sha=r2_col.R1_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm=r2_col.R1_ARM,
    )
    init_model = init_model.to(args.student_device)
    train, valid, data_stats = load_r2_corpora()
    print("[corpus R2] train:", data_stats["train"], flush=True)
    print("[corpus R2] valid:", data_stats["validation"], flush=True)

    recipe = dict(
        schema="a10-unified-r2-train-v1",
        runtime=runtime_info,
        cfg=CFG,
        strata_quota=STRATA_QUOTA,
        teacher_sha256=TEACHER_SHA,
        init_student_sha256=r2_col.R1_MODEL_SHA,
        corpus_digest=data_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(OUT):
        bind_manifest(OUT, recipe)
        if not (OUT / "summary.json").exists():
            result = fit_r2(train, valid, init_model, recipe, args.student_device)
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
            f"[done R2] sha={summary['checkpoint_sha256'][:16]}... "
            f"A10 KL {summary['init_validation']['_macro_a10']['teacher_kl']:.4f} -> "
            f"{summary['final_validation']['_macro_a10']['teacher_kl']:.4f} | "
            f"boss3 KL {summary['init_validation']['a10_boss_act3']['teacher_kl']:.4f} -> "
            f"{summary['final_validation']['a10_boss_act3']['teacher_kl']:.4f} | "
            f"A0 KL {summary['init_validation']['_macro_a0']['teacher_kl']:.4f} -> "
            f"{summary['final_validation']['_macro_a0']['teacher_kl']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
