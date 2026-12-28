"""Train cross-ascension `Unified-A0A10-128x4` (1.53M) warm-started from frozen `Unified-128x4`.

Adapts the frozen A0 entity-attention policy to Ironclad Ascension 10 (Ascender's Bane,
tougher Act 1/2 elites & bosses, Act 3 Double Boss) while anchoring A0 retention using
12 balanced stratified minibatches (75% A10 / 25% A0). Designed to fit comfortably within
16 GB host RAM and 8–16 GB GPU VRAM on the remote Linux server.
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

from scripts import collect_a10_migration_corpus as col
from sts2_rl.corpus import (
    StratifiedCorpus,
    collate_labeled,
    iter_microbatches,
    verified_summary_shards,
)
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    TEACHER_SHA,
    UNIFIED_MODEL_PATH,
    UNIFIED_MODEL_SHA,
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


OUT = col.OUT_ROOT / "training"
MODEL_PATH = OUT / "Unified-A0A10-128x4.pt"
LATEST_PATH = OUT / "latest.pt"

CFG = dict(
    arm="UnifiedA0A10_128x4",
    architecture="attention",
    width=128,
    layers=4,
    updates=16384,
    batch_size=256,
    lr=2.5e-4,
    min_lr=1e-5,
    warmup_updates=512,
    weight_decay=1e-4,
    grad_clip=1.0,
    eval_every=4096,
    save_every=1024,
    rng=20270310,
)

# 192 A10 (75%) + 64 A0 anchor (25%) = 256 samples/step.
STRATA_QUOTA = {
    "a10_strategy_teacher": 24,
    "a10_strategy_student": 24,
    "a10_normal_teacher": 16,
    "a10_normal_student": 16,
    "a10_elite_act1_act2": 32,
    "a10_boss_act1": 24,
    "a10_boss_act2": 24,
    "a10_boss_act3": 32,
    "a0_strategy": 16,
    "a0_normal": 16,
    "a0_elite": 16,
    "a0_boss": 16,
}


def classify_sample(shard, idx: int, m: dict) -> str | None:
    """Map each Format-28 sample to one of 12 A10/A0 balanced training strata."""
    asc = int(m.get("ascension", 0))
    act = int(shard.headers[idx, 6]) + 1
    in_combat = bool(int(shard.headers[idx, 11]))
    room = int(round(float(shard.tok_feats[int(shard.tok_offsets[idx]), 14]))) if in_combat else 0
    is_teacher = m.get("source") == "teacher"

    if asc >= 10:
        if not in_combat:
            return "a10_strategy_teacher" if is_teacher else "a10_strategy_student"
        if room == 3:
            return f"a10_boss_act{act}" if act in (1, 2, 3) else None
        if room == 2 and act in (1, 2):
            return "a10_elite_act1_act2"
        return "a10_normal_teacher" if is_teacher else "a10_normal_student"

    # A0 retention anchor strata
    if not in_combat:
        return "a0_strategy"
    if room == 3:
        return "a0_boss"
    if room == 2:
        return "a0_elite"
    return "a0_normal"


def load_corpora(corpus_root: Path, *, smoke: bool = False) -> tuple[StratifiedCorpus, StratifiedCorpus, dict]:
    train = StratifiedCorpus()
    valid = StratifiedCorpus()
    source_counts = {}

    a10_tr, a10_va = set(col.A10_TRAIN_SEEDS), set(col.A10_VALID_SEEDS)
    a0_tr, a0_va = set(col.A0_TRAIN_SEEDS), set(col.A0_VALID_SEEDS)
    parts = ["a10_part0", "a0_part0"] if smoke else list(col.PARTS)

    for part in parts:
        asc, _ = col.PARTS[part]
        tr_ids = a10_tr if asc >= 10 else a0_tr
        va_ids = a10_va if asc >= 10 else a0_va
        c_tr, c_va = Counter(), Counter()
        for path in verified_summary_shards(corpus_root / part):
            blob = torch.load(path, map_location="cpu", weights_only=True)
            tag = f"{part}/{path.name}"
            if smoke:
                # Smoke shards only contain a few train seeds; reuse first 2 as train and rest as valid
                seeds_in_shard = sorted({m["seed"] for m in blob["corpus"]["meta"]})
                mid = max(1, len(seeds_in_shard) // 2)
                s_tr = set(seeds_in_shard[:mid])
                s_va = set(seeds_in_shard[mid:]) or s_tr
                c_tr.update(train.add_shard(tag, path, blob=blob, classifier=classify_sample, allowed_seeds=s_tr))
                c_va.update(valid.add_shard(tag, path, blob=blob, classifier=classify_sample, allowed_seeds=s_va))
            else:
                c_tr.update(train.add_shard(tag, path, blob=blob, classifier=classify_sample, allowed_seeds=tr_ids))
                c_va.update(valid.add_shard(tag, path, blob=blob, classifier=classify_sample, allowed_seeds=va_ids))
            del blob
        source_counts[f"{part}_train"] = dict(c_tr)
        source_counts[f"{part}_valid"] = dict(c_va)

    if not smoke:
        assert_disjoint_seeds(
            train.seeds,
            valid.seeds,
            col.A10_EVAL_SEEDS,
            col.A0_EVAL_SEEDS,
        )
        missing_tr = set(STRATA_QUOTA) - set(train.strata)
        missing_va = set(STRATA_QUOTA) - set(valid.strata)
        if missing_tr or missing_va:
            raise ValueError(f"Missing strata: train={missing_tr}, valid={missing_va}")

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
def evaluate_validation(
    valid: StratifiedCorpus,
    model: EntityStudent,
    device: str,
    *,
    strata_keys: list[str],
    max_per_stratum: int = 4096,
) -> dict:
    model.eval()
    results = {}
    for stratum in sorted(strata_keys):
        pool = valid.strata.get(stratum)
        if not pool:
            continue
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
        vals = [results[k] for k in keys if k in results]
        if not vals:
            return dict(ce=0.0, teacher_kl=0.0, top1=0.0)
        return dict(
            ce=float(np.mean([v["ce"] for v in vals])),
            teacher_kl=float(np.mean([v["teacher_kl"] for v in vals])),
            top1=float(np.mean([v["top1"] for v in vals])),
        )

    all_keys = list(results.keys())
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


def fit_migration(
    train: StratifiedCorpus,
    valid: StratifiedCorpus,
    init_model: EntityStudent,
    recipe: dict,
    device: str,
    *,
    out_dir: Path,
    model_path: Path,
    cfg: dict,
    quota: dict[str, int],
) -> dict:
    torch.manual_seed(cfg["rng"])
    model = EntityStudent(cfg["architecture"], width=cfg["width"], layers=cfg["layers"]).to(device)
    model.load_state_dict(init_model.state_dict(), strict=True)
    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"[model] {cfg['arm']} (warm-start from Unified-128x4): width={cfg['width']}, layers={cfg['layers']}, params={param_count:,}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    start_step = 0
    history = []
    latest_path = out_dir / "latest.pt"

    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=True)
        if ck["plan_sha256"] != canonical_sha256(recipe):
            raise ValueError("Training recipe changed; preserve old directory and use a new output path")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["updates"])
        history = list(ck.get("history", []))
        print(f"[resume] Resuming from step {start_step}/{cfg['updates']}", flush=True)

    strata_keys = sorted(quota.keys())
    base_val = evaluate_validation(valid, init_model, device, strata_keys=strata_keys)
    print(
        f"[init Unified-128x4 val] A10 KL={base_val['_macro_a10']['teacher_kl']:.4f} top1={base_val['_macro_a10']['top1']:.4f} "
        f"| A0 KL={base_val['_macro_a0']['teacher_kl']:.4f} top1={base_val['_macro_a0']['top1']:.4f}",
        flush=True,
    )

    t0 = monotonic()
    ema_loss = None
    write_progress(out_dir, "train", start_step, cfg["updates"])
    model.train()
    for step in range(start_step, cfg["updates"]):
        cur_lr = lr_at_step(step, cfg)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        rng = np.random.default_rng(cfg["rng"] + step)
        batch = train.sample_batch(rng, quota)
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
        opt.step()

        loss_val = float(total_loss.item())
        ema_loss = loss_val if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_val
        n = step + 1
        if n % 256 == 0 or n == cfg["updates"]:
            elapsed = monotonic() - t0
            rate = (n - start_step) / max(elapsed, 1e-6)
            eta_min = (cfg["updates"] - n) / max(rate, 1e-6) / 60.0
            print(
                f"[train] {n:>5}/{cfg['updates']} lr={cur_lr:.2e} ce={loss_val:.4f} ema={ema_loss:.4f} "
                f"({rate:.1f} step/s, ETA {eta_min:.1f}m)",
                flush=True,
            )
        if n % cfg["eval_every"] == 0 or n == cfg["updates"]:
            val_metrics = evaluate_validation(valid, model, device, strata_keys=strata_keys)
            model.train()
            history.append(dict(step=n, lr=cur_lr, ema_ce=ema_loss, validation=val_metrics))
            print(
                f"[val @{n}] A10 KL={val_metrics['_macro_a10']['teacher_kl']:.4f} "
                f"(init {base_val['_macro_a10']['teacher_kl']:.4f}) top1={val_metrics['_macro_a10']['top1']:.4f} | "
                f"A0 KL={val_metrics['_macro_a0']['teacher_kl']:.4f} "
                f"(init {base_val['_macro_a0']['teacher_kl']:.4f}) top1={val_metrics['_macro_a0']['top1']:.4f}",
                flush=True,
            )
            for k in strata_keys:
                if k in val_metrics and k in base_val:
                    v, b = val_metrics[k], base_val[k]
                    print(
                        f"  {k:<22} KL={v['teacher_kl']:.4f} (init {b['teacher_kl']:.4f}) "
                        f"top1={v['top1']:.4f} (init {b['top1']:.4f})",
                        flush=True,
                    )
        if n % cfg["save_every"] == 0 or n == cfg["updates"]:
            save_pt(
                latest_path,
                dict(
                    plan_sha256=canonical_sha256(recipe),
                    updates=n,
                    state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer=opt.state_dict(),
                    history=history,
                ),
            )
            write_progress(out_dir, "train", n, cfg["updates"])

    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Nonfinite final model parameters")

    model.eval()
    final_val = history[-1]["validation"]
    ckpt_sha = save_entity_checkpoint(
        model_path,
        model,
        dict(
            arm=cfg["arm"],
            vocab_sha256=recipe["runtime"]["vocab_sha256"],
            teacher_sha256=TEACHER_SHA,
            init_student_sha256=UNIFIED_MODEL_SHA,
            plan_sha256=canonical_sha256(recipe),
            updates=cfg["updates"],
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
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Quick 8-step smoke test on smoke corpus")
    opt = parser.parse_args()

    cfg = dict(CFG)
    if opt.smoke:
        cfg.update(updates=8, warmup_updates=2, eval_every=4, save_every=4, batch_size=32)
    else:
        cfg["updates"] = int(opt.updates)

    corpus_root = (col.OUT_ROOT / "smoke/corpus") if opt.smoke else col.CORPUS_ROOT
    out_dir = (col.OUT_ROOT / "smoke/training") if opt.smoke else OUT
    model_path = out_dir / "Unified-A0A10-128x4.pt"

    args, runtime_info = setup_v115_runtime(
        opt.device,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    init_model, _ = load_entity_checkpoint(
        UNIFIED_MODEL_PATH,
        expected_sha=UNIFIED_MODEL_SHA,
        vocab_sha=runtime_info["vocab_sha256"],
        expected_arm="Unified128x4",
    )
    init_model = init_model.to(args.student_device)
    train, valid, data_stats = load_corpora(corpus_root, smoke=opt.smoke)
    print("[corpus] train:", data_stats["train"], flush=True)
    print("[corpus] valid:", data_stats["validation"], flush=True)

    quota = {k: (2 if opt.smoke else v) for k, v in STRATA_QUOTA.items() if k in train.strata}
    if not opt.smoke and set(quota) != set(STRATA_QUOTA):
        raise ValueError(f"Missing required strata: {set(STRATA_QUOTA) - set(quota)}")

    recipe = dict(
        schema="a10-unified-train-v1",
        smoke=bool(opt.smoke),
        runtime=runtime_info,
        cfg=cfg,
        strata_quota=quota,
        teacher_sha256=TEACHER_SHA,
        init_student_sha256=UNIFIED_MODEL_SHA,
        corpus_digest=data_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(out_dir):
        bind_manifest(out_dir, recipe)
        if not (out_dir / "summary.json").exists():
            result = fit_migration(
                train,
                valid,
                init_model,
                recipe,
                args.student_device,
                out_dir=out_dir,
                model_path=model_path,
                cfg=cfg,
                quota=quota,
            )
            write_json(
                out_dir / "summary.json",
                dict(status="complete", plan=recipe, dataset=data_stats, **result),
            )
        summary = read_json(out_dir / "summary.json")
        load_entity_checkpoint(
            model_path,
            expected_sha=summary["checkpoint_sha256"],
            vocab_sha=runtime_info["vocab_sha256"],
            expected_arm=cfg["arm"],
        )
        write_progress(out_dir, "complete", cfg["updates"], cfg["updates"], status="complete")
        print(
            f"[done] Unified-A0A10-128x4 sha={summary['checkpoint_sha256'][:16]}... "
            f"A10 KL {summary['init_validation']['_macro_a10']['teacher_kl']:.4f} -> "
            f"{summary['final_validation']['_macro_a10']['teacher_kl']:.4f} | "
            f"A0 KL {summary['init_validation']['_macro_a0']['teacher_kl']:.4f} -> "
            f"{summary['final_validation']['_macro_a0']['teacher_kl']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
