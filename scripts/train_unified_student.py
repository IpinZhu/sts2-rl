"""Train a single parameter-matched unified EntityStudent (width=128, layers=4, 1.53M).

Combines verified v0.115.0 whole-game strategy/combat corpora with existing
Act 1/2/3 Boss and Act 1/2 Elite specialist corpora under balanced stratified
minibatches, then compares offline validation metrics against the frozen
four-weight baseline across every decision stratum.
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

from scripts import collect_unified_whole_game as whole
from sts2_rl.corpus import (
    StratifiedCorpus,
    collate_labeled,
    iter_microbatches,
    verified_summary_shards,
)
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    A3_SOURCE,
    RUNS,
    TEACHER_SHA,
    assert_disjoint_seeds,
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


OUT = whole.OUT_ROOT / "training-128x4"
MODEL_PATH = OUT / "Unified-128x4.pt"
LATEST_PATH = OUT / "latest.pt"

CFG = dict(
    arm="Unified128x4",
    architecture="attention",
    width=128,
    layers=4,
    updates=16384,
    batch_size=256,
    lr=5e-4,
    min_lr=2e-5,
    warmup_updates=512,
    weight_decay=1e-4,
    grad_clip=1.0,
    eval_every=4096,
    save_every=1024,
    rng=20270201,
)

STRATA_QUOTA = {
    "strategy_teacher": 32,
    "strategy_student": 32,
    "normal_combat_teacher": 32,
    "normal_combat_student": 32,
    "elite_act1_act2": 32,
    "boss_act1": 32,
    "boss_act2": 32,
    "boss_act3": 32,
}

# Verified existing v0.115.0 specialist archives on disk.
ARCHIVE_DIRS = dict(
    a3=A3_SOURCE,
    g2_replay=RUNS / "local-g2-v115-replay-v1/source",
    act1_boss=RUNS / "local-g2-v115-act1-boss-distill-v1",
    act2_boss=RUNS / "local-g2-v115-act2-boss-distill-v1",
    act3_boss=RUNS / "local-g2-v115-boss-distill-v1",
    elite=RUNS / "local-g2-v115-elite-distill-v1",
)


def classify_whole_game(shard, idx: int, m: dict, *, default_source: str | None = None) -> str | None:
    act = int(shard.headers[idx, 6]) + 1
    in_combat = bool(int(shard.headers[idx, 11]))
    room = int(round(float(shard.tok_feats[int(shard.tok_offsets[idx]), 14]))) if in_combat else 0
    src = m.get("source", default_source)
    is_teacher = src == "teacher"
    if not in_combat:
        return "strategy_teacher" if is_teacher else "strategy_student"
    if room == 3:
        return f"boss_act{act}" if act in (1, 2, 3) else None
    if room == 2 and act in (1, 2):
        return "elite_act1_act2"
    return "normal_combat_teacher" if is_teacher else "normal_combat_student"


def load_all_corpora() -> tuple[StratifiedCorpus, StratifiedCorpus, dict]:
    train = StratifiedCorpus()
    valid = StratifiedCorpus()
    source_counts = {}

    # 1. New v0.115.0 whole-game corpus (Teacher + 3-Boss Baseline).
    whole_train_ids = set(whole.TRAIN_SEEDS)
    whole_valid_ids = set(whole.VALID_SEEDS)
    c_new_tr, c_new_va = Counter(), Counter()
    for part in whole.PARTS:
        for path in verified_summary_shards(whole.CORPUS_ROOT / part):
            blob = torch.load(path, map_location="cpu", weights_only=True)
            tag = f"whole/{part}/{path.name}"
            c_new_tr.update(
                train.add_shard(
                    tag, path, blob=blob, classifier=classify_whole_game, allowed_seeds=whole_train_ids
                )
            )
            c_new_va.update(
                valid.add_shard(
                    tag, path, blob=blob, classifier=classify_whole_game, allowed_seeds=whole_valid_ids
                )
            )
            del blob
    source_counts["whole_new_train"] = dict(c_new_tr)
    source_counts["whole_new_valid"] = dict(c_new_va)

    # 2. Existing A3 teacher whole-game trajectories (128 train + 32 val).
    a3_ds = read_json(ARCHIVE_DIRS["a3"] / "dataset.json")
    c_a3_tr, c_a3_va = Counter(), Counter()
    for rel, expected in sorted(a3_ds["train_hashes"].items()):
        if not rel.startswith("train-teacher/"):
            continue
        p = ARCHIVE_DIRS["a3"] / rel
        if file_sha256(p) != expected:
            raise ValueError(f"A3 shard digest mismatch: {p}")
        c_a3_tr.update(
            train.add_shard(
                f"a3/{rel}",
                p,
                classifier=lambda sh, i, m: classify_whole_game(sh, i, m, default_source="teacher"),
            )
        )
    for rel, expected in sorted(a3_ds["val_hashes"].items()):
        if not rel.startswith("validate-teacher/"):
            continue
        p = ARCHIVE_DIRS["a3"] / rel
        if file_sha256(p) != expected:
            raise ValueError(f"A3 val shard digest mismatch: {p}")
        c_a3_va.update(
            valid.add_shard(
                f"a3/{rel}",
                p,
                classifier=lambda sh, i, m: classify_whole_game(sh, i, m, default_source="teacher"),
            )
        )
    source_counts["a3_teacher_train"] = dict(c_a3_tr)
    source_counts["a3_teacher_valid"] = dict(c_a3_va)

    # 3. Existing G2 whole-game replay trajectories (128 runs, train only).
    g2_ds = read_json(ARCHIVE_DIRS["g2_replay"] / "dataset.json")
    c_g2 = Counter()
    for rel, expected in sorted(g2_ds["hashes"].items()):
        p = ARCHIVE_DIRS["g2_replay"] / rel
        if file_sha256(p) != expected:
            raise ValueError(f"G2 replay shard digest mismatch: {p}")
        c_g2.update(
            train.add_shard(
                f"g2_replay/{rel}",
                p,
                classifier=lambda sh, i, m: classify_whole_game(sh, i, m, default_source="G2"),
            )
        )
    source_counts["g2_replay_train"] = dict(c_g2)

    # 4. Existing Boss & Elite specialist corpora (preserving original train/val splits).
    specialist_specs = [
        ("act1_boss", "boss_act1", [f"LZFT{i:06X}" for i in range(2048)], [f"LZFV{i:06X}" for i in range(256)]),
        ("act2_boss", "boss_act2", [f"LZDT{i:06X}" for i in range(2048)], [f"LZDV{i:06X}" for i in range(256)]),
        ("act3_boss", "boss_act3", [f"LZBT{i:06X}" for i in range(2048)], [f"LZBV{i:06X}" for i in range(256)]),
        ("elite", "elite_act1_act2", [f"LZJT{i:06X}" for i in range(1024)], [f"LZJV{i:06X}" for i in range(128)]),
    ]
    for name, stratum, tr_seeds, va_seeds in specialist_specs:
        tr_set, va_set = set(tr_seeds), set(va_seeds)
        c_tr, c_va = Counter(), Counter()
        for part in ("data0", "data1"):
            for path in verified_summary_shards(ARCHIVE_DIRS[name] / part):
                blob = torch.load(path, map_location="cpu", weights_only=True)
                tag = f"{name}/{part}/{path.name}"
                c_tr.update(
                    train.add_shard(tag, path, blob=blob, classifier=lambda sh, i, m, s=stratum: s, allowed_seeds=tr_set)
                )
                c_va.update(
                    valid.add_shard(tag, path, blob=blob, classifier=lambda sh, i, m, s=stratum: s, allowed_seeds=va_set)
                )
                del blob
        source_counts[f"{name}_train"] = dict(c_tr)
        source_counts[f"{name}_valid"] = dict(c_va)

    # Strict seed isolation check: zero overlap between train, valid, pilot, confirm, stall!
    assert_disjoint_seeds(
        train.seeds,
        valid.seeds,
        whole.PILOT_SEEDS,
        whole.CONFIRM_SEEDS,
        whole.STALL_SEEDS,
    )
    if set(STRATA_QUOTA) - set(train.strata):
        raise ValueError(f"Missing train strata: {set(STRATA_QUOTA) - set(train.strata)}")
    if set(STRATA_QUOTA) - set(valid.strata):
        raise ValueError(f"Missing validation strata: {set(STRATA_QUOTA) - set(valid.strata)}")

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
    *,
    single_model: EntityStudent | None = None,
    baseline_models: list[EntityStudent] | None = None,
    device: str,
    max_per_stratum: int = 4096,
) -> dict:
    """Evaluate offline CE, Teacher KL, and Top-1 on each validation stratum."""
    if (single_model is None) == (baseline_models is None):
        raise ValueError("Specify exactly one of single_model or baseline_models")
    if single_model is not None:
        single_model.eval()
    results = {}
    for stratum in sorted(STRATA_QUOTA):
        pool = valid.strata[stratum]
        # Deterministic uniform subsample if a specialist val pool is very large.
        if len(pool) > max_per_stratum:
            step = len(pool) / max_per_stratum
            indices = [pool[int(i * step)] for i in range(max_per_stratum)]
        else:
            indices = list(pool)
        items = [(*valid.shards[si].get(ei), stratum) for si, ei in indices]
        items.sort(key=lambda x: len(x[0].tok_ints))

        if baseline_models is not None:
            model = (
                baseline_models[1] if stratum == "boss_act1"
                else baseline_models[2] if stratum == "boss_act2"
                else baseline_models[3] if stratum == "boss_act3"
                else baseline_models[0]
            )
        else:
            model = single_model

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
    macro_ce = float(np.mean([v["ce"] for v in results.values()]))
    macro_kl = float(np.mean([v["teacher_kl"] for v in results.values()]))
    macro_top1 = float(np.mean([v["top1"] for v in results.values()]))
    results["_macro"] = dict(ce=macro_ce, teacher_kl=macro_kl, top1=macro_top1)
    return results


def lr_at_step(step: int) -> float:
    warmup = CFG["warmup_updates"]
    total = CFG["updates"]
    if step < warmup:
        return CFG["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return CFG["min_lr"] + (CFG["lr"] - CFG["min_lr"]) * cosine


def fit_unified(train: StratifiedCorpus, valid: StratifiedCorpus, baseline_models, recipe: dict, device: str):
    torch.manual_seed(CFG["rng"])
    model = EntityStudent(CFG["architecture"], width=CFG["width"], layers=CFG["layers"]).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[model] {CFG['arm']}: width={CFG['width']}, layers={CFG['layers']}, params={param_count:,}", flush=True)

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
        print(f"[resume] Resuming from step {start_step}/{CFG['updates']}", flush=True)

    base_val = evaluate_validation(valid, baseline_models=baseline_models, device=device)
    print(
        f"[baseline val] macro CE={base_val['_macro']['ce']:.4f} KL={base_val['_macro']['teacher_kl']:.4f} top1={base_val['_macro']['top1']:.4f}",
        flush=True,
    )
    for k, v in base_val.items():
        if k != "_macro":
            print(f"  base {k:<24} CE={v['ce']:.4f} KL={v['teacher_kl']:.4f} top1={v['top1']:.4f}", flush=True)

    t0 = monotonic()
    ema_loss = None
    write_progress(OUT, "train", start_step, CFG["updates"])
    model.train()
    for step in range(start_step, CFG["updates"]):
        cur_lr = lr_at_step(step)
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
                f"[train] {n:>5}/{CFG['updates']} lr={cur_lr:.2e} ce={loss_val:.4f} ema={ema_loss:.4f} ({rate:.1f} step/s, ETA {eta_min:.1f}m)",
                flush=True,
            )
        if n % CFG["eval_every"] == 0 or n == CFG["updates"]:
            val_metrics = evaluate_validation(valid, single_model=model, device=device)
            model.train()
            history.append(dict(step=n, lr=cur_lr, ema_ce=ema_loss, validation=val_metrics))
            print(
                f"[val @{n}] macro CE={val_metrics['_macro']['ce']:.4f} KL={val_metrics['_macro']['teacher_kl']:.4f} top1={val_metrics['_macro']['top1']:.4f}",
                flush=True,
            )
            for k, v in val_metrics.items():
                if k != "_macro":
                    b = base_val[k]
                    print(
                        f"  {k:<24} KL={v['teacher_kl']:.4f} (base {b['teacher_kl']:.4f}) top1={v['top1']:.4f} (base {b['top1']:.4f})",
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
        raise RuntimeError("Nonfinite final model parameters")

    model.eval()
    final_val = history[-1]["validation"]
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
        final_validation=final_val,
        history=history,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=CFG["updates"])
    opt = parser.parse_args()
    CFG["updates"] = opt.updates

    args, runtime_info = setup_v115_runtime("cuda")
    baseline_models, baseline_meta = load_frozen_three_boss_baseline("cuda", include_elite=False)
    train, valid, data_stats = load_all_corpora()
    print("[corpus] train:", data_stats["train"], flush=True)
    print("[corpus] valid:", data_stats["validation"], flush=True)

    recipe = dict(
        schema="unified-student-train-v1",
        runtime=runtime_info,
        cfg=CFG,
        strata_quota=STRATA_QUOTA,
        teacher_sha256=TEACHER_SHA,
        baseline_weights=baseline_meta["weights"],
        corpus_digest=data_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        corpus_code=file_sha256(ROOT / "sts2_rl/corpus.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(OUT):
        bind_manifest(OUT, recipe)
        if not (OUT / "summary.json").exists():
            result = fit_unified(train, valid, baseline_models, recipe, args.student_device)
            write_json(
                OUT / "summary.json",
                dict(status="complete", plan=recipe, dataset=data_stats, **result),
            )
        summary = read_json(OUT / "summary.json")
        # Reload exported checkpoint to verify round-trip integrity.
        load_entity_checkpoint(
            MODEL_PATH,
            expected_sha=summary["checkpoint_sha256"],
            vocab_sha=runtime_info["vocab_sha256"],
            expected_arm=CFG["arm"],
        )
        write_progress(OUT, "complete", CFG["updates"], CFG["updates"], status="complete")
        print(
            f"[done] Unified checkpoint={summary['checkpoint_sha256'][:16]}... "
            f"macro KL={summary['final_validation']['_macro']['teacher_kl']:.4f} "
            f"vs base {summary['baseline_validation']['_macro']['teacher_kl']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
