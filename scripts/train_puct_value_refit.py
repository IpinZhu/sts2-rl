"""Stage 2B: Teacher-Free PublicValue Refit (`V_k -> V_{k+1}`) on Upgraded Distribution.

Recalibrates `PublicValue-128x4` onto the upgraded self-play distribution:
  1. Collects fast pure-greedy `pi_{k+1}` self-play value shards (`LP{r}S` 1,536 A10 +
     `LP{r}R` 384 A0) — takes only ~6–8 min on 16–32 CPU cores!
  2. Merges them with the Stage 1 Boss-PUCT whole-game `value_shard.pt` files (holding
     out 10% of seeds strictly by seed ID for held-out calibration auditing).
  3. Warm-starts from frozen `V_k` (`PublicValue-128x4.pt`) and runs two-stage
     anti-overfit fine-tuning (head warmup + gentle full fine-tune).
  4. Saves `PublicValue-SD{r}-128x4.pt` gated on held-out A10 macro BCE (if fine-tuning
     does not improve over `V_k`, preserves `V_k` transparently so Stage 3 never degrades!).
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import gc
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_puct_flywheel as fcol
from scripts import train_public_value_net as vtrain
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.local_core import (
    V115_VOCAB_SHA,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_pt,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from sts2_rl.puct_flywheel import extract_value_entries_from_trace, verify_flywheel_disjoint
from sts2_rl.puct_search import PuctConfig, play_games_with_puct
from sts2_rl.value_net import (
    EntityValueNet,
    collate_states,
    compute_calibration_metrics,
    load_value_checkpoint,
    pack_value_shard,
    save_value_checkpoint,
    validate_value_shard,
)


DEFAULT_CFG = dict(
    freeze_trunk_steps=256,
    updates=1536,
    batch_size=256,
    head_lr=2.5e-4,
    head_finetune_lr=8.0e-5,
    head_min_lr=1.5e-5,
    trunk_lr=8.0e-6,
    trunk_min_lr=2.0e-6,
    weight_decay=2.0e-2,
    label_smoothing=0.02,
    grad_clip=1.0,
    w_win_run=1.0,
    w_win_combat=0.35,
    w_exit_hp=0.35,
    w_reach_next=0.25,
    eval_every=256,
    rng=20271115,
)

SMOKE_CFG = dict(
    DEFAULT_CFG,
    freeze_trunk_steps=8,
    updates=24,
    batch_size=32,
    eval_every=12,
)


def cosine_lr(step: int, total: int, lr_hi: float, lr_lo: float) -> float:
    prog = min(1.0, max(0.0, float(step) / float(max(1, total))))
    return lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog))


def compute_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, cfg: dict) -> torch.Tensor:
    eps = float(cfg["label_smoothing"])
    smooth_bin = targets * (1.0 - eps) + 0.5 * eps
    l_run = F.binary_cross_entropy_with_logits(logits[:, 0], smooth_bin[:, 0])
    m_cmb = masks[:, 1]
    l_cmb = (
        (F.binary_cross_entropy_with_logits(logits[:, 1], smooth_bin[:, 1], reduction="none") * m_cmb).sum()
        / m_cmb.sum().clamp(min=1.0)
        if m_cmb.sum() > 0
        else logits.new_tensor(0.0)
    )
    m_hp = masks[:, 2]
    l_hp = (
        (F.smooth_l1_loss(torch.sigmoid(logits[:, 2]), targets[:, 2], reduction="none", beta=0.1) * m_hp).sum()
        / m_hp.sum().clamp(min=1.0)
        if m_hp.sum() > 0
        else logits.new_tensor(0.0)
    )
    l_next = F.binary_cross_entropy_with_logits(logits[:, 3], smooth_bin[:, 3])
    return (
        cfg["w_win_run"] * l_run
        + cfg["w_win_combat"] * l_cmb
        + cfg["w_exit_hp"] * l_hp
        + cfg["w_reach_next"] * l_next
    )


@torch.inference_mode()
def eval_value_corpus(model: EntityValueNet, corpus: vtrain.StratifiedValueCorpus, device: torch.device) -> dict:
    model.eval()
    per_stratum = {}
    a10_bces = []
    for st, pairs in sorted(corpus.strata.items()):
        if not pairs:
            continue
        # Cap per-stratum eval cleanly at 8192 samples (deterministic stride) for fast audits.
        step = max(1, len(pairs) // 8192)
        sub = pairs[::step]
        preds_run, labels_run = [], []
        preds_cmb, labels_cmb = [], []
        for s0 in range(0, len(sub), 512):
            chunk = [corpus.shards[sh_i].get(row_i) for sh_i, row_i in sub[s0 : s0 + 512]]
            states = [c[0] for c in chunk]
            tgts = torch.stack([c[1] for c in chunk]).numpy()
            msks = torch.stack([c[2] for c in chunk]).numpy()
            probs = model.predict_probs(states, device)
            preds_run.append(probs[:, 0])
            labels_run.append(tgts[:, 0])
            m1 = msks[:, 1] > 0.5
            if m1.any():
                preds_cmb.append(probs[m1, 1])
                labels_cmb.append(tgts[m1, 1])
        pr = np.concatenate(preds_run)
        lr = np.concatenate(labels_run)
        m_run = compute_calibration_metrics(pr, lr)
        m_cmb = (
            compute_calibration_metrics(np.concatenate(preds_cmb), np.concatenate(labels_cmb))
            if preds_cmb
            else None
        )
        per_stratum[st] = dict(win_run=m_run, win_combat=m_cmb)
        if st.startswith("a10_"):
            a10_bces.append(m_run["bce"])
    a10_macro_bce = float(np.mean(a10_bces)) if a10_bces else 999.0
    boss3 = per_stratum.get("a10_boss_act3", {}).get("win_run", {})
    return dict(
        a10_macro_bce=a10_macro_bce,
        boss3_auroc=boss3.get("auroc"),
        boss3_ece=boss3.get("ece"),
        boss3_bce=boss3.get("bce"),
        per_stratum=per_stratum,
    )


def resolve_value_quota(corpus: vtrain.StratifiedValueCorpus, batch_size: int) -> dict[str, int]:
    active = {k: v for k, v in vtrain.STRATA_QUOTA.items() if corpus.strata.get(k)}
    if not active:
        raise ValueError("No populated value strata!")
    tot = sum(active.values())
    scaled = {k: max(1, int(round(batch_size * v / tot))) for k, v in active.items()}
    keys = list(scaled.keys())
    while sum(scaled.values()) > batch_size:
        km = max(keys, key=lambda k: scaled[k])
        if scaled[km] > 1:
            scaled[km] -= 1
        else:
            break
    while sum(scaled.values()) < batch_size:
        km = min(keys, key=lambda k: scaled[k])
        scaled[km] += 1
    return scaled


def collect_selfplay_value_shards(
    val_dir: Path,
    prefix: str,
    policy,
    seeds: list[str],
    ascension: int,
    envs: int,
    policy_sha: str,
    heartbeat_s: float,
    force: bool,
    chunk_size: int = 128,
) -> list[Path]:
    """Collect self-play value shards in compact 128-seed float16 chunks (OOM-proof on 16 GiB)."""
    shard_paths: list[Path] = []
    todo: list[tuple[int, Path, Path, list[str]]] = []
    for idx, s0 in enumerate(range(0, len(seeds), chunk_size)):
        sp = val_dir / f"{prefix}_part{idx:02d}.pt"
        mp = sp.with_suffix(".json")
        sub = seeds[s0 : s0 + chunk_size]
        shard_paths.append(sp)
        if sp.exists() and mp.exists() and not force:
            prev = read_json(mp)
            if prev.get("policy_sha256") == policy_sha and prev.get("shard_sha256") == file_sha256(sp):
                continue
        todo.append((idx, sp, mp, sub))

    if not todo:
        print(f"[val-refit] Reused all {len(shard_paths)} cached {prefix} shards.", flush=True)
        return shard_paths

    t_all = time.perf_counter()
    tot_won, tot_n, tot_states = 0, 0, 0
    with SearchEnginePool(envs) as pool:
        for idx, sp, mp, sub in todo:
            t0 = time.perf_counter()
            eps = play_games_with_puct(
                pool,
                sub,
                policy,
                None,
                ascension=ascension,
                cfg=PuctConfig(enabled=False),
                heartbeat_s=heartbeat_s,
                heartbeat_tag=f"{prefix}-p{idx:02d}",
                record_trace=True,
                record_value_trace=True,
                trace_normal_stride=2,
            )
            entries = []
            runs_meta = []
            for ep in eps:
                entries.extend(extract_value_entries_from_trace(ep, ascension=ascension, source_code=0))
                runs_meta.append(ep["run"])
            del eps
            blob = pack_value_shard(runs_meta, entries)
            validate_value_shard(blob)
            save_pt(sp, blob)
            n_entries = len(entries)
            del blob, entries
            gc.collect()
            won = sum(1 for r in runs_meta if r["outcome"] == "won")
            tot_won += won
            tot_n += len(sub)
            tot_states += n_entries
            write_json(
                mp,
                dict(
                    ascension=ascension,
                    n_seeds=len(sub),
                    won=won,
                    samples=n_entries,
                    policy_sha256=policy_sha,
                    shard_sha256=file_sha256(sp),
                    wall_s=round(time.perf_counter() - t0, 2),
                ),
            )
            print(
                f"[val-refit] {sp.name}: won={won}/{len(sub)} ({100.0 * won / max(1, len(sub)):.2f}%) "
                f"states={n_entries} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    print(
        f"[val-refit] Collected {prefix}: won={tot_won}/{tot_n} ({100.0 * tot_won / max(1, tot_n):.2f}%) "
        f"states={tot_states} ({time.perf_counter() - t_all:.1f}s)",
        flush=True,
    )
    return shard_paths


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--policy", type=Path, default=None, help="Upgraded policy pi_{k+1} for fast self-play value rollouts")
    p.add_argument("--init-value", type=Path, default=fcol.DEFAULT_VALUE)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--heartbeat-s", type=float, default=60.0)
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true")
    cli = p.parse_args()

    out_root = cli.out_root or fcol.default_out_root(cli.round)
    policy_path = cli.policy or (out_root / "distill" / f"Unified-A0A10-SD{int(cli.round)}-128x4.pt")
    val_dir = out_root / "value-refit"
    val_dir.mkdir(parents=True, exist_ok=True)
    out_model_path = val_dir / f"PublicValue-SD{int(cli.round)}-128x4.pt"

    cfg = dict(SMOKE_CFG if cli.smoke else DEFAULT_CFG)
    ns = verify_flywheel_disjoint(cli.round, fcol.prior_seed_sets())
    _, rt = setup_v115_runtime(
        cli.device,
        envs=cli.envs,
        require_exact_engine_sha=not cli.allow_rebuilt_engine,
    )
    device = torch.device(cli.device)

    policy, _ = load_entity_checkpoint(policy_path, vocab_sha=V115_VOCAB_SHA)
    policy.to(device).eval().requires_grad_(False)
    pol_sha = file_sha256(policy_path)
    init_val_sha = file_sha256(cli.init_value)

    summary_path = val_dir / "summary.json"
    if summary_path.exists() and out_model_path.exists() and not cli.force:
        prev = read_json(summary_path)
        if (
            prev.get("init_value_sha256") == init_val_sha
            and prev.get("out_value_sha256") == file_sha256(out_model_path)
        ):
            print(f"[val-refit] Already complete & SHA-verified (best_upd={prev['best_update']}), skipping.", flush=True)
            return

    plan = dict(
        schema="puct-flywheel-value-refit-v1",
        round=int(cli.round),
        smoke=bool(cli.smoke),
        runtime=rt,
        policy=dict(path=str(policy_path), sha256=pol_sha),
        init_value=dict(path=str(cli.init_value), sha256=init_val_sha),
        cfg=cfg,
    )
    with managed_run(val_dir):
        if cli.force:
            write_json(val_dir / "manifest.json", plan)
        else:
            bind_manifest(val_dir, plan)
        # 1. Collect fast pure-greedy pi_{k+1} value shards in compact 128-seed float16 chunks.
        sp_a10_seeds = ns["val_selfplay_a10"][: (8 if cli.smoke else len(ns["val_selfplay_a10"]))]
        sp_a0_seeds = ns["val_selfplay_a0"][: (4 if cli.smoke else len(ns["val_selfplay_a0"]))]
        sp_a10_paths = collect_selfplay_value_shards(
            val_dir,
            "selfplay_a10",
            policy,
            sp_a10_seeds,
            10,
            cli.envs,
            pol_sha,
            cli.heartbeat_s,
            cli.force,
        )
        sp_a0_paths = collect_selfplay_value_shards(
            val_dir,
            "selfplay_a0",
            policy,
            sp_a0_seeds,
            0,
            cli.envs,
            pol_sha,
            cli.heartbeat_s,
            cli.force,
        )

        # 2. Load each value shard ONCE into shared memory and split 90% train / 10% holdout by seed ID.
        puct_val_shards = sorted((out_root / "corpus").glob("*/value_shard.pt"))
        all_shards = [*puct_val_shards, *sp_a10_paths, *sp_a0_paths]
        shared_shards = []
        all_seeds_ordered: list[str] = []
        seen_s: set[str] = set()
        for sp in all_shards:
            blob = torch.load(sp, map_location="cpu", weights_only=True)
            sh = validate_value_shard(blob)
            del blob
            shared_shards.append(sh)
            for s in sh.seed_ids:
                if s not in seen_s:
                    seen_s.add(s)
                    all_seeds_ordered.append(s)
        gc.collect()

        # Deterministic 10% holdout by index stride so both A10 and A0 & PUCT/selfplay are represented.
        valid_seeds = {s for idx, s in enumerate(all_seeds_ordered) if idx % 10 == 0}
        train_seeds = {s for s in all_seeds_ordered if s not in valid_seeds}
        if not train_seeds or not valid_seeds:
            valid_seeds = set(all_seeds_ordered[: max(1, len(all_seeds_ordered) // 4)])
            train_seeds = set(all_seeds_ordered) - valid_seeds

        train_corpus = vtrain.StratifiedValueCorpus()
        valid_corpus = vtrain.StratifiedValueCorpus()
        train_corpus.shards = shared_shards
        valid_corpus.shards = shared_shards
        tr_counts, va_counts = Counter(), Counter()
        for shard_idx, sh in enumerate(shared_shards):
            acts = sh.headers[:, 6].tolist()
            ascs = sh.ascensions.tolist()
            rms = sh.rooms.tolist()
            for i, seed in enumerate(sh.seed_ids):
                st = vtrain.classify_value_state(ascs[i], acts[i], rms[i])
                if seed in train_seeds:
                    train_corpus.strata.setdefault(st, []).append((shard_idx, i))
                    train_corpus.seeds.add(seed)
                    tr_counts[st] += 1
                elif seed in valid_seeds:
                    valid_corpus.strata.setdefault(st, []).append((shard_idx, i))
                    valid_corpus.seeds.add(seed)
                    va_counts[st] += 1
        quota = resolve_value_quota(train_corpus, cfg["batch_size"])
        print(f"[val-refit] train_counts={dict(tr_counts)} valid_counts={dict(va_counts)}", flush=True)

        # 3. Warm-start from V_k and evaluate baseline calibration.
        model, init_ck = load_value_checkpoint(cli.init_value, vocab_sha=V115_VOCAB_SHA)
        model.to(device)
        base_eval = eval_value_corpus(model, valid_corpus, device)
        best_bce = base_eval["a10_macro_bce"]
        best_upd = 0
        shutil.copy2(cli.init_value, out_model_path)
        print(
            f"[val-refit upd=   0 BASE] A10_macro_BCE={best_bce:.4f} "
            f"Boss3_AUROC={base_eval['boss3_auroc']} Boss3_ECE={base_eval['boss3_ece']}",
            flush=True,
        )

        # Separate head vs trunk parameters for two-stage anti-overfit fine-tuning.
        head_params, trunk_params = [], []
        for name, param in model.named_parameters():
            param.requires_grad_(True)
            if name.startswith("val_mlp") or name.startswith("head"):
                head_params.append(param)
            else:
                trunk_params.append(param)

        opt = torch.optim.AdamW(
            [
                {"params": head_params, "lr": cfg["head_lr"]},
                {"params": trunk_params, "lr": 0.0},
            ],
            weight_decay=cfg["weight_decay"],
        )
        rng = np.random.default_rng(int(cfg["rng"]))
        history = [dict(update=0, **base_eval)]

        def _sample_batch():
            items = []
            for st, cnt in quota.items():
                pool = train_corpus.strata[st]
                idxs = rng.integers(0, len(pool), size=cnt)
                for idx in idxs:
                    sh_i, row_i = pool[int(idx)]
                    items.append(train_corpus.shards[sh_i].get(row_i))
            states = [x[0] for x in items]
            tgts = torch.stack([x[1] for x in items])
            msks = torch.stack([x[2] for x in items])
            h, ti, tf, tm = collate_states(states)
            return h, ti, tf, tm, tgts, msks

        freeze_steps = int(cfg["freeze_trunk_steps"])
        total_steps = int(cfg["updates"])
        for upd in range(1, total_steps + 1):
            model.train()
            if upd <= freeze_steps:
                for p_t in trunk_params:
                    p_t.requires_grad_(False)
                opt.param_groups[0]["lr"] = cosine_lr(upd - 1, freeze_steps, cfg["head_lr"], cfg["head_finetune_lr"])
                opt.param_groups[1]["lr"] = 0.0
            else:
                for p_t in trunk_params:
                    p_t.requires_grad_(True)
                ft_step = upd - freeze_steps - 1
                ft_total = max(1, total_steps - freeze_steps)
                opt.param_groups[0]["lr"] = cosine_lr(ft_step, ft_total, cfg["head_finetune_lr"], cfg["head_min_lr"])
                opt.param_groups[1]["lr"] = cosine_lr(ft_step, ft_total, cfg["trunk_lr"], cfg["trunk_min_lr"])

            h, ti, tf, tm, tgts, msks = _sample_batch()
            logits = model(h.to(device), ti.to(device), tf.to(device), tm.to(device))
            loss = compute_loss(logits, tgts.to(device), msks.to(device), cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()

            if upd % cfg["eval_every"] == 0 or upd == total_steps:
                ev = eval_value_corpus(model, valid_corpus, device)
                is_best = ev["a10_macro_bce"] < best_bce - 1e-4
                if is_best:
                    best_bce = ev["a10_macro_bce"]
                    best_upd = upd
                    save_value_checkpoint(
                        out_model_path,
                        model,
                        dict(
                            vocab_sha256=V115_VOCAB_SHA,
                            source=f"puct-flywheel-r{int(cli.round)}-value-refit",
                            parent_value_sha256=init_val_sha,
                            policy_sha256=pol_sha,
                            update=upd,
                            a10_macro_bce=best_bce,
                            boss3_auroc=ev["boss3_auroc"],
                            boss3_ece=ev["boss3_ece"],
                        ),
                    )
                history.append(dict(update=upd, **ev))
                mark = " *NEW BEST*" if is_best else ""
                print(
                    f"[val-refit upd={upd:4d}] A10_macro_BCE={ev['a10_macro_bce']:.4f} "
                    f"(delta={ev['a10_macro_bce'] - base_eval['a10_macro_bce']:+.4f}) "
                    f"Boss3_AUROC={ev['boss3_auroc']} Boss3_ECE={ev['boss3_ece']}{mark}",
                    flush=True,
                )
                write_progress(val_dir, "training", upd, total_steps, "running")

        summary = dict(
            schema="puct-flywheel-value-refit-summary-v1",
            round=int(cli.round),
            init_value_sha256=init_val_sha,
            out_value_path=str(out_model_path),
            out_value_sha256=file_sha256(out_model_path),
            best_update=best_upd,
            improved=bool(best_upd > 0),
            baseline=base_eval,
            best=[h for h in history if h["update"] == best_upd][-1],
            history=history,
        )
        write_json(val_dir / "summary.json", summary)
        write_progress(val_dir, "complete", total_steps, total_steps, "complete")
        print(
            f"[VALUE-REFIT COMPLETE] best_upd={best_upd} | "
            f"A10_macro_BCE: {base_eval['a10_macro_bce']:.4f} -> {best_bce:.4f} | saved={out_model_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
