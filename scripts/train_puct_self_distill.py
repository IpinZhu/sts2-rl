"""Stage 2A: Counterfactual-Filtered MPO Soft-Q Reverse Self-Distillation (`pi_k -> pi_{k+1}`).

Warm-starts from frozen `pi_k` (default `Unified-A0A10-R2-128x4.pt`, 1.53M) and trains on
the counterfactual-filtered Boss-PUCT corpus collected by `scripts/collect_puct_flywheel.py`:
  - Balanced 4-stratum minibatches:
      * `a10_boss_flip`      (64): verified Boss/run flips & high-HP saves (MPO soft-Q)
      * `a10_boss_confirm`   (64): winning Boss confirmed lines (smooth EB-shrunk MPO)
      * `a10_nonboss_anchor` (64): winning A10 non-Boss exact `pi_k` anchor
      * `a0_anchor`          (64): A0 whole-game exact `pi_k` anchor
  - Per-stratum forward KL anchor to frozen `pi_k` (`kl_boss` gentle, `kl_anchor` strict)
    keeping global anchor KL drift tightly bounded (`aKL < 0.03–0.05`).
  - Periodic REAL-ENGINE greedy validation on `LP{r}G` (256 A10 seeds, reusing cached
    `pi_k` baseline) + `LP{r}V` (128 A0 seeds) to select the true best checkpoint without
    offline-KL-vs-winrate mismatch and subject to strict A0 retention!
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_puct_flywheel as fcol
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.corpus import ContiguousShard, collate_labeled, iter_microbatches, validate_corpus_dict
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    V115_VOCAB_SHA,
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
from sts2_rl.puct_flywheel import FLYWHEEL_STRATA, verify_flywheel_disjoint
from sts2_rl.puct_search import PuctConfig, play_games_with_puct


DEFAULT_CFG = dict(
    updates=2048,
    batch_size=256,
    lr=5.0e-5,
    min_lr=5.0e-6,
    warmup_updates=128,
    weight_decay=1.0e-4,
    grad_clip=1.0,
    kl_boss_flip=0.06,
    kl_boss_confirm=0.12,
    kl_nonboss_anchor=0.45,
    kl_a0_anchor=0.45,
    eval_every=256,
    a0_max_drop_pp=1.60,
    rng=20271101,
)

SMOKE_CFG = dict(
    DEFAULT_CFG,
    updates=16,
    batch_size=32,
    warmup_updates=4,
    eval_every=8,
)

DEFAULT_QUOTA = {
    "a10_boss_flip": 64,
    "a10_boss_confirm": 64,
    "a10_nonboss_anchor": 64,
    "a0_anchor": 64,
}


class WeightedFlywheelCorpus:
    """Compact stratified corpus storing per-sample weights and stratum tags."""

    def __init__(self) -> None:
        self.shards: list[ContiguousShard] = []
        self.weights: list[np.ndarray] = []
        self.strata: dict[str, list[tuple[int, int]]] = {s: [] for s in FLYWHEEL_STRATA}
        self.seeds: set[str] = set()
        self.shard_hashes: dict[str, str] = {}

    def add_shard(self, tag: str, path: Path) -> Counter:
        self.shard_hashes[tag] = file_sha256(path)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        sh = validate_corpus_dict(blob)
        meta = blob["meta"]
        if len(meta) != sh.n:
            raise ValueError(f"Meta length mismatch in {path}")
        shard_idx = len(self.shards)
        w_arr = np.ones(sh.n, dtype=np.float32)
        counts = Counter()
        for i, m in enumerate(meta):
            st = str(m.get("stratum", ""))
            if st not in self.strata:
                continue
            w_arr[i] = float(m.get("weight", 1.0))
            self.strata[st].append((shard_idx, i))
            self.seeds.add(str(m.get("seed", "")))
            counts[st] += 1
        self.shards.append(sh)
        self.weights.append(w_arr)
        return counts

    def resolve_quota(self, batch_size: int) -> dict[str, int]:
        active = {k: v for k, v in DEFAULT_QUOTA.items() if self.strata.get(k)}
        if not active:
            raise ValueError("No populated strata found in flywheel corpus!")
        total_q = sum(active.values())
        scaled = {k: max(1, int(round(batch_size * v / total_q))) for k, v in active.items()}
        # Fix exact batch_size sum.
        keys = list(scaled.keys())
        while sum(scaled.values()) > batch_size:
            k_max = max(keys, key=lambda k: scaled[k])
            if scaled[k_max] > 1:
                scaled[k_max] -= 1
            else:
                break
        while sum(scaled.values()) < batch_size:
            k_min = min(keys, key=lambda k: scaled[k])
            scaled[k_min] += 1
        return scaled

    def sample_batch(self, rng: np.random.Generator, quota: dict[str, int], cfg: dict):
        kl_map = {
            "a10_boss_flip": float(cfg["kl_boss_flip"]),
            "a10_boss_confirm": float(cfg["kl_boss_confirm"]),
            "a10_nonboss_anchor": float(cfg["kl_nonboss_anchor"]),
            "a0_anchor": float(cfg["kl_a0_anchor"]),
        }
        items = []
        weights = []
        kl_weights = []
        is_anchor = []
        for st, cnt in quota.items():
            pool = self.strata[st]
            idxs = rng.integers(0, len(pool), size=cnt)
            kw = kl_map[st]
            anch = st in ("a10_nonboss_anchor", "a0_anchor")
            for idx in idxs:
                sh_i, row_i = pool[int(idx)]
                items.append(self.shards[sh_i].get(row_i))
                weights.append(float(self.weights[sh_i][row_i]))
                kl_weights.append(kw)
                is_anchor.append(anch)
        return (
            items,
            torch.tensor(weights, dtype=torch.float32),
            torch.tensor(kl_weights, dtype=torch.float32),
            torch.tensor(is_anchor, dtype=torch.bool),
        )


def cosine_lr(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def summarize_runs(runs: list[dict]) -> dict:
    complete = [r for r in runs if r["run"]["outcome"] in NORMAL_OUTCOMES]
    won = sum(1 for r in complete if r["run"]["outcome"] == "won")
    n = len(complete)
    boss3_reached = sum(1 for r in complete if r["boss_entries"][2])
    return dict(
        total=len(runs),
        complete=n,
        won=won,
        win_rate_pp=(100.0 * won / n) if n else 0.0,
        boss3_reached=boss3_reached,
        boss3_rate_pp=(100.0 * won / boss3_reached) if boss3_reached else 0.0,
    )


@torch.inference_mode()
def evaluate_greedy_validation(
    pool: SearchEnginePool,
    model: EntityStudent,
    a10_seeds: list[str],
    a0_seeds: list[str],
) -> dict:
    model.eval()
    r10 = play_games_with_puct(pool, a10_seeds, model, None, ascension=10, cfg=PuctConfig(enabled=False))
    r0 = play_games_with_puct(pool, a0_seeds, model, None, ascension=0, cfg=PuctConfig(enabled=False))
    return dict(a10=summarize_runs(r10), a0=summarize_runs(r0))


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--policy", type=Path, default=fcol.DEFAULT_POLICY)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true")
    cli = p.parse_args()

    out_root = cli.out_root or fcol.default_out_root(cli.round)
    corpus_root = out_root / "corpus"
    train_dir = out_root / "distill"
    train_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = train_dir / f"Unified-A0A10-SD{int(cli.round)}-128x4.pt"

    cfg = dict(SMOKE_CFG if cli.smoke else DEFAULT_CFG)
    if cli.updates > 0:
        cfg["updates"] = int(cli.updates)
    if cli.lr > 0:
        cfg["lr"] = float(cli.lr)
    if cli.eval_every > 0:
        cfg["eval_every"] = int(cli.eval_every)

    ns = verify_flywheel_disjoint(cli.round, fcol.prior_seed_sets())
    _, rt = setup_v115_runtime(
        cli.device,
        envs=cli.envs,
        require_exact_engine_sha=not cli.allow_rebuilt_engine,
    )
    device = torch.device(cli.device)

    # Load all available Stage 1 policy shards.
    corpus = WeightedFlywheelCorpus()
    shard_paths = sorted(corpus_root.glob("*/policy_shard.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No policy_shard.pt files found under {corpus_root}")
    strata_counts = Counter()
    for sp in shard_paths:
        tag = f"{sp.parent.name}/{sp.name}"
        strata_counts.update(corpus.add_shard(tag, sp))
    quota = corpus.resolve_quota(cfg["batch_size"])
    print(f"[distill] Loaded {len(shard_paths)} shards: counts={dict(strata_counts)} quota={quota}", flush=True)

    # Load warm-start policy and frozen KL reference.
    ref_model, ref_ck = load_entity_checkpoint(cli.policy, vocab_sha=V115_VOCAB_SHA)
    ref_model.to(device).eval().requires_grad_(False)
    policy, _ = load_entity_checkpoint(cli.policy, vocab_sha=V115_VOCAB_SHA)
    policy.to(device).train().requires_grad_(True)
    base_pol_sha = file_sha256(cli.policy)

    summary_path = train_dir / "summary.json"
    if summary_path.exists() and best_model_path.exists() and not cli.force:
        prev = read_json(summary_path)
        if (
            prev.get("init_policy_sha256") == base_pol_sha
            and prev.get("best_policy_sha256") == file_sha256(best_model_path)
        ):
            print(
                f"[distill] Already complete & SHA-verified (best_upd={prev['best_update']}, "
                f"A10={prev['best']['a10']['win_rate_pp']:.2f}%), skipping.",
                flush=True,
            )
            return

    plan = dict(
        schema="puct-flywheel-self-distill-v1",
        round=int(cli.round),
        smoke=bool(cli.smoke),
        runtime=rt,
        init_policy=dict(path=str(cli.policy), sha256=base_pol_sha),
        shards=corpus.shard_hashes,
        strata_counts=dict(strata_counts),
        quota=quota,
        cfg=cfg,
    )
    a10_val_seeds = ns["gate_a10"][: (4 if cli.smoke else len(ns["gate_a10"]))]
    a0_val_seeds = ns["valid_a0"][: (4 if cli.smoke else len(ns["valid_a0"]))]

    opt = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(int(cfg["rng"]))

    def _save_best(upd: int, val_rec: dict) -> None:
        meta = dict(
            arm=f"UnifiedA0A10_SD{int(cli.round)}_128x4",
            vocab_sha256=V115_VOCAB_SHA,
            source=f"puct-flywheel-r{int(cli.round)}-self-distill",
            parent_policy_sha256=base_pol_sha,
            update=int(upd),
            val_a10=val_rec["a10"],
            val_a0=val_rec["a0"],
            cfg=cfg,
        )
        save_entity_checkpoint(best_model_path, policy, meta)

    with managed_run(train_dir), SearchEnginePool(cli.envs) as pool:
        if cli.force:
            write_json(train_dir / "manifest.json", plan)
        else:
            bind_manifest(train_dir, plan)
        write_progress(train_dir, "val-base", 0, cfg["updates"], "running")

        # Baseline upd=0 validation (reuse gate cache for A10 if matching!).
        gate_cache = out_root / "gate" / "policy_baseline_cache.json"
        if gate_cache.exists():
            gc = read_json(gate_cache)
            if gc.get("policy_sha256") == base_pol_sha and gc.get("seeds") == a10_val_seeds:
                a10_base = summarize_runs(gc["runs"])
                r0_base = play_games_with_puct(pool, a0_val_seeds, ref_model, None, ascension=0, cfg=PuctConfig(enabled=False))
                base_val = dict(a10=a10_base, a0=summarize_runs(r0_base))
            else:
                base_val = evaluate_greedy_validation(pool, ref_model, a10_val_seeds, a0_val_seeds)
        else:
            base_val = evaluate_greedy_validation(pool, ref_model, a10_val_seeds, a0_val_seeds)

        base_a10_pp = base_val["a10"]["win_rate_pp"]
        base_a0_pp = base_val["a0"]["win_rate_pp"]
        history = [
            dict(
                update=0,
                a10=base_val["a10"],
                a0=base_val["a0"],
                anchor_kl=0.0,
                boss_kl=0.0,
                accepted=True,
                is_best=True,
            )
        ]
        best_upd = 0
        best_key = (base_val["a10"]["won"], base_val["a0"]["won"], 0.0)
        _save_best(0, base_val)
        print(
            f"[val upd=   0] A10={base_val['a10']['won']:3d}/{base_val['a10']['complete']:3d} "
            f"({base_a10_pp:5.2f}%, Boss3={base_val['a10']['boss3_rate_pp']:5.2f}%) | "
            f"A0={base_val['a0']['won']:3d}/{base_val['a0']['complete']:3d} ({base_a0_pp:5.2f}%) *BASE*",
            flush=True,
        )

        win_ce, win_bkl, win_akl, win_n = 0.0, 0.0, 0.0, 0
        t_seg = time.perf_counter()

        for upd in range(1, cfg["updates"] + 1):
            policy.train()
            lr_now = cosine_lr(upd - 1, cfg["updates"], cfg["warmup_updates"], cfg["lr"], cfg["min_lr"])
            for g in opt.param_groups:
                g["lr"] = lr_now

            items, w_vec, kl_vec, anch_mask = corpus.sample_batch(rng, quota, cfg)
            # Pack with per-example metadata and sort by token length for tight padding + microbatching.
            packed = [
                (pos, tgt, float(w_vec[idx]), float(kl_vec[idx]), bool(anch_mask[idx]))
                for idx, (pos, tgt) in enumerate(items)
            ]
            packed.sort(key=lambda x: len(x[0].tok_ints))
            total_w = float(sum(x[2] for x in packed))
            denom = max(1.0, total_w)

            opt.zero_grad(set_to_none=True)
            batch_ce_sum = 0.0
            batch_akl_sum, batch_akl_n = 0.0, 0
            batch_bkl_sum, batch_bkl_n = 0.0, 0

            for mb in iter_microbatches(packed, max_items=64):
                mb_items = [(x[0], x[1], "") for x in mb]
                mb_w = torch.tensor([x[2] for x in mb], dtype=torch.float32, device=device)
                mb_kl = torch.tensor([x[3] for x in mb], dtype=torch.float32, device=device)
                mb_anch = torch.tensor([x[4] for x in mb], dtype=torch.bool, device=device)
                batch_tensors, targets = collate_labeled(mb_items, device)
                cand_mask = batch_tensors[-1]

                logits = policy(*batch_tensors)
                logits = logits.masked_fill(~cand_mask, -1e9)
                log_p = F.log_softmax(logits, dim=-1)

                with torch.no_grad():
                    ref_logits = ref_model(*batch_tensors)
                    ref_logits = ref_logits.masked_fill(~cand_mask, -1e9)
                    ref_log_p = F.log_softmax(ref_logits, dim=-1)
                    ref_p = ref_log_p.exp() * cand_mask.float()

                ce_per = -(targets * log_p).masked_fill(~cand_mask, 0.0).sum(dim=-1)
                kl_per = (ref_p * (ref_log_p - log_p)).masked_fill(~cand_mask, 0.0).sum(dim=-1).clamp(min=0.0)

                mb_loss = (mb_w * ce_per + mb_kl * kl_per).sum() / denom
                mb_loss.backward()

                batch_ce_sum += float(ce_per.detach().sum().item())
                if mb_anch.any():
                    batch_akl_sum += float(kl_per.detach()[mb_anch].sum().item())
                    batch_akl_n += int(mb_anch.sum().item())
                if (~mb_anch).any():
                    batch_bkl_sum += float(kl_per.detach()[~mb_anch].sum().item())
                    batch_bkl_n += int((~mb_anch).sum().item())

            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg["grad_clip"]))
            opt.step()

            win_ce += batch_ce_sum / max(1, len(packed))
            if batch_akl_n > 0:
                win_akl += batch_akl_sum / batch_akl_n
            if batch_bkl_n > 0:
                win_bkl += batch_bkl_sum / batch_bkl_n
            win_n += 1

            if upd % cfg["eval_every"] == 0 or upd == cfg["updates"]:
                dt_tr = time.perf_counter() - t_seg
                avg_ce = win_ce / max(1, win_n)
                avg_akl = win_akl / max(1, win_n)
                avg_bkl = win_bkl / max(1, win_n)
                win_ce = win_akl = win_bkl = 0.0
                win_n = 0

                t_v = time.perf_counter()
                val_res = evaluate_greedy_validation(pool, policy, a10_val_seeds, a0_val_seeds)
                dt_v = time.perf_counter() - t_v
                a10_pp = val_res["a10"]["win_rate_pp"]
                a0_pp = val_res["a0"]["win_rate_pp"]
                a0_ok = a0_pp >= (base_a0_pp - float(cfg["a0_max_drop_pp"]))
                cand_key = (val_res["a10"]["won"], val_res["a0"]["won"], -avg_akl)
                is_best = bool(a0_ok and cand_key > best_key)
                if is_best:
                    best_key = cand_key
                    best_upd = upd
                    _save_best(upd, val_res)
                rec = dict(
                    update=upd,
                    lr=lr_now,
                    ce=round(avg_ce, 5),
                    anchor_kl=round(avg_akl, 5),
                    boss_kl=round(avg_bkl, 5),
                    a10=val_res["a10"],
                    a0=val_res["a0"],
                    accepted=a0_ok,
                    is_best=is_best,
                )
                history.append(rec)
                mark = " *NEW BEST*" if is_best else ("" if a0_ok else " [A0-GUARD]")
                print(
                    f"[val upd={upd:4d}] ce={avg_ce:.4f} aKL={avg_akl:.4f} bKL={avg_bkl:.4f} | "
                    f"A10={val_res['a10']['won']:3d}/{val_res['a10']['complete']:3d} "
                    f"({a10_pp:5.2f}%, {a10_pp - base_a10_pp:+5.2f} pp, Boss3={val_res['a10']['boss3_rate_pp']:5.2f}%) | "
                    f"A0={val_res['a0']['won']:3d}/{val_res['a0']['complete']:3d} ({a0_pp:5.2f}%) "
                    f"t={dt_tr:.1f}+{dt_v:.1f}s{mark}",
                    flush=True,
                )
                write_progress(train_dir, "distilling", upd, cfg["updates"], "running")
                t_seg = time.perf_counter()

        best_rec = [h for h in history if h["update"] == best_upd][-1]
        summary = dict(
            schema="puct-flywheel-self-distill-summary-v1",
            round=int(cli.round),
            init_policy_sha256=base_pol_sha,
            best_policy_path=str(best_model_path),
            best_policy_sha256=file_sha256(best_model_path),
            best_update=best_upd,
            improved=bool(best_upd > 0),
            baseline=history[0],
            best=best_rec,
            strata_counts=dict(strata_counts),
            quota=quota,
            cfg=cfg,
            history=history,
        )
        write_json(train_dir / "summary.json", summary)
        write_progress(train_dir, "complete", cfg["updates"], cfg["updates"], "complete")
        print(
            f"[SELF-DISTILL COMPLETE] best_upd={best_upd} | "
            f"A10: {base_a10_pp:.2f}% -> {best_rec['a10']['win_rate_pp']:.2f}% "
            f"({best_rec['a10']['win_rate_pp'] - base_a10_pp:+.2f} pp) | "
            f"A0: {base_a0_pp:.2f}% -> {best_rec['a0']['win_rate_pp']:.2f}% | "
            f"saved={best_model_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
