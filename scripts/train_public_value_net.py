"""Stage 1B: Train strictly-NoSL multi-task Public Value Network `V_phi(o_t)` (100% teacher-free).

Warm-starts the 128x4 Entity Attention trunk from `Unified-A0A10-R2-128x4.pt` and
fine-tunes end-to-end on the self-play value corpus (`scripts/collect_value_corpus.py`)
with 4 calibrated empirical heads:
  - `win_run` (primary BCE, weight 1.0)
  - `win_combat` (masked BCE, weight 0.35)
  - `exit_hp` (masked SmoothL1 on sigmoid, weight 0.35)
  - `reach_next` (BCE, weight 0.25)

Balanced stratified sampling guarantees uniform coverage across A10/A0, Acts 1-3,
and Strategic / Normal / Elite / Boss screens; selects best checkpoint by held-out
A10 macro BCE (with full ECE & AUROC diagnostics).
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_value_corpus as vcol
from sts2_rl.local_core import (
    assert_disjoint_seeds,
    bind_manifest,
    canonical_sha256,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    save_pt,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from sts2_rl.value_net import (
    ContiguousValueShard,
    EntityValueNet,
    collate_states,
    compute_calibration_metrics,
    save_value_checkpoint,
    validate_value_shard,
)


TRAIN_OUT = vcol.OUT_ROOT / "training-v2"
MODEL_PATH = TRAIN_OUT / "PublicValue-128x4.pt"

DEFAULT_CFG = dict(
    architecture="attention",
    width=128,
    layers=4,
    dropout=0.25,
    freeze_trunk_steps=512,
    updates=3072,
    batch_size=256,
    head_lr=1.0e-3,
    head_finetune_lr=1.5e-4,
    head_min_lr=2.0e-5,
    trunk_lr=1.0e-5,
    trunk_min_lr=2.0e-6,
    weight_decay=2.0e-2,
    label_smoothing=0.02,
    grad_clip=1.0,
    w_win_run=1.0,
    w_win_combat=0.35,
    w_exit_hp=0.35,
    w_reach_next=0.25,
    eval_every=256,
    save_every=512,
    rng=20270921,
)

SMOKE_CFG = dict(
    DEFAULT_CFG,
    freeze_trunk_steps=16,
    updates=48,
    batch_size=64,
    eval_every=16,
    save_every=24,
)

# Balanced 10-stratum minibatch quota (sum = 256: 75% A10 / 25% A0; heavy Strategic & Act 3 Boss!).
STRATA_QUOTA = {
    "a10_strat_act1": 28,
    "a10_strat_act2": 28,
    "a10_strat_act3": 24,
    "a10_normal": 20,
    "a10_elite": 32,
    "a10_boss_act1_2": 24,
    "a10_boss_act3": 36,
    "a0_strat": 24,
    "a0_combat": 20,
    "a0_boss_elite": 20,
}


def classify_value_state(asc: int, act0: int, room: int) -> str:
    if asc >= 10:
        if room == 0:
            if act0 == 0:
                return "a10_strat_act1"
            if act0 == 1:
                return "a10_strat_act2"
            return "a10_strat_act3"
        if room == 3:
            return "a10_boss_act3" if act0 >= 2 else "a10_boss_act1_2"
        if room == 2:
            return "a10_elite"
        return "a10_normal"
    if room == 0:
        return "a0_strat"
    if room in (2, 3):
        return "a0_boss_elite"
    return "a0_combat"


class StratifiedValueCorpus:
    def __init__(self) -> None:
        self.shards: list[ContiguousValueShard] = []
        self.strata: dict[str, list[tuple[int, int]]] = {}
        self.seeds: set[str] = set()
        self.shard_hashes: dict[str, str] = {}

    def add_shard(self, tag: str, path: Path, allowed_seeds: set[str]) -> Counter:
        self.shard_hashes[tag] = file_sha256(path)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        sh = validate_value_shard(blob)
        shard_idx = len(self.shards)
        counts = Counter()
        kept = False
        acts = sh.headers[:, 6].tolist()
        ascs = sh.ascensions.tolist()
        rms = sh.rooms.tolist()
        for i, seed in enumerate(sh.seed_ids):
            if seed not in allowed_seeds:
                continue
            st = classify_value_state(ascs[i], acts[i], rms[i])
            self.strata.setdefault(st, []).append((shard_idx, i))
            self.seeds.add(seed)
            counts[st] += 1
            kept = True
        if kept:
            self.shards.append(sh)
        return counts

    def sample_batch(self, rng: np.random.Generator, quota: dict[str, int]):
        items = []
        for stratum, k in quota.items():
            pool = self.strata.get(stratum)
            if not pool:
                raise ValueError(f"Empty value stratum: {stratum}")
            picks = rng.integers(0, len(pool), size=k)
            for p in picks.tolist():
                si, ei = pool[p]
                items.append(self.shards[si].get(ei))
        return items

    def summary(self) -> dict:
        return dict(
            shards=len(self.shards),
            unique_seeds=len(self.seeds),
            total_states=sum(len(v) for v in self.strata.values()),
            strata={k: len(v) for k, v in sorted(self.strata.items())},
        )


def load_value_corpora(corpus_root: Path, smoke: bool) -> tuple[StratifiedValueCorpus, StratifiedValueCorpus, dict]:
    train = StratifiedValueCorpus()
    valid = StratifiedValueCorpus()
    tr_seeds = set(vcol.A10_TRAIN_SEEDS) | set(vcol.A0_TRAIN_SEEDS)
    va_seeds = set(vcol.A10_VALID_SEEDS) | set(vcol.A0_VALID_SEEDS)

    parts = ["a10_part0", "a0_part0"] if smoke else list(vcol.PARTS.keys())
    for part in parts:
        pdir = corpus_root / part
        sm = read_json(pdir / "summary.json")
        if sm.get("status") != "complete":
            raise ValueError(f"Incomplete value corpus part: {pdir}")
        for fname, exp_sha in sorted(sm["hashes"].items()):
            fpath = pdir / fname
            if file_sha256(fpath) != exp_sha:
                raise ValueError(f"Corrupted shard hash: {fpath}")
            tag = f"{part}/{fname}"
            train.add_shard(tag, fpath, tr_seeds)
            valid.add_shard(tag, fpath, va_seeds)

    assert_disjoint_seeds(
        train.seeds,
        valid.seeds,
        vcol.MPC_CALIB_SEEDS,
        vcol.MPC_A10_EVAL_SEEDS,
        vcol.MPC_A0_EVAL_SEEDS,
    )
    stats = dict(
        train=train.summary(),
        validation=valid.summary(),
        corpus_digest=canonical_sha256(dict(train=train.shard_hashes, valid=valid.shard_hashes)),
    )
    return train, valid, stats


def scaled_quota(batch_size: int) -> dict[str, int]:
    base_sum = sum(STRATA_QUOTA.values())
    if batch_size == base_sum:
        return dict(STRATA_QUOTA)
    out = {k: max(1, int(round(v * batch_size / base_sum))) for k, v in STRATA_QUOTA.items()}
    return out


def lrs_at(step: int, cfg: dict) -> tuple[float, float, bool]:
    """Return `(trunk_lr, head_lr, trunk_frozen)` for 2-stage anti-overfitting schedule."""
    fz = int(cfg["freeze_trunk_steps"])
    if step < fz:
        t = step / max(1, fz - 1) if fz > 1 else 1.0
        hlr = float(cfg["head_finetune_lr"]) + 0.5 * (float(cfg["head_lr"]) - float(cfg["head_finetune_lr"])) * (1.0 + math.cos(math.pi * t))
        return 0.0, hlr, True
    rem = max(1, int(cfg["updates"]) - fz)
    t = min(1.0, (step - fz) / max(1, rem - 1))
    cos = 0.5 * (1.0 + math.cos(math.pi * t))
    tlr = float(cfg["trunk_min_lr"]) + (float(cfg["trunk_lr"]) - float(cfg["trunk_min_lr"])) * cos
    hlr = float(cfg["head_min_lr"]) + (float(cfg["head_finetune_lr"]) - float(cfg["head_min_lr"])) * cos
    return tlr, hlr, False


def _micro_split(items, *, max_items: int = 64, max_cells: int = 2_500_000):
    grp, longest = [], 0
    for it in items:
        length = len(it[0].tok_ints)
        prop = max(longest, length)
        if grp and (len(grp) >= max_items or (len(grp) + 1) * (prop ** 2) > max_cells):
            yield grp
            grp, longest = [], 0
        grp.append(it)
        longest = max(longest, length)
    if grp:
        yield grp


def compute_multitask_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, cfg: dict) -> tuple[torch.Tensor, dict]:
    eps = float(cfg.get("label_smoothing", 0.0))
    def _smooth(y: torch.Tensor) -> torch.Tensor:
        return y * (1.0 - 2.0 * eps) + eps if eps > 0 else y

    # Head 0: win_run (always valid)
    l_run = F.binary_cross_entropy_with_logits(logits[:, 0], _smooth(targets[:, 0]))
    # Head 1: win_combat (masked)
    m_c = masks[:, 1]
    if m_c.sum() > 0:
        l_comb = (F.binary_cross_entropy_with_logits(logits[:, 1], _smooth(targets[:, 1]), reduction="none") * m_c).sum() / m_c.sum()
    else:
        l_comb = torch.zeros((), device=logits.device)
    # Head 2: exit_hp_frac (masked to won combats)
    m_hp = masks[:, 2]
    if m_hp.sum() > 0:
        pred_hp = torch.sigmoid(logits[:, 2])
        l_hp = (F.smooth_l1_loss(pred_hp, targets[:, 2], beta=0.1, reduction="none") * m_hp).sum() / m_hp.sum()
    else:
        l_hp = torch.zeros((), device=logits.device)
    # Head 3: reach_next_act (always valid)
    l_next = F.binary_cross_entropy_with_logits(logits[:, 3], _smooth(targets[:, 3]))

    total = (
        float(cfg["w_win_run"]) * l_run
        + float(cfg["w_win_combat"]) * l_comb
        + float(cfg["w_exit_hp"]) * l_hp
        + float(cfg["w_reach_next"]) * l_next
    )
    return total, dict(
        win_run_bce=float(l_run.item()),
        win_combat_bce=float(l_comb.item()),
        exit_hp_l1=float(l_hp.item()),
        reach_next_bce=float(l_next.item()),
    )


@torch.inference_mode()
def evaluate_value_validation(
    valid: StratifiedValueCorpus,
    model: EntityValueNet,
    device: str,
    *,
    max_per_stratum: int = 8192,
) -> dict:
    model.eval()
    results = {}
    rng = np.random.default_rng(20270999)
    for stratum in sorted(valid.strata):
        pool = valid.strata[stratum]
        if len(pool) > max_per_stratum:
            picks = rng.choice(len(pool), size=max_per_stratum, replace=False)
            chosen = [pool[i] for i in picks.tolist()]
        else:
            chosen = pool
        items = [valid.shards[si].get(ei) for si, ei in chosen]
        probs_run, labels_run = [], []
        probs_comb, labels_comb = [], []
        for grp in _micro_split(items, max_items=128, max_cells=4_000_000):
            states = [x[0] for x in grp]
            tgts = torch.stack([x[1] for x in grp])
            msks = torch.stack([x[2] for x in grp])
            p = model.predict_probs(states, device)
            probs_run.append(p[:, 0])
            labels_run.append(tgts[:, 0].numpy())
            cm = msks[:, 1].numpy() > 0.5
            if cm.any():
                probs_comb.append(p[cm, 1])
                labels_comb.append(tgts.numpy()[cm, 1])
        m_run = compute_calibration_metrics(np.concatenate(probs_run), np.concatenate(labels_run))
        if probs_comb:
            m_comb = compute_calibration_metrics(np.concatenate(probs_comb), np.concatenate(labels_comb))
            m_run["combat_bce"] = m_comb["bce"]
            m_run["combat_auroc"] = m_comb["auroc"]
        results[stratum] = m_run

    a10_keys = [k for k in results if k.startswith("a10_")]
    a0_keys = [k for k in results if k.startswith("a0_")]

    def _macro(keys):
        if not keys:
            return dict(bce=0.0, brier=0.0, ece=0.0, auroc=0.0)
        aucs = [results[k]["auroc"] for k in keys if results[k]["auroc"] is not None]
        return dict(
            bce=float(np.mean([results[k]["bce"] for k in keys])),
            brier=float(np.mean([results[k]["brier"] for k in keys])),
            ece=float(np.mean([results[k]["ece"] for k in keys])),
            auroc=float(np.mean(aucs)) if aucs else None,
        )

    results["_macro_a10"] = _macro(a10_keys)
    results["_macro_a0"] = _macro(a0_keys)
    results["_macro"] = _macro(a10_keys + a0_keys)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    out_dir = vcol.OUT_ROOT / "smoke" / "training" if opt.smoke else TRAIN_OUT
    corpus_root = vcol.OUT_ROOT / "smoke" / "corpus" if opt.smoke else vcol.CORPUS_ROOT
    cfg = dict(SMOKE_CFG if opt.smoke else DEFAULT_CFG)
    if opt.updates is not None:
        cfg["updates"] = int(opt.updates)

    _args, info = setup_v115_runtime(
        "cuda",
        envs=1,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    train_corp, valid_corp, ds_stats = load_value_corpora(corpus_root, opt.smoke)
    policy, _ = load_entity_checkpoint(
        vcol.POLICY_PATH,
        expected_sha=vcol.POLICY_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=vcol.POLICY_ARM,
    )

    quota = {k: v for k, v in scaled_quota(cfg["batch_size"]).items() if k in train_corp.strata}
    plan = dict(
        schema="public-value-train-v1",
        teacher_used=False,
        smoke=bool(opt.smoke),
        runtime=info,
        cfg=cfg,
        strata_quota=quota,
        init_policy_sha256=vcol.POLICY_SHA,
        corpus_digest=ds_stats["corpus_digest"],
        trainer=file_sha256(Path(__file__)),
        value_core=file_sha256(ROOT / "sts2_rl/value_net.py"),
    )

    model_path = out_dir / "PublicValue-128x4.pt"
    latest_path = out_dir / "latest.pt"

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            print("Already complete:", read_json(summary_path)["best"], flush=True)
            return

        torch.manual_seed(cfg["rng"])
        device = "cuda"
        model = EntityValueNet(
            cfg["architecture"],
            width=cfg["width"],
            layers=cfg["layers"],
            dropout=cfg["dropout"],
        )
        n_loaded = model.load_policy_trunk(policy)
        model = model.to(device)
        del policy
        head_params = list(model.val_mlp.parameters()) + list(model.heads.parameters())
        head_ids = {id(p) for p in head_params}
        trunk_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [
                dict(params=trunk_params, lr=0.0, weight_decay=cfg["weight_decay"]),
                dict(params=head_params, lr=cfg["head_lr"], weight_decay=cfg["weight_decay"]),
            ]
        )
        rng = np.random.default_rng(cfg["rng"])

        step = 0
        history = []
        best_a10_bce = float("inf")
        best_info = None

        if latest_path.exists():
            st = torch.load(latest_path, map_location="cpu", weights_only=False)
            if st.get("plan") != plan:
                raise ValueError("Resume checkpoint plan mismatch")
            model.load_state_dict(st["model"], strict=True)
            optimizer.load_state_dict(st["optimizer"])
            step = int(st["step"])
            history = list(st["history"])
            best_a10_bce = float(st["best_a10_bce"])
            best_info = st.get("best_info")
            rng.bit_generator.state = st["rng_state"]
            print(f"[resume] step {step}/{cfg['updates']} (best A10 BCE={best_a10_bce:.4f})", flush=True)

        print(
            f"[init] EntityValueNet params={sum(p.numel() for p in model.parameters()):,} "
            f"(warm-started {n_loaded} trunk tensors from R2) | "
            f"train={ds_stats['train']['total_states']:,} states ({ds_stats['train']['unique_seeds']} seeds) | "
            f"val={ds_stats['validation']['total_states']:,} states ({ds_stats['validation']['unique_seeds']} seeds)",
            flush=True,
        )

        write_progress(out_dir, "train-value", step, cfg["updates"])
        t0 = monotonic()
        ema_bce = None

        for s in range(step, cfg["updates"]):
            cur_tlr, cur_hlr, frozen = lrs_at(s, cfg)
            optimizer.param_groups[0]["lr"] = cur_tlr
            optimizer.param_groups[1]["lr"] = cur_hlr
            for p in trunk_params:
                p.requires_grad_(not frozen)
            items = train_corp.sample_batch(rng, quota)
            items.sort(key=lambda x: len(x[0].tok_ints))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            n_batch = len(items)
            run_bce_sum = 0.0
            for grp in _micro_split(items, max_items=64, max_cells=2_500_000):
                states = [x[0] for x in grp]
                tgts = torch.stack([x[1] for x in grp]).to(device)
                msks = torch.stack([x[2] for x in grp]).to(device)
                batch = tuple(t.to(device) for t in collate_states(states))
                logits = model(*batch)
                loss, parts = compute_multitask_loss(logits, tgts, msks, cfg)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite value training loss")
                (loss * (len(grp) / n_batch)).backward()
                run_bce_sum += parts["win_run_bce"] * len(grp)
            active_params = head_params if frozen else list(model.parameters())
            nn.utils.clip_grad_norm_(active_params, cfg["grad_clip"], error_if_nonfinite=True)
            optimizer.step()

            mb_bce = run_bce_sum / max(1, n_batch)
            ema_bce = mb_bce if ema_bce is None else 0.98 * ema_bce + 0.02 * mb_bce

            done = s + 1
            if done % cfg["eval_every"] == 0 or done == cfg["updates"]:
                val = evaluate_value_validation(valid_corp, model, device, max_per_stratum=1024 if opt.smoke else 8192)
                m10 = val["_macro_a10"]
                m0 = val["_macro_a0"]
                is_best = m10["bce"] < best_a10_bce
                if is_best:
                    best_a10_bce = m10["bce"]
                    best_sha = save_value_checkpoint(
                        model_path,
                        model,
                        dict(
                            teacher_used=False,
                            vocab_sha256=info["vocab_sha256"],
                            init_policy_sha256=vcol.POLICY_SHA,
                            step=done,
                            trunk_frozen=frozen,
                            val_a10_macro=m10,
                            val_a0_macro=m0,
                            train_seeds=sorted(train_corp.seeds),
                            validation_seeds=sorted(valid_corp.seeds),
                        ),
                    )
                    best_info = dict(step=done, sha256=best_sha, trunk_frozen=frozen, a10_macro=m10, a0_macro=m0, per_stratum=val)
                history.append(dict(step=done, trunk_lr=cur_tlr, head_lr=cur_hlr, frozen=frozen, ema_bce=ema_bce, validation=val, is_best=is_best))
                tag = " *BEST*" if is_best else ""
                phase = "FRZ" if frozen else "FT "
                print(
                    f"[step {done:4d}/{cfg['updates']} {phase}] tlr={cur_tlr:.1e} hlr={cur_hlr:.1e} emaBCE={ema_bce:.4f} | "
                    f"val A10: BCE={m10['bce']:.4f} Brier={m10['brier']:.4f} ECE={m10['ece']:.4f} AUROC={m10['auroc']:.4f} | "
                    f"A0: BCE={m0['bce']:.4f} AUROC={m0['auroc'] or 0:.4f} | {(monotonic()-t0)/60:.1f}m{tag}",
                    flush=True,
                )

            if done % cfg["save_every"] == 0 or done == cfg["updates"]:
                save_pt(
                    latest_path,
                    dict(
                        plan=plan,
                        step=done,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        history=history,
                        best_a10_bce=best_a10_bce,
                        best_info=best_info,
                        rng_state=rng.bit_generator.state,
                    ),
                )
                write_progress(out_dir, "train-value", done, cfg["updates"])

        summary = dict(
            status="complete",
            teacher_used=False,
            plan=plan,
            dataset=ds_stats,
            parameters=int(sum(p.numel() for p in model.parameters())),
            best=best_info,
            final_validation=history[-1]["validation"],
            history=history,
            elapsed_s=monotonic() - t0,
        )
        write_json(summary_path, summary)
        write_progress(out_dir, "complete", cfg["updates"], cfg["updates"], status="complete")
        print(
            f"[DONE] PublicValue-128x4 trained in {(monotonic()-t0)/60:.1f}m | "
            f"best step={best_info['step']} (frozen={best_info['trunk_frozen']}) "
            f"A10 BCE={best_info['a10_macro']['bce']:.4f} "
            f"AUROC={best_info['a10_macro']['auroc']:.4f} ECE={best_info['a10_macro']['ece']:.4f} "
            f"sha={best_info['sha256'][:12]}",
            flush=True,
        )
        for k, m in sorted(best_info["per_stratum"].items()):
            if k.startswith("_"):
                continue
            c_auc = f" combAUC={m['combat_auroc']:.3f}" if "combat_auroc" in m and m["combat_auroc"] is not None else ""
            print(
                f"  {k:16s}: BCE={m['bce']:.4f} Brier={m['brier']:.4f} ECE={m['ece']:.4f} "
                f"AUROC={(m['auroc'] or 0):.4f}{c_auc}",
                flush=True,
            )


if __name__ == "__main__":
    main()
