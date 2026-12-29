"""Teacher-free online Self-Play Expert Iteration v2 (ReST-EM + Exact-Fork DPO).

Warm-starts from `Unified-A0A10-R2-128x4.pt` (56.7% A10 / 95.6% A0 pure forward) and
runs 16 strictly teacher-free iterative self-play rounds on brand-new `RL2*` seeds:
  - Per iteration: 128 fresh A10 seeds x 4 (1 greedy + 3 dedup focused-fork)
                 + 32 fresh A0 anchor seeds x 2 (1 greedy + 1 dedup focused-fork)
                 = 576 complete games/iter (9,216 games total, ZERO teacher!)
  - Soft-target ReST-EM on winning split-seed trajectories (upweighted on Greedy-LOST
    -> Fork-WON counterfactual flips) + Exact-State First-Divergence DPO + Dual KL
    anchor (50% init R2 + 50% previous iteration) on A10 & A0.
  - Greedy validation on 256 A10 (`RL2V`) + 256 A0 (`RL2Q`) after EVERY iteration
    with soft rollback guard preventing any downward drift or A0 forgetting.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import sys
from time import monotonic

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_a10_unified as r1_eval
from scripts import study_entity_architecture as arch
from scripts import train_a10_teacher_free_ppo as rl1
from sts2_rl.local_core import (
    RUNS,
    TOLERANCE,
    assert_disjoint_seeds,
    bind_manifest,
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
from sts2_rl.teacher_free_rest import (
    DpoForkPair,
    RestSample,
    extract_wave_dataset,
    rest_dpo_update_epoch,
    rollout_selfplay_wave,
)


OUT_ROOT = RUNS / "local-a10-teacher-free-rest-v2"
TRAIN_OUT = OUT_ROOT / "training"

INIT_MODEL_PATH = rl1.INIT_MODEL_PATH
INIT_MODEL_SHA = rl1.INIT_MODEL_SHA
INIT_MODEL_ARM = rl1.INIT_MODEL_ARM

# Brand-new strictly disjoint `RL2*` seed namespaces (zero overlap with historical + RL v1).
A10_TRAIN_SEEDS = [f"RL2T{i:06X}" for i in range(4096)]
A0_TRAIN_SEEDS = [f"RL2A{i:06X}" for i in range(1024)]
A10_VAL_SEEDS = [f"RL2V{i:06X}" for i in range(256)]
A0_VAL_SEEDS = [f"RL2Q{i:06X}" for i in range(256)]
A10_EVAL_SEEDS = [f"RL2E{i:06X}" for i in range(1024)]
A0_EVAL_SEEDS = [f"RL2C{i:06X}" for i in range(1024)]
EXTRA_PROBE_SEEDS = [f"RLPK{i:06X}" for i in range(64)]

DEFAULT_CFG = dict(
    arm="UnifiedA0A10_RL2_128x4",
    iterations=16,
    a10_seeds_per_iter=128,
    a10_group_size=4,  # 1 greedy + 3 dedup focused-fork
    a0_seeds_per_iter=32,
    a0_group_size=2,   # 1 greedy + 1 dedup focused-fork
    wave_seeds=32,     # flush raw runs every 32 seeds -> <250 MB RAM
    p_max_thresh=0.65,
    min_group_p=0.20,
    top_k=3,
    temp=0.80,
    alpha_flip_fork=0.35,
    alpha_flip_post=0.12,
    alpha_win_fork=0.20,
    alpha_a0_flip=0.35,
    post_stride=3,
    a10_anchor_stride=6,
    a0_anchor_stride=2,
    anchor_weight_a10=0.75,
    anchor_weight_a0=1.00,
    epochs=2,
    batch_size=256,
    dpo_batch_size=32,
    dpo_beta=0.30,
    dpo_weight=0.12,
    init_anchor_mix=0.50,
    lr=1.5e-5,
    min_lr=4.0e-6,
    weight_decay=1e-4,
    max_grad_norm=0.5,
    rollback_a10_drop_pp=2.0,
    a0_guard_drop_pp=1.5,
    max_decisions=6000,
    rng=20270801,
)

SMOKE_CFG = dict(
    DEFAULT_CFG,
    iterations=2,
    a10_seeds_per_iter=8,
    a10_group_size=3,
    a0_seeds_per_iter=2,
    a0_group_size=2,
    wave_seeds=4,
    epochs=1,
    batch_size=64,
    dpo_batch_size=8,
)


def all_prior_seeds_before_rl2() -> set[str]:
    return (
        rl1.all_prior_seeds_before_rl()
        | set(rl1.A10_TRAIN_SEEDS)
        | set(rl1.A0_TRAIN_SEEDS)
        | set(rl1.A10_VAL_SEEDS)
        | set(rl1.A0_VAL_SEEDS)
        | set(rl1.A10_EVAL_SEEDS)
        | set(rl1.A0_EVAL_SEEDS)
        | set(EXTRA_PROBE_SEEDS)
    )


def iter_seed_slices(iter_idx: int, cfg: dict) -> tuple[list[str], list[str]]:
    na10 = int(cfg["a10_seeds_per_iter"])
    na0 = int(cfg["a0_seeds_per_iter"])
    s10 = A10_TRAIN_SEEDS[iter_idx * na10 : (iter_idx + 1) * na10]
    s0 = A0_TRAIN_SEEDS[iter_idx * na0 : (iter_idx + 1) * na0]
    if len(s10) != na10 or len(s0) != na0:
        raise ValueError(f"Exhausted RL2 seed pool at iter {iter_idx}")
    return s10, s0


def cosine_lr(step: int, total: int, max_lr: float, min_lr: float) -> float:
    if total <= 1:
        return min_lr
    t = min(max(step, 0), total - 1) / (total - 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def export_actor(
    path: Path,
    policy,
    *,
    arm: str,
    vocab_sha: str,
    iteration: int,
    meta_extra: dict,
    used_train_seeds: list[str],
    val_seeds: list[str],
) -> str:
    return save_entity_checkpoint(
        path,
        policy,
        dict(
            arm=arm,
            vocab_sha256=vocab_sha,
            init_sha256=INIT_MODEL_SHA,
            teacher_used=False,
            method="rest_em_exact_fork_dpo_v2",
            iteration=int(iteration),
            train_seeds=sorted(set(used_train_seeds)),
            validation_seeds=sorted(set(val_seeds)),
            **meta_extra,
        ),
    )


def merge_wave_stats(wave_stats: list[dict], wave_metas: list[dict]) -> dict:
    def _merge_bucket(key: str) -> dict:
        c = Counter()
        for ws in wave_stats:
            for k, v in ws[key].items():
                if isinstance(v, int):
                    c[k] += v
        out = dict(c)
        out["greedy_win_pp"] = 100.0 * c["greedy_wins"] / c["greedy_runs"] if c["greedy_runs"] else 0.0
        out["explore_win_pp"] = 100.0 * c["explore_wins"] / c["explore_runs"] if c["explore_runs"] else 0.0
        out["pass_at_k_pp"] = 100.0 * c["pass_at_k"] / c["seeds"] if c["seeds"] else 0.0
        g_losses = c["greedy_runs"] - c["greedy_wins"]
        out["flip_rate_pp"] = 100.0 * c["greedy_loss_flips"] / g_losses if g_losses else 0.0
        return out

    excl = Counter()
    kinds = Counter()
    for ws in wave_stats:
        excl.update(ws["excluded"])
        kinds.update(ws["kinds"])
    m_frames = sum(m["explore_multi_frames"] for m in wave_metas)
    f_frames = sum(m["explore_fork_frames"] for m in wave_metas)
    devs = sum(m["explore_deviations"] for m in wave_metas)
    a10 = _merge_bucket("a10")
    a0 = _merge_bucket("a0")
    tot_exp_games = a10["explore_runs"] + a0["explore_runs"]
    return dict(
        a10=a10,
        a0=a0,
        excluded=dict(excl),
        kinds=dict(kinds),
        rest_samples=sum(ws["rest_samples"] for ws in wave_stats),
        dpo_pairs=sum(ws["dpo_pairs"] for ws in wave_stats),
        fork_rate=f_frames / max(1, m_frames),
        dev_per_explore_game=devs / max(1, tot_exp_games),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16, help="Parallel C# engines (16 safe on 16 GB RAM server)")
    parser.add_argument("--iterations", type=int, default=None, help="Override total outer self-play iterations")
    parser.add_argument("--smoke", action="store_true", help="Fast ~1-2 min end-to-end verification")
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    out_dir = OUT_ROOT / "smoke" / "training" if opt.smoke else TRAIN_OUT
    cfg = deepcopy(SMOKE_CFG if opt.smoke else DEFAULT_CFG)
    if opt.iterations is not None:
        cfg["iterations"] = int(opt.iterations)

    val_a10 = A10_VAL_SEEDS[:8] if opt.smoke else A10_VAL_SEEDS
    val_a0 = A0_VAL_SEEDS[:8] if opt.smoke else A0_VAL_SEEDS

    assert_disjoint_seeds(
        all_prior_seeds_before_rl2(),
        A10_TRAIN_SEEDS,
        A0_TRAIN_SEEDS,
        A10_VAL_SEEDS,
        A0_VAL_SEEDS,
        A10_EVAL_SEEDS,
        A0_EVAL_SEEDS,
    )

    args, info = setup_v115_runtime(
        "cuda",
        envs=opt.envs,
        require_exact_engine_sha=not opt.allow_rebuilt_engine,
    )
    args.out = out_dir

    init_model, init_ck = load_entity_checkpoint(
        INIT_MODEL_PATH,
        expected_sha=INIT_MODEL_SHA,
        vocab_sha=info["vocab_sha256"],
        expected_arm=INIT_MODEL_ARM,
    )
    init_seen = set(init_ck.get("train_seeds", ())) | set(init_ck.get("validation_seeds", ()))
    assert_disjoint_seeds(
        init_seen,
        A10_TRAIN_SEEDS,
        A0_TRAIN_SEEDS,
        A10_VAL_SEEDS,
        A0_VAL_SEEDS,
        A10_EVAL_SEEDS,
        A0_EVAL_SEEDS,
    )

    plan = dict(
        schema="a10-teacher-free-rest-v2",
        smoke=bool(opt.smoke),
        teacher_used=False,
        runtime=info,
        cfg=cfg,
        init_model_sha256=INIT_MODEL_SHA,
        init_model_arm=INIT_MODEL_ARM,
        val_a10_count=len(val_a10),
        val_a0_count=len(val_a0),
        tolerance=TOLERANCE,
        trainer=file_sha256(Path(__file__)),
        rest_core=file_sha256(ROOT / "sts2_rl/teacher_free_rest.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    ckpt_dir = out_dir / "checkpoints"
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "Unified-A0A10-RL2-best.pt"
    final_path = out_dir / "Unified-A0A10-RL2-final.pt"

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            print("Already complete:", read_json(summary_path)["best"], flush=True)
            return

        torch.manual_seed(cfg["rng"])
        device = "cuda"
        init_ref = deepcopy(init_model).to(device).eval().requires_grad_(False)
        policy = deepcopy(init_model).to(device).requires_grad_(True)
        accepted_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        start_iter = 0
        lr_scale = 1.0
        history: list[dict] = []
        validations: list[dict] = []
        best_info: dict | None = None

        if latest_path.exists():
            st = torch.load(latest_path, map_location="cpu", weights_only=False)
            if st.get("plan") != plan:
                raise ValueError("Resume checkpoint plan mismatch")
            policy.load_state_dict(st["policy"], strict=True)
            accepted_state = st["accepted_state"]
            start_iter = int(st["completed_iterations"])
            lr_scale = float(st["lr_scale"])
            history = list(st["history"])
            validations = list(st["validations"])
            best_info = st.get("best_info")
            print(f"[resume] Loaded latest.pt at iter {start_iter}/{cfg['iterations']} (lr_scale={lr_scale:.3f})", flush=True)

        write_progress(out_dir, "teacher-free-rest-v2", start_iter, cfg["iterations"])
        t_start = monotonic()
        used_val = list(val_a10) + list(val_a0)

        with arch.Engines(args, "rest", opt.envs) as engines:
            # Iteration-0 greedy baseline on held-out 256 A10 + 256 A0.
            if not validations:
                v0 = rl1.evaluate_validation_greedy(engines, policy, val_a10, val_a0, opt.envs)
                validations.append(dict(iteration=0, accepted=True, **v0))
                sha0 = export_actor(
                    best_path,
                    policy,
                    arm=cfg["arm"],
                    vocab_sha=info["vocab_sha256"],
                    iteration=0,
                    meta_extra=dict(val_a10_pp=v0["a10"]["win_rate_pp"], val_a0_pp=v0["a0"]["win_rate_pp"]),
                    used_train_seeds=[],
                    val_seeds=used_val,
                )
                best_info = dict(
                    iteration=0,
                    checkpoint=best_path.name,
                    sha256=sha0,
                    val_a10_pp=v0["a10"]["win_rate_pp"],
                    val_a0_pp=v0["a0"]["win_rate_pp"],
                    base_a10_pp=v0["a10"]["win_rate_pp"],
                    base_a0_pp=v0["a0"]["win_rate_pp"],
                )
                print(
                    f"[val iter= 0] A10={v0['a10']['won']}/{v0['a10']['complete']} ({v0['a10']['win_rate_pp']:.2f}%) "
                    f"Act3Boss={v0['a10']['final_win_rate_pp']:.2f}% | "
                    f"A0={v0['a0']['won']}/{v0['a0']['complete']} ({v0['a0']['win_rate_pp']:.2f}%)",
                    flush=True,
                )
                save_pt(
                    latest_path,
                    dict(
                        plan=plan,
                        completed_iterations=0,
                        policy={k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        accepted_state=accepted_state,
                        lr_scale=lr_scale,
                        history=history,
                        validations=validations,
                        best_info=best_info,
                    ),
                )

            base_a0_pp = float(best_info["base_a0_pp"])
            base_a10_pp = float(best_info["base_a10_pp"])

            for it in range(start_iter, cfg["iterations"]):
                t_it0 = monotonic()
                prev_ref = deepcopy(policy).to(device).eval().requires_grad_(False)

                # 1. Wave-by-wave self-play generation (keeps peak RAM <250 MB).
                s10, s0 = iter_seed_slices(it, cfg)
                wave_n = int(cfg["wave_seeds"])
                g10 = int(cfg["a10_group_size"])
                g0 = int(cfg["a0_group_size"])

                all_rest: list[RestSample] = []
                all_dpo: list[DpoForkPair] = []
                wave_stats: list[dict] = []
                wave_metas: list[dict] = []

                wave_id = 0
                for j in range(0, len(s10), wave_n):
                    sub10 = s10[j : j + wave_n]
                    specs = [(s, 10, r, r == 0) for s in sub10 for r in range(g10)]
                    runs, wmeta = rollout_selfplay_wave(
                        engines,
                        specs,
                        policy,
                        p_max_thresh=cfg["p_max_thresh"],
                        min_group_p=cfg["min_group_p"],
                        top_k=cfg["top_k"],
                        temp=cfg["temp"],
                        max_decisions=cfg["max_decisions"],
                        device=device,
                        rng_seed=cfg["rng"] + (it + 1) * 100_003 + wave_id * 997,
                    )
                    rs, dp, ws = extract_wave_dataset(
                        runs,
                        alpha_flip_fork=cfg["alpha_flip_fork"],
                        alpha_flip_post=cfg["alpha_flip_post"],
                        alpha_win_fork=cfg["alpha_win_fork"],
                        alpha_a0_flip=cfg["alpha_a0_flip"],
                        post_stride=cfg["post_stride"],
                        a10_anchor_stride=cfg["a10_anchor_stride"],
                        a0_anchor_stride=cfg["a0_anchor_stride"],
                        anchor_weight_a10=cfg["anchor_weight_a10"],
                        anchor_weight_a0=cfg["anchor_weight_a0"],
                    )
                    all_rest.extend(rs)
                    all_dpo.extend(dp)
                    wave_stats.append(ws)
                    wave_metas.append(wmeta)
                    wave_id += 1
                    del runs

                for j in range(0, len(s0), wave_n):
                    sub0 = s0[j : j + wave_n]
                    specs = [(s, 0, r, r == 0) for s in sub0 for r in range(g0)]
                    runs, wmeta = rollout_selfplay_wave(
                        engines,
                        specs,
                        policy,
                        p_max_thresh=cfg["p_max_thresh"],
                        min_group_p=cfg["min_group_p"],
                        top_k=cfg["top_k"],
                        temp=cfg["temp"],
                        max_decisions=cfg["max_decisions"],
                        device=device,
                        rng_seed=cfg["rng"] + (it + 1) * 100_003 + wave_id * 997,
                    )
                    rs, dp, ws = extract_wave_dataset(
                        runs,
                        alpha_flip_fork=cfg["alpha_flip_fork"],
                        alpha_flip_post=cfg["alpha_flip_post"],
                        alpha_win_fork=cfg["alpha_win_fork"],
                        alpha_a0_flip=cfg["alpha_a0_flip"],
                        post_stride=cfg["post_stride"],
                        a10_anchor_stride=cfg["a10_anchor_stride"],
                        a0_anchor_stride=cfg["a0_anchor_stride"],
                        anchor_weight_a10=cfg["anchor_weight_a10"],
                        anchor_weight_a0=cfg["anchor_weight_a0"],
                    )
                    all_rest.extend(rs)
                    all_dpo.extend(dp)
                    wave_stats.append(ws)
                    wave_metas.append(wmeta)
                    wave_id += 1
                    del runs

                t_roll = monotonic() - t_it0
                gen_summary = merge_wave_stats(wave_stats, wave_metas)

                # 2. Gentle ReST-EM + Exact-Fork DPO update (fresh AdamW per iteration for clean trust region).
                t_opt0 = monotonic()
                cur_lr = cosine_lr(it, cfg["iterations"], cfg["lr"], cfg["min_lr"]) * lr_scale
                optimizer = torch.optim.AdamW(policy.parameters(), lr=cur_lr, weight_decay=cfg["weight_decay"])
                opt_metrics = rest_dpo_update_epoch(
                    policy,
                    prev_ref,
                    init_ref,
                    optimizer,
                    all_rest,
                    all_dpo,
                    device=device,
                    epochs=cfg["epochs"],
                    batch_size=cfg["batch_size"],
                    dpo_batch_size=cfg["dpo_batch_size"],
                    dpo_beta=cfg["dpo_beta"],
                    dpo_weight=cfg["dpo_weight"],
                    init_anchor_mix=cfg["init_anchor_mix"],
                    max_grad_norm=cfg["max_grad_norm"],
                    rng_seed=cfg["rng"] + (it + 1) * 7919,
                )
                t_opt = monotonic() - t_opt0

                # 3. Greedy validation on held-out 256 A10 + 256 A0.
                t_val0 = monotonic()
                v = rl1.evaluate_validation_greedy(engines, policy, val_a10, val_a0, opt.envs)
                t_val = monotonic() - t_val0

                a10_pp = float(v["a10"]["win_rate_pp"])
                a0_pp = float(v["a0"]["win_rate_pp"])
                a0_ok = a0_pp >= base_a0_pp - float(cfg["a0_guard_drop_pp"])
                not_collapsed = a10_pp >= float(best_info["val_a10_pp"]) - float(cfg["rollback_a10_drop_pp"])
                accepted = a0_ok and not_collapsed

                used_train = [
                    s
                    for k in range(it + 1)
                    for slice_s in iter_seed_slices(k, cfg)
                    for s in slice_s
                ]
                snap_path = ckpt_dir / f"iter-{it+1:02d}.pt"
                snap_sha = export_actor(
                    snap_path,
                    policy,
                    arm=cfg["arm"],
                    vocab_sha=info["vocab_sha256"],
                    iteration=it + 1,
                    meta_extra=dict(val_a10_pp=a10_pp, val_a0_pp=a0_pp, accepted=accepted),
                    used_train_seeds=used_train,
                    val_seeds=used_val,
                )

                is_best = accepted and (
                    a10_pp > float(best_info["val_a10_pp"])
                    or (best_info["iteration"] == 0 and a10_pp >= float(best_info["val_a10_pp"]))
                )
                if is_best:
                    best_sha = export_actor(
                        best_path,
                        policy,
                        arm=cfg["arm"],
                        vocab_sha=info["vocab_sha256"],
                        iteration=it + 1,
                        meta_extra=dict(val_a10_pp=a10_pp, val_a0_pp=a0_pp),
                        used_train_seeds=used_train,
                        val_seeds=used_val,
                    )
                    best_info.update(
                        iteration=it + 1,
                        checkpoint=best_path.name,
                        sha256=best_sha,
                        val_a10_pp=a10_pp,
                        val_a0_pp=a0_pp,
                    )

                if accepted:
                    accepted_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                else:
                    # Soft rollback to last accepted generator and gently tighten LR.
                    policy.load_state_dict({k: v.to(device) for k, v in accepted_state.items()}, strict=True)
                    lr_scale = max(0.35, lr_scale * 0.70)

                v_rec = dict(
                    iteration=it + 1,
                    accepted=accepted,
                    is_best=is_best,
                    checkpoint=snap_path.name,
                    sha256=snap_sha,
                    **v,
                )
                validations.append(v_rec)

                rec = dict(
                    iteration=it + 1,
                    lr=cur_lr,
                    lr_scale_after=lr_scale,
                    accepted=accepted,
                    is_best=is_best,
                    rollout_s=t_roll,
                    update_s=t_opt,
                    val_s=t_val,
                    generation=gen_summary,
                    metrics=opt_metrics,
                    val_a10_pp=a10_pp,
                    val_a0_pp=a0_pp,
                )
                history.append(rec)

                g10_s = gen_summary["a10"]
                tag = " *NEW BEST*" if is_best else ("" if accepted else f" [ROLLBACK -> lr_scale={lr_scale:.2f}]")
                print(
                    f"[iter {it+1:2d}/{cfg['iterations']}] "
                    f"gen A10 greedy={g10_s['greedy_win_pp']:4.1f}% exp={g10_s['explore_win_pp']:4.1f}% "
                    f"pass@4={g10_s['pass_at_k_pp']:4.1f}% flip={g10_s['greedy_loss_flips']:2d} "
                    f"dpo={gen_summary['dpo_pairs']:3d} rest={gen_summary['rest_samples']:5d} | "
                    f"CE={opt_metrics['rest_ce']:.4f} dpoL={opt_metrics['dpo_loss']:.3f}({100*opt_metrics['dpo_margin_acc']:.0f}%) "
                    f"KLp={opt_metrics['kl_prev']:.4f} KLi={opt_metrics['kl_init']:.4f} | "
                    f"t={t_roll:.0f}+{t_opt:.0f}+{t_val:.0f}s",
                    flush=True,
                )
                print(
                    f"[val iter={it+1:2d}] A10={v['a10']['won']}/{v['a10']['complete']} ({a10_pp:.2f}%, "
                    f"delta={a10_pp - base_a10_pp:+.2f} pp, Act3Boss={v['a10']['final_win_rate_pp']:.2f}%) | "
                    f"A0={v['a0']['won']}/{v['a0']['complete']} ({a0_pp:.2f}%, "
                    f"delta={a0_pp - base_a0_pp:+.2f} pp){tag}",
                    flush=True,
                )

                save_pt(
                    latest_path,
                    dict(
                        plan=plan,
                        completed_iterations=it + 1,
                        policy={k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        accepted_state=accepted_state,
                        lr_scale=lr_scale,
                        history=history,
                        validations=validations,
                        best_info=best_info,
                    ),
                )
                write_json(out_dir / "history.json", dict(iterations=history, validations=validations, best=best_info))
                write_progress(out_dir, "teacher-free-rest-v2", it + 1, cfg["iterations"])
                del all_rest, all_dpo, prev_ref

        used_all_train = [
            s
            for k in range(cfg["iterations"])
            for slice_s in iter_seed_slices(k, cfg)
            for s in slice_s
        ]
        # Final export uses the last accepted policy state.
        policy.load_state_dict({k: v.to(device) for k, v in accepted_state.items()}, strict=True)
        last_acc_val = next((v for v in reversed(validations) if v["accepted"]), validations[0])
        final_sha = export_actor(
            final_path,
            policy,
            arm=cfg["arm"],
            vocab_sha=info["vocab_sha256"],
            iteration=last_acc_val["iteration"],
            meta_extra=dict(
                val_a10_pp=last_acc_val["a10"]["win_rate_pp"],
                val_a0_pp=last_acc_val["a0"]["win_rate_pp"],
            ),
            used_train_seeds=used_all_train,
            val_seeds=used_val,
        )

        summary = dict(
            status="complete",
            teacher_used=False,
            method="rest_em_exact_fork_dpo_v2",
            plan=plan,
            elapsed_s=monotonic() - t_start,
            best=best_info,
            final=dict(
                iteration=last_acc_val["iteration"],
                checkpoint=final_path.name,
                sha256=final_sha,
                val_a10_pp=last_acc_val["a10"]["win_rate_pp"],
                val_a0_pp=last_acc_val["a0"]["win_rate_pp"],
            ),
            validations=validations,
            total_a10_games=sum(h["generation"]["a10"]["total_runs"] for h in history),
            total_a0_games=sum(h["generation"]["a0"]["total_runs"] for h in history),
            total_dpo_pairs=sum(h["generation"]["dpo_pairs"] for h in history),
            history_sha256=file_sha256(out_dir / "history.json"),
        )
        write_json(summary_path, summary)
        write_progress(out_dir, "complete", cfg["iterations"], cfg["iterations"], status="complete")
        print(
            f"[DONE] Teacher-Free RL v2 complete in {(monotonic() - t_start)/60:.1f} min | "
            f"Best iter={best_info['iteration']} val A10={best_info['val_a10_pp']:.2f}% "
            f"(base {base_a10_pp:.2f}%) A0={best_info['val_a0_pp']:.2f}% | "
            f"best_sha={best_info['sha256'][:12]} final_sha={final_sha[:12]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
