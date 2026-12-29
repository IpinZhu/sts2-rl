"""Strictly teacher-free online whole-game RL (Group-RLOO + Dual-Clock GAE PPO).

Warm-starts from the 1.53M single-model `Unified-A0A10-R2-128x4.pt` (56.7% A10 /
95.6% A0 pure forward) and trains purely from whole-game win/loss outcomes — ZERO
teacher model is loaded, imported, or queried anywhere in this pipeline.

Algorithm:
  - Fresh online seeds every update: 16 A10 seeds x G=4 (64 games) + 4 A0 anchor
    seeds x G=4 (16 games) = 80 complete games/update (~22k-25k decisions/update)
  - Sampling temperature T=0.60 (empirically tuned for high rollout win rate + ~70%
    same-seed split contrast)
  - 4 critic-only warmup updates (actor bitwise frozen) to calibrate the strictly-NoSL
    detached public Value Head (BCE), followed by 116 actor-critic PPO updates
  - Zero-centered RMS scaling preserving exact shared-prefix cancellation
  - Reverse KL anchor KL(pi_theta || pi_ref) to the frozen starting student (NOT teacher)
  - Periodic greedy validation on held-out 256 A10 (`RLPV`) + 256 A0 (`RLPQ`) seeds
    with A0-retention-guarded `best_a10.pt` checkpoint selection.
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

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import eval_a10_unified as r1_eval
from scripts import eval_rq2_on_strong as rq2_strong
from scripts import study_entity_architecture as arch
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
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
from sts2_rl.teacher_free_ppo import (
    EntityActorCritic,
    compute_hybrid_advantages,
    ppo_update_step,
    rollout_grouped_episodes,
)


OUT_ROOT = RUNS / "local-a10-teacher-free-rl-v1"
TRAIN_OUT = OUT_ROOT / "training"
LATEST_PATH = TRAIN_OUT / "latest.pt"
BEST_MODEL_PATH = TRAIN_OUT / "Unified-A0A10-RL-best.pt"
FINAL_MODEL_PATH = TRAIN_OUT / "Unified-A0A10-RL-final.pt"
VALUE_HEAD_PATH = TRAIN_OUT / "value_head.pt"

INIT_MODEL_PATH = RUNS / "local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
INIT_MODEL_SHA = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"
INIT_MODEL_ARM = "UnifiedA0A10_R2_128x4"

# Strictly disjoint `RLP*` seed namespaces.
A10_TRAIN_SEEDS = [f"RLPT{i:06X}" for i in range(8192)]
A0_TRAIN_SEEDS = [f"RLPA{i:06X}" for i in range(2048)]
A10_VAL_SEEDS = [f"RLPV{i:06X}" for i in range(256)]
A0_VAL_SEEDS = [f"RLPQ{i:06X}" for i in range(256)]
A10_EVAL_SEEDS = [f"RLPE{i:06X}" for i in range(1024)]
A0_EVAL_SEEDS = [f"RLPC{i:06X}" for i in range(1024)]
PROBE_SEEDS = [f"RLPK{i:06X}" for i in range(16)]

DEFAULT_CFG = dict(
    arm="UnifiedA0A10_RL_128x4",
    updates=120,
    critic_warmup_updates=4,
    group_size=4,
    a10_seeds_per_update=16,
    a0_seeds_per_update=4,
    temperature=0.60,
    epochs=2,
    minibatch=512,
    clip=0.15,
    actor_lr=1.5e-5,
    actor_min_lr=3.0e-6,
    value_lr=3.0e-4,
    value_min_lr=5.0e-5,
    weight_decay=1e-4,
    anchor_kl_weight=0.025,
    value_loss_coef=1.0,
    entropy_weight=0.0,
    max_grad_norm=0.5,
    target_kl=0.025,
    w_rloo_a10=0.60,
    w_gae_a10=0.40,
    w_rloo_a0=1.00,
    w_gae_a0=0.00,
    combat_lambda=0.97,
    strategic_lambda=0.99,
    advantage_min_std=0.15,
    advantage_clip=4.0,
    max_decisions=6000,
    eval_every=16,
    a0_guard_drop_pp=1.5,
    rng=20270501,
)

SMOKE_CFG = dict(
    DEFAULT_CFG,
    updates=4,
    critic_warmup_updates=2,
    group_size=2,
    a10_seeds_per_update=4,
    a0_seeds_per_update=1,
    minibatch=128,
    eval_every=2,
)


def all_prior_seeds_before_rl() -> set[str]:
    return (
        r2_col.all_prior_seeds_before_r2()
        | set(r2_col.A10_TRAIN_SEEDS)
        | set(r2_col.A10_VALID_SEEDS)
        | set(r2_col.A10_EVAL_SEEDS)
        | set(r2_col.A0_EVAL_SEEDS)
        | set(rq2_strong.A10_SEEDS)
        | set(rq2_strong.A0_SEEDS)
        | set(PROBE_SEEDS)
    )


def update_seed_specs(update_idx: int, cfg: dict) -> list[tuple[str, int, int]]:
    """Return fresh, never-repeated `(seed, ascension, rollout_idx)` list for `update_idx`."""
    g = int(cfg["group_size"])
    na10 = int(cfg["a10_seeds_per_update"])
    na0 = int(cfg["a0_seeds_per_update"])
    s10 = A10_TRAIN_SEEDS[update_idx * na10 : (update_idx + 1) * na10]
    s0 = A0_TRAIN_SEEDS[update_idx * na0 : (update_idx + 1) * na0]
    if len(s10) != na10 or len(s0) != na0:
        raise ValueError(f"Exhausted online seed pool at update {update_idx}")
    specs = [(seed, 10, r) for seed in s10 for r in range(g)]
    specs += [(seed, 0, r) for seed in s0 for r in range(g)]
    return specs


def cosine_lr(step: int, total: int, max_lr: float, min_lr: float) -> float:
    if total <= 1:
        return min_lr
    t = min(max(step, 0), total - 1) / (total - 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def summarize_greedy_cohort(results: list[dict]) -> dict:
    room_names = {0: "noncombat", 1: "normal", 2: "elite", 3: "boss"}
    valid = [g for g in results if g["run"]["outcome"] in NORMAL_OUTCOMES]
    n = len(valid)
    won = sum(g["run"]["outcome"] == "won" for g in valid)
    act2 = sum(int(g["run"]["act"]) >= 1 for g in valid)
    act3 = sum(int(g["run"]["act"]) >= 2 for g in valid)
    final = sum(bool(g["boss_entries"][2]) for g in valid)
    deaths = Counter()
    for g in valid:
        if g["run"]["outcome"] == "lost":
            deaths[f"act{int(g['run']['act']) + 1}_{room_names.get(int(g['last_room']), 'other')}"] += 1
    return dict(
        planned=len(results),
        complete=n,
        unknown=len(results) - n,
        won=won,
        win_rate_pp=100.0 * won / n if n else 0.0,
        act2_pp=100.0 * act2 / n if n else 0.0,
        act3_pp=100.0 * act3 / n if n else 0.0,
        final_reached=final,
        final_win_rate_pp=100.0 * won / final if final else 0.0,
        outcomes=dict(Counter(g["run"]["outcome"] for g in results)),
        deaths=dict(sorted(deaths.items())),
    )


def evaluate_validation_greedy(
    engines,
    policy,
    a10_seeds: list[str],
    a0_seeds: list[str],
    width: int,
) -> dict:
    policy.eval()
    a10_res = []
    for i in range(0, len(a10_seeds), width):
        a10_res.extend(r1_eval.play_single_model(engines, a10_seeds[i : i + width], 10, policy))
    a0_res = []
    for i in range(0, len(a0_seeds), width):
        a0_res.extend(r1_eval.play_single_model(engines, a0_seeds[i : i + width], 0, policy))
    return dict(a10=summarize_greedy_cohort(a10_res), a0=summarize_greedy_cohort(a0_res))


def export_actor(
    path: Path,
    policy,
    *,
    arm: str,
    vocab_sha: str,
    update_step: int,
    plan_sha_meta: dict,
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
            updates=int(update_step),
            train_seeds=sorted(set(used_train_seeds)),
            validation_seeds=sorted(set(val_seeds)),
            **plan_sha_meta,
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16, help="Parallel C# engines (16 safe on 16 GB RAM server)")
    parser.add_argument("--updates", type=int, default=None, help="Override total PPO updates")
    parser.add_argument("--eval-every", type=int, default=None, help="Override greedy validation interval")
    parser.add_argument("--smoke", action="store_true", help="Fast ~1 min end-to-end verification")
    parser.add_argument("--allow-rebuilt-engine", action="store_true")
    opt = parser.parse_args()

    out_dir = OUT_ROOT / "smoke" / "training" if opt.smoke else TRAIN_OUT
    cfg = deepcopy(SMOKE_CFG if opt.smoke else DEFAULT_CFG)
    if opt.updates is not None:
        cfg["updates"] = int(opt.updates)
    if opt.eval_every is not None:
        cfg["eval_every"] = int(opt.eval_every)

    val_a10 = A10_VAL_SEEDS[:8] if opt.smoke else A10_VAL_SEEDS
    val_a0 = A0_VAL_SEEDS[:8] if opt.smoke else A0_VAL_SEEDS

    assert_disjoint_seeds(
        all_prior_seeds_before_rl(),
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
    # Extra check: ensure online seeds do not overlap init checkpoint seeds.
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
        schema="a10-teacher-free-rl-v1",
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
        ppo_core=file_sha256(ROOT / "sts2_rl/teacher_free_ppo.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    ckpt_dir = out_dir / "checkpoints"
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "Unified-A0A10-RL-best.pt"
    final_path = out_dir / "Unified-A0A10-RL-final.pt"
    value_path = out_dir / "value_head.pt"

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            print("Already complete:", read_json(summary_path)["best"], flush=True)
            return

        torch.manual_seed(cfg["rng"])
        device = "cuda"
        reference = deepcopy(init_model).to(device).eval().requires_grad_(False)
        model = EntityActorCritic(deepcopy(init_model).requires_grad_(True)).to(device)
        optimizer = torch.optim.AdamW(
            [
                dict(params=model.policy.parameters(), lr=cfg["actor_lr"], weight_decay=cfg["weight_decay"]),
                dict(params=model.value.parameters(), lr=cfg["value_lr"], weight_decay=cfg["weight_decay"]),
            ]
        )

        start_update = 0
        history: list[dict] = []
        validations: list[dict] = []
        best_info: dict | None = None

        if latest_path.exists():
            st = torch.load(latest_path, map_location="cpu", weights_only=False)
            if st.get("plan") != plan:
                raise ValueError("Resume checkpoint plan mismatch")
            model.load_state_dict(st["model"], strict=True)
            optimizer.load_state_dict(st["optimizer"])
            start_update = int(st["completed_updates"])
            history = list(st["history"])
            validations = list(st["validations"])
            best_info = st.get("best_info")
            print(f"[resume] Loaded latest.pt at update {start_update}/{cfg['updates']}", flush=True)

        write_progress(out_dir, "teacher-free-rl", start_update, cfg["updates"])
        t_start = monotonic()

        with arch.Engines(args, "rl", opt.envs) as engines:
            # Update-0 greedy baseline validation on identical held-out seeds.
            if not validations:
                v0 = evaluate_validation_greedy(engines, model.policy, val_a10, val_a0, opt.envs)
                v0_rec = dict(update=0, **v0)
                validations.append(v0_rec)
                used_val = list(val_a10) + list(val_a0)
                sha0 = export_actor(
                    best_path,
                    model.policy,
                    arm=cfg["arm"],
                    vocab_sha=info["vocab_sha256"],
                    update_step=0,
                    plan_sha_meta=dict(val_a10_pp=v0["a10"]["win_rate_pp"], val_a0_pp=v0["a0"]["win_rate_pp"]),
                    used_train_seeds=[],
                    val_seeds=used_val,
                )
                best_info = dict(
                    update=0,
                    checkpoint=str(best_path.name),
                    sha256=sha0,
                    val_a10_pp=v0["a10"]["win_rate_pp"],
                    val_a0_pp=v0["a0"]["win_rate_pp"],
                    base_a10_pp=v0["a10"]["win_rate_pp"],
                    base_a0_pp=v0["a0"]["win_rate_pp"],
                )
                print(
                    f"[val upd=  0] A10={v0['a10']['won']}/{v0['a10']['complete']} ({v0['a10']['win_rate_pp']:.2f}%) "
                    f"Act3Boss={v0['a10']['final_win_rate_pp']:.2f}% | "
                    f"A0={v0['a0']['won']}/{v0['a0']['complete']} ({v0['a0']['win_rate_pp']:.2f}%)",
                    flush=True,
                )
                save_pt(
                    latest_path,
                    dict(
                        plan=plan,
                        completed_updates=0,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        history=history,
                        validations=validations,
                        best_info=best_info,
                    ),
                )

            base_a0_pp = float(best_info["base_a0_pp"])
            actor_total = max(1, cfg["updates"] - cfg["critic_warmup_updates"])

            for u in range(start_update, cfg["updates"]):
                t_u0 = monotonic()
                warmup = u < cfg["critic_warmup_updates"]
                if warmup:
                    cur_actor_lr = 0.0
                    cur_value_lr = cfg["value_lr"]
                else:
                    a_step = u - cfg["critic_warmup_updates"]
                    cur_actor_lr = cosine_lr(a_step, actor_total, cfg["actor_lr"], cfg["actor_min_lr"])
                    cur_value_lr = cosine_lr(a_step, actor_total, cfg["value_lr"], cfg["value_min_lr"])
                optimizer.param_groups[0]["lr"] = cur_actor_lr
                optimizer.param_groups[1]["lr"] = cur_value_lr

                specs = update_seed_specs(u, cfg)
                episodes, roll_meta = rollout_grouped_episodes(
                    engines,
                    specs,
                    model,
                    temperature=cfg["temperature"],
                    max_decisions=cfg["max_decisions"],
                    device=device,
                    rng_seed=cfg["rng"] + (u + 1) * 100_003,
                )
                t_roll = monotonic() - t_u0

                samples, adv_stats = compute_hybrid_advantages(
                    episodes,
                    w_rloo_a10=cfg["w_rloo_a10"],
                    w_gae_a10=cfg["w_gae_a10"],
                    w_rloo_a0=cfg["w_rloo_a0"],
                    w_gae_a0=cfg["w_gae_a0"],
                    combat_lambda=cfg["combat_lambda"],
                    strategic_lambda=cfg["strategic_lambda"],
                    advantage_min_std=cfg["advantage_min_std"],
                    advantage_clip=cfg["advantage_clip"],
                )

                t_opt0 = monotonic()
                ppo_metrics = ppo_update_step(
                    model,
                    reference,
                    optimizer,
                    samples,
                    device=device,
                    temperature=cfg["temperature"],
                    epochs=cfg["epochs"],
                    minibatch=cfg["minibatch"],
                    clip=cfg["clip"],
                    anchor_kl_weight=cfg["anchor_kl_weight"],
                    value_loss_coef=cfg["value_loss_coef"],
                    entropy_weight=cfg["entropy_weight"],
                    max_grad_norm=cfg["max_grad_norm"],
                    target_kl=cfg["target_kl"],
                    warmup=warmup,
                    rng_seed=cfg["rng"] + (u + 1) * 7919,
                )
                t_opt = monotonic() - t_opt0

                if warmup:
                    if any(
                        not torch.equal(p.detach(), q.detach())
                        for p, q in zip(model.policy.parameters(), reference.parameters(), strict=True)
                    ):
                        raise RuntimeError("Actor weights mutated during critic-only warmup!")

                rec = dict(
                    update=u + 1,
                    kind="critic_warmup" if warmup else "ppo",
                    actor_lr=cur_actor_lr,
                    value_lr=cur_value_lr,
                    rollout_s=t_roll,
                    update_s=t_opt,
                    rollout=roll_meta,
                    advantages=adv_stats,
                    metrics=ppo_metrics,
                )
                history.append(rec)

                g10 = adv_stats["groups_a10"]
                print(
                    f"[upd {u+1:3d}/{cfg['updates']} {'WARM' if warmup else 'PPO '}] "
                    f"A10={adv_stats['won_a10']:2d}/{adv_stats['completed_a10']:2d} ({adv_stats['win_rate_a10_pp']:5.1f}%, "
                    f"split={g10.get('split',0):2d}/{g10.get('total',0):2d}) "
                    f"A0={adv_stats['won_a0']:2d}/{adv_stats['completed_a0']:2d} | "
                    f"vBCE={ppo_metrics['value_loss']:.4f} vBri={ppo_metrics['value_brier']:.4f} "
                    f"aKL={ppo_metrics['anchor_kl']:.4f} pKL={ppo_metrics['approx_kl']:.4f} "
                    f"clip={ppo_metrics['clip_fraction']:.3f} ent={roll_meta['mean_behavior_entropy']:.3f} "
                    f"t={t_roll:.1f}+{t_opt:.1f}s",
                    flush=True,
                )

                # Periodic greedy validation & checkpoint selection.
                if (u + 1) % cfg["eval_every"] == 0 or (u + 1) == cfg["updates"]:
                    v = evaluate_validation_greedy(engines, model.policy, val_a10, val_a0, opt.envs)
                    v_rec = dict(update=u + 1, **v)
                    validations.append(v_rec)

                    used_train = [
                        s
                        for k in range(u + 1)
                        for s, _asc, _r in update_seed_specs(k, cfg)
                    ]
                    used_val = list(val_a10) + list(val_a0)
                    snap_path = ckpt_dir / f"upd-{u+1:04d}.pt"
                    snap_sha = export_actor(
                        snap_path,
                        model.policy,
                        arm=cfg["arm"],
                        vocab_sha=info["vocab_sha256"],
                        update_step=u + 1,
                        plan_sha_meta=dict(val_a10_pp=v["a10"]["win_rate_pp"], val_a0_pp=v["a0"]["win_rate_pp"]),
                        used_train_seeds=used_train,
                        val_seeds=used_val,
                    )
                    v_rec["checkpoint"] = snap_path.name
                    v_rec["sha256"] = snap_sha

                    a10_pp = float(v["a10"]["win_rate_pp"])
                    a0_pp = float(v["a0"]["win_rate_pp"])
                    a0_ok = a0_pp >= base_a0_pp - float(cfg["a0_guard_drop_pp"])
                    is_best = (not warmup) and a0_ok and (
                        best_info["update"] == 0 or a10_pp > float(best_info["val_a10_pp"])
                    )
                    if is_best:
                        best_sha = export_actor(
                            best_path,
                            model.policy,
                            arm=cfg["arm"],
                            vocab_sha=info["vocab_sha256"],
                            update_step=u + 1,
                            plan_sha_meta=dict(val_a10_pp=a10_pp, val_a0_pp=a0_pp),
                            used_train_seeds=used_train,
                            val_seeds=used_val,
                        )
                        best_info.update(
                            update=u + 1,
                            checkpoint=best_path.name,
                            sha256=best_sha,
                            val_a10_pp=a10_pp,
                            val_a0_pp=a0_pp,
                        )
                    tag = " *NEW BEST*" if is_best else (" [A0 guard blocked]" if not a0_ok else "")
                    print(
                        f"[val upd={u+1:3d}] A10={v['a10']['won']}/{v['a10']['complete']} ({a10_pp:.2f}%, "
                        f"delta={a10_pp - best_info['base_a10_pp']:+.2f} pp, Act3Boss={v['a10']['final_win_rate_pp']:.2f}%) | "
                        f"A0={v['a0']['won']}/{v['a0']['complete']} ({a0_pp:.2f}%, "
                        f"delta={a0_pp - base_a0_pp:+.2f} pp){tag}",
                        flush=True,
                    )

                save_pt(
                    latest_path,
                    dict(
                        plan=plan,
                        completed_updates=u + 1,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        history=history,
                        validations=validations,
                        best_info=best_info,
                    ),
                )
                write_json(out_dir / "history.json", dict(updates=history, validations=validations, best=best_info))
                write_progress(out_dir, "teacher-free-rl", u + 1, cfg["updates"])
                del episodes, samples

        # Export final actor + trained public value head.
        used_all_train = [
            s
            for k in range(cfg["updates"])
            for s, _asc, _r in update_seed_specs(k, cfg)
        ]
        used_val = list(val_a10) + list(val_a0)
        final_sha = export_actor(
            final_path,
            model.policy,
            arm=cfg["arm"],
            vocab_sha=info["vocab_sha256"],
            update_step=cfg["updates"],
            plan_sha_meta=dict(
                val_a10_pp=validations[-1]["a10"]["win_rate_pp"],
                val_a0_pp=validations[-1]["a0"]["win_rate_pp"],
            ),
            used_train_seeds=used_all_train,
            val_seeds=used_val,
        )
        save_pt(
            value_path,
            dict(
                schema="sts2-public-value-head-v1",
                backbone_width=int(model.policy.width),
                vocab_sha256=info["vocab_sha256"],
                init_actor_sha256=INIT_MODEL_SHA,
                final_actor_sha256=final_sha,
                updates=cfg["updates"],
                state={k: v.detach().cpu() for k, v in model.value.state_dict().items()},
            ),
        )
        value_sha = file_sha256(value_path)

        summary = dict(
            status="complete",
            teacher_used=False,
            plan=plan,
            elapsed_s=monotonic() - t_start,
            best=best_info,
            final=dict(
                update=cfg["updates"],
                checkpoint=final_path.name,
                sha256=final_sha,
                val_a10_pp=validations[-1]["a10"]["win_rate_pp"],
                val_a0_pp=validations[-1]["a0"]["win_rate_pp"],
            ),
            value_head=dict(checkpoint=value_path.name, sha256=value_sha),
            validations=validations,
            total_a10_episodes=sum(h["advantages"]["completed_a10"] for h in history),
            total_a0_episodes=sum(h["advantages"]["completed_a0"] for h in history),
            total_samples=sum(h["advantages"]["total_samples"] for h in history),
            history_sha256=file_sha256(out_dir / "history.json"),
        )
        write_json(summary_path, summary)
        write_progress(out_dir, "complete", cfg["updates"], cfg["updates"], status="complete")
        print(
            f"[DONE] Teacher-free RL complete in {(monotonic() - t_start)/60:.1f} min | "
            f"Best upd={best_info['update']} val A10={best_info['val_a10_pp']:.2f}% "
            f"(base {best_info['base_a10_pp']:.2f}%) A0={best_info['val_a0_pp']:.2f}% | "
            f"best_sha={best_info['sha256'][:12]} final_sha={final_sha[:12]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
