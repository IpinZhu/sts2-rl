"""Strictly-NoSL, 100% teacher-free multi-mode PPO trainer for any STS2 character.

Zero external teacher checkpoints and zero privileged observations are loaded or
queried anywhere. Warm-starts `EntityStudent` (128x4) from either our own
self-developed Ironclad `Unified-A0A10-R2-128x4.pt`, another local student
checkpoint, or random initialization (`--init random`), then trains purely via
self-play on Format-28 public observations using:
  1. Mixed `reset_combat` curriculum + `reset_run` whole-game rollouts
     (combat share automatically decays as whole-run greedy win rate rises).
  2. Bounded, annealable strictly-public milestone + concave HP potential
     shaping with a dominant terminal victory reward (`+2.0`).
  3. Detached dual value heads (`value_run`, `value_combat`), Dual-Clock GAE,
     3-bucket advantage normalization, and split macro/combat entropy.
  4. Periodic clean 128-seed greedy validation (no training guards) saving a
     standard `EntityStudent` `best.pt` ready for blind eval or the live Mod.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_migration_corpus as mig
from scripts import study_entity_architecture as arch
from sts2_rl.char_rl import (
    BossSnapshotPool,
    EpisodeSpec,
    MultiModeActorCritic,
    RewardConfig,
    SUPPORTED_CHARACTERS,
    build_ppo_samples,
    eval_greedy_runs,
    ppo_update_multimode,
    rollout_mixed_batch,
)
from sts2_rl.entity_student import EntityStudent
from sts2_rl.local_core import (
    RUNS,
    VOCAB_PATH,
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


R2_MODEL_PATH = RUNS / "local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
R2_MODEL_SHA = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"

CHAR_TAG = {
    "DEFECT": "DFT",
    "SILENT": "SLT",
    "REGENT": "RGT",
    "NECROBINDER": "NCB",
    "FOOL": "FOL",
    "IRONCLAD": "ICL",
}


def make_val_seeds(character: str, ascension: int, count: int = 128) -> list[str]:
    tag = CHAR_TAG[character]
    return [f"{tag}V{ascension:X}{i:04X}" for i in range(count)]


def make_holdout_seeds(character: str, ascension: int, count: int = 512) -> list[str]:
    tag = CHAR_TAG[character]
    return [f"{tag}E{ascension:X}{i:04X}" for i in range(count)]


def make_train_seeds(character: str, ascension: int, upd: int, count: int) -> list[str]:
    tag = CHAR_TAG[character]
    return [f"{tag}T{ascension:X}{upd:03X}{i:02X}" for i in range(count)]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_schedule(
    best_val_wr: float,
    *,
    init_combat_fraction: float,
    anneal_start: float,
    anneal_end: float,
    combat_decay_end: float,
    shaping_scale_init: float = 1.0,
) -> tuple[float, float]:
    """Return `(shaping_scale, combat_fraction)` annealed by greedy validation WR."""
    if anneal_end <= anneal_start:
        shaping = 1.0 if best_val_wr < anneal_start else 0.0
    else:
        frac = (best_val_wr - anneal_start) / (anneal_end - anneal_start)
        shaping = max(0.0, min(1.0, 1.0 - frac))
    shaping *= float(shaping_scale_init)

    if init_combat_fraction <= 0.0:
        combat_frac = 0.0
    elif combat_decay_end <= anneal_start:
        combat_frac = init_combat_fraction if best_val_wr < anneal_start else 0.0
    else:
        cfrac = (best_val_wr - anneal_start) / (combat_decay_end - anneal_start)
        combat_frac = init_combat_fraction * max(0.0, min(1.0, 1.0 - cfrac))

    return float(shaping), float(combat_frac)


def parse_act_probs(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(parts) != 3 or any(p < 0 for p in parts) or sum(parts) <= 0:
        raise ValueError(f"Invalid --boss-act-probs {text!r}; expected 3 nonnegative floats")
    s = sum(parts)
    return (parts[0] / s, parts[1] / s, parts[2] / s)


def load_init_policy(
    init_spec: str,
    *,
    vocab_sha: str,
    width: int,
    layers: int,
    seed: int,
) -> tuple[EntityStudent, dict]:
    if init_spec.lower() == "random":
        torch.manual_seed(seed)
        policy = EntityStudent("attention", width=width, layers=layers)
        return policy, dict(init_source="random", init_sha="random", init_arm="random")

    path = R2_MODEL_PATH if init_spec.lower() == "r2" else Path(init_spec)
    exp_sha = R2_MODEL_SHA if init_spec.lower() == "r2" else None
    policy, ck = load_entity_checkpoint(path, expected_sha=exp_sha, vocab_sha=vocab_sha)
    return policy, dict(
        init_source=str(path),
        init_sha=file_sha256(path),
        init_arm=str(ck.get("arm", "unknown")),
    )


def parse_args():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--character", default="DEFECT", choices=SUPPORTED_CHARACTERS)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--init", default="r2", help="'r2', 'random', or path to EntityStudent .pt")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--updates", type=int, default=160)
    p.add_argument("--warmup-updates", type=int, default=2)
    p.add_argument("--run-episodes", type=int, default=48)
    p.add_argument("--combat-episodes", type=int, default=96)
    p.add_argument("--combat-fraction", type=float, default=0.35)
    p.add_argument("--combat-progress", type=float, default=0.50)
    p.add_argument("--boss-fraction", type=float, default=0.25)
    p.add_argument("--boss-act-probs", default="0.35,0.55,0.10", help="Comma-separated Act 1,2,3 Boss sampling probs")
    p.add_argument("--real-boss-share", type=float, default=0.0, help="Share of Boss curriculum using real on-policy decks")
    p.add_argument("--prefer-boss-chain", action="store_true", help="Chain A10 Act 3 Double-Boss fights via next_encounter")
    p.add_argument("--second-boss-share", type=float, default=0.0, help="Share of Act 3 Boss practice starting at Boss 2")
    p.add_argument("--boss-pool-size", type=int, default=256)
    p.add_argument("--mix-fraction", type=float, default=0.25)
    p.add_argument("--mix-elite-share", type=float, default=0.30)
    p.add_argument("--shaping-scale-init", type=float, default=1.0)
    p.add_argument("--victory-reward", type=float, default=2.0)
    p.add_argument("--act1-boss-reward", type=float, default=0.50)
    p.add_argument("--act2-boss-reward", type=float, default=0.50)
    p.add_argument("--act3-boss1-reward", type=float, default=0.0)
    p.add_argument("--hp-potential-coef", type=float, default=0.30)
    p.add_argument("--combat-dmg-coef", type=float, default=0.08)
    p.add_argument("--relic-coef", type=float, default=0.04)
    p.add_argument("--combat-chain-partial", type=float, default=0.0)
    p.add_argument("--shared-critic", action="store_true", help="Allow value heads to backprop into EntityStudent trunk after warmup")
    p.add_argument("--anchor-kl-coef", type=float, default=0.0, help="Gentle reverse-KL anchor against frozen init policy")
    p.add_argument("--anneal-start", type=float, default=60.0)
    p.add_argument("--anneal-end", type=float, default=90.0)
    p.add_argument("--combat-decay-end", type=float, default=85.0)
    p.add_argument("--seed-offset", type=int, default=0, help="Training update seed offset (disjoint stages)")
    p.add_argument("--policy-lr", type=float, default=1.5e-4)
    p.add_argument("--critic-lr", type=float, default=5.0e-4)
    p.add_argument("--lr-min-scale", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--value-loss-coef", type=float, default=0.5)
    p.add_argument("--ent-coef-combat", type=float, default=0.008)
    p.add_argument("--ent-coef-macro", type=float, default=0.035)
    p.add_argument("--combat-lambda", type=float, default=0.95)
    p.add_argument("--strategic-lambda", type=float, default=0.99)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--stall-turns", type=int, default=12)
    p.add_argument("--val-seeds", type=int, default=128)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast 2-update + 8-seed smoke test")
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    character = str(cli.character).upper()
    asc = int(cli.ascension)

    if cli.smoke:
        cli.updates = 3
        cli.warmup_updates = 1
        cli.run_episodes = 4
        cli.combat_episodes = 8
        cli.val_seeds = 8
        cli.val_every = 2
        cli.envs = min(cli.envs, 8)
        cli.minibatch = 256

    if cli.out is None:
        suffix = "-smoke" if cli.smoke else ""
        out_root = RUNS / f"local-{character.lower()}-a{asc}-tf-ppo-v1{suffix}"
    else:
        out_root = Path(cli.out)
    train_dir = out_root / "training"
    train_dir.mkdir(parents=True, exist_ok=True)

    rt_args, rt_info = setup_v115_runtime(
        cli.device, envs=cli.envs, require_exact_engine_sha=not cli.allow_rebuilt_engine
    )
    rt_args.out = train_dir

    from sts2rl.catalog import Catalog
    from sts2rl.curriculum import CombatCurriculum, CurriculumConfig

    boss_act_probs = parse_act_probs(cli.boss_act_probs)
    val_seeds = make_val_seeds(character, asc, cli.val_seeds)
    holdout_seeds = make_holdout_seeds(character, asc, 512)
    sample_train = make_train_seeds(character, asc, 1 + cli.seed_offset, max(cli.run_episodes, 8))
    assert_disjoint_seeds(mig.all_prior_v115_seeds(), val_seeds, holdout_seeds, sample_train)

    policy, init_meta = load_init_policy(
        cli.init,
        vocab_sha=rt_info["vocab_sha256"],
        width=cli.width,
        layers=cli.layers,
        seed=cli.seed,
    )
    reward_cfg = RewardConfig(
        victory_reward=float(cli.victory_reward),
        act1_boss_reward=float(cli.act1_boss_reward),
        act2_boss_reward=float(cli.act2_boss_reward),
        act3_boss1_reward=float(cli.act3_boss1_reward),
        hp_potential_coef=float(cli.hp_potential_coef),
        combat_dmg_coef=float(cli.combat_dmg_coef),
        relic_coef=float(cli.relic_coef),
        combat_chain_partial_reward=float(cli.combat_chain_partial),
    )
    arm_name = f"{character.title()}A{asc}_TF_PPO_{policy.width}x{policy.layers}"

    plan = dict(
        schema="char-teacher-free-ppo-v1",
        character=character,
        ascension=asc,
        arm=arm_name,
        teacher_free=True,
        strict_nosl=True,
        obs_format=28,
        game=rt_info["game"],
        vocab_sha256=rt_info["vocab_sha256"],
        engine_sha256=rt_info["engine_sha256"],
        init=init_meta,
        val_seeds_count=len(val_seeds),
        val_seed_first=val_seeds[0],
        val_seed_last=val_seeds[-1],
        holdout_reserved_first=holdout_seeds[0],
        holdout_reserved_last=holdout_seeds[-1],
        reward_cfg=reward_cfg.to_dict(),
        hyperparams=dict(
            warmup_updates=cli.warmup_updates,
            run_episodes=cli.run_episodes,
            combat_episodes=cli.combat_episodes,
            combat_fraction=cli.combat_fraction,
            combat_progress_init=cli.combat_progress,
            boss_fraction=cli.boss_fraction,
            boss_act_probs=list(boss_act_probs),
            real_boss_share=cli.real_boss_share,
            prefer_boss_chain=bool(cli.prefer_boss_chain),
            second_boss_share=cli.second_boss_share,
            boss_pool_size=cli.boss_pool_size,
            mix_fraction=cli.mix_fraction,
            mix_elite_share=cli.mix_elite_share,
            shaping_scale_init=cli.shaping_scale_init,
            victory_reward=cli.victory_reward,
            act3_boss1_reward=cli.act3_boss1_reward,
            shared_critic=bool(cli.shared_critic),
            anchor_kl_coef=cli.anchor_kl_coef,
            anneal_start=cli.anneal_start,
            anneal_end=cli.anneal_end,
            combat_decay_end=cli.combat_decay_end,
            seed_offset=cli.seed_offset,
            policy_lr=cli.policy_lr,
            critic_lr=cli.critic_lr,
            lr_min_scale=cli.lr_min_scale,
            weight_decay=cli.weight_decay,
            epochs=cli.epochs,
            minibatch=cli.minibatch,
            clip=cli.clip,
            target_kl=cli.target_kl,
            value_loss_coef=cli.value_loss_coef,
            ent_coef_combat=cli.ent_coef_combat,
            ent_coef_macro=cli.ent_coef_macro,
            combat_lambda=cli.combat_lambda,
            strategic_lambda=cli.strategic_lambda,
            max_grad_norm=cli.max_grad_norm,
            stall_turns=cli.stall_turns,
            seed=cli.seed,
        ),
    )

    state_path = train_dir / "trainer_state.pt"
    best_path = train_dir / f"{character.title()}-A{asc}-TF-PPO-best.pt"
    latest_path = train_dir / f"{character.title()}-A{asc}-TF-PPO-latest.pt"
    metrics_path = train_dir / "metrics.jsonl"
    val_path = train_dir / "val_history.jsonl"

    with managed_run(train_dir):
        bind_manifest(train_dir, plan)

        device = torch.device(cli.device)
        ref_policy: EntityStudent | None = None
        if cli.anchor_kl_coef > 0.0:
            ref_policy = EntityStudent(policy.architecture, width=policy.width, layers=policy.layers)
            ref_policy.load_state_dict({k: v.detach().clone() for k, v in policy.state_dict().items()}, strict=True)
            ref_policy = ref_policy.to(device).eval().requires_grad_(False)
        ac = MultiModeActorCritic(policy).to(device)
        optimizer = torch.optim.AdamW(
            [
                {"params": list(ac.policy.parameters()), "lr": cli.policy_lr, "weight_decay": cli.weight_decay},
                {
                    "params": list(ac.value_run.parameters()) + list(ac.value_combat.parameters()),
                    "lr": cli.critic_lr,
                    "weight_decay": cli.weight_decay,
                },
            ],
            eps=1e-5,
        )

        start_upd = 1
        combat_progress = float(cli.combat_progress)
        best_val_wr = -1.0
        best_val_floor = -1.0
        best_upd = 0
        baseline_val: dict | None = None
        total_run_games = 0
        total_combat_games = 0
        total_decisions_all = 0
        vocab_lines = VOCAB_PATH.read_text(encoding="utf-8-sig").splitlines()
        boss_pool = (
            BossSnapshotPool(max_per_act=cli.boss_pool_size, vocab=vocab_lines)
            if cli.real_boss_share > 0
            else None
        )
        real_boss_rng = np.random.default_rng(cli.seed + 9973)
        real_boss_counter = 0

        if cli.resume and state_path.exists():
            st = torch.load(state_path, map_location="cpu", weights_only=True)
            ac.load_state_dict(st["ac_state"], strict=True)
            optimizer.load_state_dict(st["optimizer_state"])
            start_upd = int(st["completed_updates"]) + 1
            combat_progress = float(st["combat_progress"])
            best_val_wr = float(st["best_val_wr"])
            best_val_floor = float(st["best_val_floor"])
            best_upd = int(st["best_upd"])
            baseline_val = st.get("baseline_val")
            total_run_games = int(st.get("total_run_games", 0))
            total_combat_games = int(st.get("total_combat_games", 0))
            total_decisions_all = int(st.get("total_decisions_all", 0))
            if boss_pool is not None:
                boss_pool.load_state(st.get("boss_pool_state") or st.get("boss_pool_by_act"))
            print(
                f"[RESUME] {character} A{asc} from upd={start_upd}/{cli.updates} "
                f"(best_val={best_val_wr:.2f}% @ upd={best_upd}, c_prog={combat_progress:.2f})",
                flush=True,
            )

        catalog = Catalog(rt_info["game"])
        cur_cfg = CurriculumConfig.for_character(character, asc)
        curriculum = CombatCurriculum(catalog, cur_cfg, seed=cli.seed + start_upd * 31)
        curriculum.boss_act_probs = boss_act_probs

        def _save_policy(path: Path, upd_idx: int, val_info: dict | None) -> str:
            meta = dict(
                arm=arm_name,
                character=character,
                ascension=asc,
                teacher_free=True,
                strict_nosl=True,
                vocab_sha256=rt_info["vocab_sha256"],
                game=rt_info["game"],
                init_source=init_meta["init_source"],
                init_sha256=init_meta["init_sha"],
                update=int(upd_idx),
                total_run_games=int(total_run_games),
                total_combat_games=int(total_combat_games),
                val_summary=val_info,
            )
            return save_entity_checkpoint(path, ac.policy, meta)

        def _save_trainer_state(upd_idx: int) -> None:
            save_pt(
                state_path,
                dict(
                    completed_updates=int(upd_idx),
                    combat_progress=float(combat_progress),
                    best_val_wr=float(best_val_wr),
                    best_val_floor=float(best_val_floor),
                    best_upd=int(best_upd),
                    baseline_val=baseline_val,
                    total_run_games=int(total_run_games),
                    total_combat_games=int(total_combat_games),
                    total_decisions_all=int(total_decisions_all),
                    boss_pool_state=boss_pool.export_state() if boss_pool is not None else None,
                    ac_state={k: v.detach().cpu() for k, v in ac.state_dict().items()},
                    optimizer_state=optimizer.state_dict(),
                ),
            )

        print(
            f"=== Teacher-Free Multi-Mode PPO: {character} A{asc} ({arm_name}) ===\n"
            f"  device={rt_info['gpu_info']} | envs={cli.envs} | init={init_meta['init_arm']}\n"
            f"  updates={cli.updates} (warmup={cli.warmup_updates}) | "
            f"run_eps={cli.run_episodes} + combat_eps={cli.combat_episodes} (init_cfrac={cli.combat_fraction:.2f})\n"
            f"  val={len(val_seeds)} clean greedy seeds every {cli.val_every} updates | out={train_dir}",
            flush=True,
        )

        with arch.Engines(rt_args, f"tf_ppo_{character.lower()}", cli.envs) as engines:
            # Update 0 clean greedy baseline validation.
            if baseline_val is None:
                t0 = time.monotonic()
                _rows0, v0 = eval_greedy_runs(engines, character, asc, val_seeds, ac.policy)
                v0["update"] = 0
                v0["wall_s"] = round(time.monotonic() - t0, 2)
                baseline_val = v0
                best_val_wr = float(v0["win_rate_pp"])
                best_val_floor = float(v0["avg_floor"])
                best_upd = 0
                best_sha = _save_policy(best_path, 0, v0)
                _save_policy(latest_path, 0, v0)
                v0["is_best"] = True
                v0["sha256"] = best_sha
                append_jsonl(val_path, v0)
                _save_trainer_state(0)
                print(
                    f"[val upd=  0] {character} A{asc} greedy={v0['won']}/{v0['complete']} "
                    f"({v0['win_rate_pp']:5.2f}%) act2={v0['act2_rate_pp']:5.1f}% "
                    f"act3={v0['act3_rate_pp']:5.1f}% Boss3={v0['final_boss_rate_pp']:5.1f}% "
                    f"flr={v0['avg_floor']:4.1f} ({v0['wall_s']:.1f}s) *INIT BEST*",
                    flush=True,
                )

            write_progress(train_dir, f"tf-ppo-{character.lower()}", start_upd - 1, cli.updates, "running")

            for upd in range(start_upd, cli.updates + 1):
                is_warmup = upd <= cli.warmup_updates

                # Cosine LR schedule for active policy updates.
                if is_warmup:
                    lr_scale = 1.0
                else:
                    active_idx = upd - cli.warmup_updates - 1
                    active_total = max(1, cli.updates - cli.warmup_updates)
                    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, active_idx / active_total)))
                    lr_scale = cli.lr_min_scale + (1.0 - cli.lr_min_scale) * cos
                optimizer.param_groups[0]["lr"] = cli.policy_lr * lr_scale
                optimizer.param_groups[1]["lr"] = cli.critic_lr * lr_scale

                shaping_scale, cur_combat_frac = compute_schedule(
                    best_val_wr,
                    init_combat_fraction=cli.combat_fraction,
                    anneal_start=cli.anneal_start,
                    anneal_end=cli.anneal_end,
                    combat_decay_end=cli.combat_decay_end,
                    shaping_scale_init=cli.shaping_scale_init,
                )
                n_combat_eps = (
                    int(round(cli.combat_episodes * (cur_combat_frac / cli.combat_fraction)))
                    if cli.combat_fraction > 0
                    else 0
                )
                train_seeds = make_train_seeds(character, asc, upd + cli.seed_offset, cli.run_episodes)

                specs: list[EpisodeSpec] = [
                    EpisodeSpec(
                        mode="run",
                        character=character,
                        ascension=asc,
                        seed=s,
                        shaping_scale=shaping_scale,
                    )
                    for s in train_seeds
                ]
                real_boss_used = 0
                for _ in range(n_combat_eps):
                    cspec = None
                    if (
                        boss_pool is not None
                        and cli.real_boss_share > 0
                        and real_boss_rng.random() < cli.boss_fraction
                        and real_boss_rng.random() < cli.real_boss_share
                    ):
                        act_pick = int(real_boss_rng.choice(3, p=boss_act_probs))
                        real_boss_counter += 1
                        cspec = boss_pool.sample_spec(
                            act_pick,
                            character,
                            asc,
                            real_boss_rng,
                            real_boss_counter,
                            prefer_chain=bool(cli.prefer_boss_chain),
                            second_boss_share=float(cli.second_boss_share),
                        )
                        if cspec is not None:
                            real_boss_used += 1
                    if cspec is None:
                        cspec = curriculum.sample(
                            combat_progress,
                            boss_fraction=cli.boss_fraction,
                            mix_fraction=cli.mix_fraction,
                            mix_elite_share=cli.mix_elite_share,
                        )
                    specs.append(
                        EpisodeSpec(
                            mode="combat",
                            character=character,
                            ascension=asc,
                            seed=str(cspec["seed"]),
                            combat_spec=cspec,
                            combat_slot=str(cspec.get("slot") or "prog"),
                        )
                    )

                t_roll = time.monotonic()
                episodes, roll_meta = rollout_mixed_batch(
                    engines,
                    specs,
                    ac,
                    reward_cfg,
                    device=device,
                    rng_seed=cli.seed + (upd + cli.seed_offset) * 10007,
                    stall_turns=cli.stall_turns,
                    temperature=1.0,
                    boss_pool=boss_pool,
                )
                roll_s = time.monotonic() - t_roll

                samples, adv_stats = build_ppo_samples(
                    episodes,
                    combat_lambda=cli.combat_lambda,
                    strategic_lambda=cli.strategic_lambda,
                )

                t_upd = time.monotonic()
                ppo_stats = ppo_update_multimode(
                    ac,
                    optimizer,
                    samples,
                    device=device,
                    epochs=cli.epochs,
                    minibatch=cli.minibatch,
                    clip=cli.clip,
                    value_loss_coef=cli.value_loss_coef,
                    ent_coef_combat=cli.ent_coef_combat,
                    ent_coef_macro=cli.ent_coef_macro,
                    max_grad_norm=cli.max_grad_norm,
                    target_kl=cli.target_kl,
                    temperature=1.0,
                    warmup=is_warmup,
                    shared_critic=bool(cli.shared_critic),
                    reference=ref_policy,
                    anchor_kl_coef=float(cli.anchor_kl_coef),
                    rng_seed=cli.seed + upd * 7919,
                )
                upd_s = time.monotonic() - t_upd

                total_run_games += adv_stats["run_total"]
                total_combat_games += adv_stats["combat_total"]
                total_decisions_all += int(roll_meta["total_decisions"])

                # Adapt combat curriculum difficulty smoothly using ONLY non-boss `prog` slot fights.
                if adv_stats["prog_combat_total"] >= 8 and adv_stats["prog_combat_win_rate"] is not None:
                    cwr = adv_stats["prog_combat_win_rate"]
                    if cwr > 0.58:
                        combat_progress = min(1.0, combat_progress + 0.04)
                    elif cwr < 0.38:
                        combat_progress = max(0.15, combat_progress - 0.02)

                row = dict(
                    update=upd,
                    phase="warmup" if is_warmup else "ppo",
                    lr_policy=optimizer.param_groups[0]["lr"],
                    shaping_scale=shaping_scale,
                    combat_fraction=cur_combat_frac,
                    combat_progress=round(combat_progress, 3),
                    real_boss_used=real_boss_used,
                    boss_pool_sizes=boss_pool.sizes() if boss_pool is not None else {},
                    roll_s=round(roll_s, 2),
                    upd_s=round(upd_s, 2),
                    total_run_games=total_run_games,
                    total_combat_games=total_combat_games,
                    **roll_meta,
                    **adv_stats,
                    **ppo_stats,
                )
                append_jsonl(metrics_path, row)

                tag = "WARM" if is_warmup else "PPO "
                if boss_pool is not None:
                    rb_wr = adv_stats["real_boss_win_rate"]
                    rb_wr_s = f"={100*rb_wr:4.1f}%" if rb_wr is not None else ""
                    rb_str = f" rb={adv_stats['real_boss_wins']}/{adv_stats['real_boss_total']}{rb_wr_s}[{boss_pool.sizes()[2]}]"
                else:
                    rb_str = ""
                print(
                    f"[upd {upd:3d}/{cli.updates} {tag}] "
                    f"run={adv_stats['run_wins']:2d}/{adv_stats['run_total']:2d} ({100*adv_stats['run_win_rate']:4.1f}% "
                    f"flr={adv_stats['run_avg_floor']:4.1f} ret={adv_stats['run_avg_return']:+5.2f}) | "
                    f"cmb={adv_stats['combat_wins']:2d}/{adv_stats['combat_total']:2d} ({100*adv_stats['combat_win_rate']:4.1f}% p={combat_progress:.2f}{rb_str}) | "
                    f"vR={ppo_stats['value_loss_run']:.3f} vC={ppo_stats['value_loss_combat']:.3f} "
                    f"kl={ppo_stats['approx_kl']:.4f} aKL={ppo_stats['anchor_kl']:.4f} clip={ppo_stats['clip_fraction']:.3f} "
                    f"entC={roll_meta['roll_ent_combat']:.3f} entM={roll_meta['roll_ent_macro']:.3f} "
                    f"sh={shaping_scale:.2f} t={roll_s:.1f}+{upd_s:.1f}s",
                    flush=True,
                )

                write_progress(train_dir, f"tf-ppo-{character.lower()}", upd, cli.updates, "running")

                if upd % cli.val_every == 0 or upd == cli.updates:
                    t_v = time.monotonic()
                    _vrows, v = eval_greedy_runs(engines, character, asc, val_seeds, ac.policy)
                    v["update"] = upd
                    v["wall_s"] = round(time.monotonic() - t_v, 2)
                    v["delta_pp"] = float(v["win_rate_pp"]) - float(baseline_val["win_rate_pp"])
                    is_best = (
                        float(v["win_rate_pp"]) > best_val_wr + 1e-9
                        or (
                            abs(float(v["win_rate_pp"]) - best_val_wr) <= 1e-9
                            and float(v["avg_floor"]) > best_val_floor
                        )
                    )
                    _save_policy(latest_path, upd, v)
                    if is_best:
                        best_val_wr = float(v["win_rate_pp"])
                        best_val_floor = float(v["avg_floor"])
                        best_upd = upd
                        v["sha256"] = _save_policy(best_path, upd, v)
                    v["is_best"] = bool(is_best)
                    append_jsonl(val_path, v)
                    _save_trainer_state(upd)
                    mark = " *NEW BEST*" if is_best else ""
                    print(
                        f"[val upd={upd:3d}] {character} A{asc} greedy={v['won']}/{v['complete']} "
                        f"({v['win_rate_pp']:5.2f}%, delta={v['delta_pp']:+5.2f} pp) "
                        f"act2={v['act2_rate_pp']:5.1f}% act3={v['act3_rate_pp']:5.1f}% "
                        f"Boss3={v['final_boss_rate_pp']:5.1f}% flr={v['avg_floor']:4.1f} "
                        f"({v['wall_s']:.1f}s){mark}",
                        flush=True,
                    )

        summary = dict(
            schema="char-teacher-free-ppo-summary-v1",
            character=character,
            ascension=asc,
            arm=arm_name,
            teacher_free=True,
            strict_nosl=True,
            updates_completed=cli.updates,
            total_run_games=total_run_games,
            total_combat_games=total_combat_games,
            total_decisions=total_decisions_all,
            baseline_val=baseline_val,
            best_update=best_upd,
            best_val_win_rate_pp=best_val_wr,
            best_val_avg_floor=best_val_floor,
            best_delta_pp=best_val_wr - float(baseline_val["win_rate_pp"]),
            best_checkpoint=str(best_path),
            best_sha256=file_sha256(best_path),
            latest_checkpoint=str(latest_path),
            latest_sha256=file_sha256(latest_path),
        )
        write_json(train_dir / "summary.json", summary)
        write_progress(train_dir, "complete", cli.updates, cli.updates, "complete")
        print(
            f"\n[COMPLETE] {character} A{asc} Teacher-Free PPO finished!\n"
            f"  Baseline (upd=0):  {baseline_val['win_rate_pp']:.2f}% (flr={baseline_val['avg_floor']:.1f})\n"
            f"  Best (upd={best_upd:3d}):    {best_val_wr:.2f}% (delta={summary['best_delta_pp']:+.2f} pp, flr={best_val_floor:.1f})\n"
            f"  Best checkpoint:   {best_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
