"""Stage 3: Strictly Unseen Blind Paired Evaluation for Stage 1 PIMC-PUCT Flywheel.

Evaluates two orthogonal scientific hypotheses on strictly disjoint blind seeds (`LP{r}E`, `LP{r}C`):
  - `--mode pure`:   1x Pure Forward (Zero Search): `pi_k` vs `pi_{k+1}` on 1,024 unseen A10
                     + 512 unseen A0 + 128/64 exact reverse-order repeats.
  - `--mode search`: Flywheel Compounding Search: `(pi_k, V_k) + Boss-PUCT` vs
                     `(pi_{k+1}, V_{k+1}) + Boss-PUCT` on 512 unseen A10 (`LP{r}E[0:512]`)
                     + 64 exact reverse-order repeats.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_puct_flywheel as fcol
from scripts import eval_puct_search as epuct
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.local_core import (
    V115_VOCAB_SHA,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)
from sts2_rl.puct_flywheel import verify_flywheel_disjoint
from sts2_rl.puct_search import PUCT_PRESETS, PuctConfig, play_games_with_puct
from sts2_rl.value_net import load_value_checkpoint


def run_paired_block(
    out_dir: Path,
    seeds: list[str],
    ascension: int,
    envs: int,
    ctrl_policy,
    ctrl_vnet,
    ctrl_cfg: PuctConfig,
    trt_policy,
    trt_vnet,
    trt_cfg: PuctConfig,
    *,
    n_repeat: int,
    heartbeat_s: float,
    tag: str,
    meta: dict,
    force: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    s_path = out_dir / "summary.json"
    if s_path.exists() and not force:
        prev = read_json(s_path)
        if all(prev.get(k) == v for k, v in meta.items() if k.endswith("_sha256")):
            f = prev["full"]
            print(
                f"[SKIP {tag}] Already complete: Ctrl={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
                f"Trt={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) net={f['net']:+d}",
                flush=True,
            )
            return prev
    n_seeds = len(seeds)
    total_steps = 2 * n_seeds + n_repeat

    with SearchEnginePool(envs) as pool:
        write_progress(out_dir, "control", 0, total_steps, "running")
        t0 = time.perf_counter()
        ctrl_runs = play_games_with_puct(
            pool,
            seeds,
            ctrl_policy,
            ctrl_vnet,
            ascension=ascension,
            cfg=ctrl_cfg,
            heartbeat_s=heartbeat_s,
            heartbeat_tag=f"{tag}-ctrl",
        )
        wall_ctrl = time.perf_counter() - t0

        write_progress(out_dir, "treatment", n_seeds, total_steps, "running")
        t1 = time.perf_counter()
        trt_runs = play_games_with_puct(
            pool,
            seeds,
            trt_policy,
            trt_vnet,
            ascension=ascension,
            cfg=trt_cfg,
            heartbeat_s=heartbeat_s,
            heartbeat_tag=f"{tag}-trt",
        )
        wall_trt = time.perf_counter() - t1

        repeat_matches = 0
        if n_repeat > 0:
            write_progress(out_dir, "repeat", 2 * n_seeds, total_steps, "running")
            rep_seeds = list(reversed(seeds[:n_repeat]))
            rep_runs = play_games_with_puct(
                pool,
                rep_seeds,
                trt_policy,
                trt_vnet,
                ascension=ascension,
                cfg=trt_cfg,
                heartbeat_s=heartbeat_s,
                heartbeat_tag=f"{tag}-rep",
            )
            rep_by = {r["run"]["seed"]: r for r in rep_runs}
            for orig in trt_runs[:n_repeat]:
                rr = rep_by[orig["run"]["seed"]]
                if rr["run"] == orig["run"] and rr["tape"] == orig["tape"]:
                    repeat_matches += 1

    rows = epuct.pair_batch(ctrl_runs, trt_runs, seeds)
    summary = epuct.summarize_puct(rows, wall_ctrl, wall_trt)
    summary.update(meta)
    summary["ascension"] = int(ascension)
    summary["reverse_repeat_matches"] = repeat_matches
    summary["reverse_repeat_total"] = n_repeat
    epuct.write_csv(out_dir / "paired.csv", rows)
    write_json(out_dir / "summary.json", summary)
    write_progress(out_dir, "complete", total_steps, total_steps, "complete")

    f = summary["full"]
    fb = summary["final_boss"]
    print(
        f"[BLIND {tag}] Ctrl={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%, Boss3={fb['Policy_rate_pp']:.2f}%) -> "
        f"Trt={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%, Boss3={fb['PUCT_rate_pp']:.2f}%) | "
        f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, +{f['gained']}/-{f['lost']}, p={f['exact_p_two_sided']:.3e}, bounds={f['net_bounds']}) | "
        f"repeat={repeat_matches}/{n_repeat} wall={wall_ctrl:.1f}+{wall_trt:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("pure", "search", "both"), default="both")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--control-policy", type=Path, default=fcol.DEFAULT_POLICY)
    p.add_argument("--control-value", type=Path, default=fcol.DEFAULT_VALUE)
    p.add_argument("--treatment-policy", type=Path, default=None)
    p.add_argument("--treatment-value", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--preset", default="", help="Override Boss-PUCT preset for search mode")
    p.add_argument("--search-seeds", type=int, default=512)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--heartbeat-s", type=float, default=60.0)
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true")
    cli = p.parse_args()

    out_root = cli.out_root or fcol.default_out_root(cli.round)
    trt_pol_path = cli.treatment_policy or (out_root / "distill" / f"Unified-A0A10-SD{int(cli.round)}-128x4.pt")
    trt_val_path = cli.treatment_value or (out_root / "value-refit" / f"PublicValue-SD{int(cli.round)}-128x4.pt")

    preset_name = cli.preset
    if not preset_name:
        sel_path = out_root / "selected_boss_preset.json"
        preset_name = str(read_json(sel_path)["selected"]) if sel_path.exists() else "all_boss_turn"
    if preset_name not in PUCT_PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")

    ns = verify_flywheel_disjoint(cli.round, fcol.prior_seed_sets())
    _, rt = setup_v115_runtime(
        cli.device,
        envs=cli.envs,
        require_exact_engine_sha=not cli.allow_rebuilt_engine,
    )
    device = torch.device(cli.device)

    ctrl_pol, _ = load_entity_checkpoint(cli.control_policy, vocab_sha=V115_VOCAB_SHA)
    ctrl_pol.to(device).eval().requires_grad_(False)
    trt_pol, _ = load_entity_checkpoint(trt_pol_path, vocab_sha=V115_VOCAB_SHA)
    trt_pol.to(device).eval().requires_grad_(False)

    ctrl_pol_sha = file_sha256(cli.control_policy)
    trt_pol_sha = file_sha256(trt_pol_path)

    eval_root = out_root / "blind-eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    plan = dict(
        schema="puct-flywheel-blind-eval-v1",
        mode=cli.mode,
        round=int(cli.round),
        preset=preset_name,
        smoke=bool(cli.smoke),
        runtime=rt,
        control_policy=dict(path=str(cli.control_policy), sha256=ctrl_pol_sha),
        treatment_policy=dict(path=str(trt_pol_path), sha256=trt_pol_sha),
    )
    with managed_run(eval_root):
        if cli.force:
            write_json(eval_root / "manifest.json", plan)
        else:
            bind_manifest(eval_root, plan)
        if cli.mode in ("pure", "both"):
            a10_seeds = ns["blind_a10"][: (4 if cli.smoke else len(ns["blind_a10"]))]
            a0_seeds = ns["blind_a0"][: (4 if cli.smoke else len(ns["blind_a0"]))]
            run_paired_block(
                eval_root / "pure-a10-1024",
                a10_seeds,
                10,
                cli.envs,
                ctrl_pol,
                None,
                PuctConfig(enabled=False),
                trt_pol,
                None,
                PuctConfig(enabled=False),
                n_repeat=2 if cli.smoke else 128,
                heartbeat_s=cli.heartbeat_s,
                tag="PURE-A10",
                meta=dict(
                    eval_type="pure_forward_1x",
                    round=int(cli.round),
                    control_policy_sha256=ctrl_pol_sha,
                    treatment_policy_sha256=trt_pol_sha,
                ),
                force=cli.force,
            )
            run_paired_block(
                eval_root / "pure-a0-512",
                a0_seeds,
                0,
                cli.envs,
                ctrl_pol,
                None,
                PuctConfig(enabled=False),
                trt_pol,
                None,
                PuctConfig(enabled=False),
                n_repeat=2 if cli.smoke else 64,
                heartbeat_s=cli.heartbeat_s,
                tag="PURE-A0",
                meta=dict(
                    eval_type="pure_forward_1x",
                    round=int(cli.round),
                    control_policy_sha256=ctrl_pol_sha,
                    treatment_policy_sha256=trt_pol_sha,
                ),
                force=cli.force,
            )

        if cli.mode in ("search", "both"):
            ctrl_val, _ = load_value_checkpoint(cli.control_value, vocab_sha=V115_VOCAB_SHA)
            ctrl_val.to(device).eval().requires_grad_(False)
            trt_val, _ = load_value_checkpoint(trt_val_path, vocab_sha=V115_VOCAB_SHA)
            trt_val.to(device).eval().requires_grad_(False)
            ctrl_val_sha = file_sha256(cli.control_value)
            trt_val_sha = file_sha256(trt_val_path)

            s_n = 4 if cli.smoke else min(int(cli.search_seeds), len(ns["blind_a10"]))
            search_seeds = ns["blind_a10"][:s_n]
            cfg = PUCT_PRESETS[preset_name]
            run_paired_block(
                eval_root / f"search-a10-{preset_name}",
                search_seeds,
                10,
                cli.envs,
                ctrl_pol,
                ctrl_val,
                cfg,
                trt_pol,
                trt_val,
                cfg,
                n_repeat=2 if cli.smoke else 64,
                heartbeat_s=cli.heartbeat_s,
                tag=f"SEARCH-A10-{preset_name}",
                meta=dict(
                    eval_type="puct_flywheel_search",
                    round=int(cli.round),
                    preset=preset_name,
                    control_policy_sha256=ctrl_pol_sha,
                    control_value_sha256=ctrl_val_sha,
                    treatment_policy_sha256=trt_pol_sha,
                    treatment_value_sha256=trt_val_sha,
                ),
                force=cli.force,
            )


if __name__ == "__main__":
    main()
