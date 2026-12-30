"""Blind paired evaluation comparing `Unified-A0A10-R2-128x4` vs `Unified-A0A10-256x6`.

Runs strictly disjoint unseen seeds (`LZXE000000..` for A10, `LZXC000000..` for A0)
with clean strictly-NoSL Format-28 greedy inference (`decide_band`, no training guards)
plus a reverse-order exact reproducibility audit. Works on both Windows and Linux
(`--allow-rebuilt-engine`).
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_migration_corpus as mig
from scripts import collect_a10_dagger_r2 as r2_col
from scripts import study_entity_architecture as arch
from scripts.train_a10_unified_256x6 import (
    A0_EVAL_SEEDS_256,
    A10_EVAL_SEEDS_256,
    MODEL_PATH,
    OUT_ROOT,
    R2_MODEL_PATH,
    R2_MODEL_SHA,
)
from sts2_rl.char_rl import eval_greedy_runs
from sts2_rl.local_core import (
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    paired_win_summary,
    setup_v115_runtime,
    write_json,
    write_progress,
)


def parse_args():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("a10", "a0", "both"), default="both")
    p.add_argument("--control", type=Path, default=R2_MODEL_PATH)
    p.add_argument("--treatment", type=Path, default=MODEL_PATH)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--seeds", type=int, default=1024)
    p.add_argument("--repeat", type=int, default=128)
    p.add_argument("--prefix-a10", default="LZXE")
    p.add_argument("--prefix-a0", default="LZXC")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    return p.parse_args()


def run_one_mode(
    mode: str,
    asc: int,
    seeds: list[str],
    out_dir: Path,
    rt_args,
    rt_info: dict,
    ctrl_path: Path,
    ctrl_model,
    ctrl_ck: dict,
    trt_path: Path,
    trt_model,
    trt_ck: dict,
    repeat: int,
    envs: int,
) -> dict:
    plan = dict(
        schema="a10-unified-256x6-eval-v1",
        mode=mode,
        character="IRONCLAD",
        ascension=asc,
        game=rt_info["game"],
        vocab_sha256=rt_info["vocab_sha256"],
        engine_sha256=rt_info["engine_sha256"],
        seeds=len(seeds),
        seed_first=seeds[0],
        seed_last=seeds[-1],
        repeat=repeat,
        control=dict(path=str(ctrl_path), sha256=file_sha256(ctrl_path), arm=ctrl_ck.get("arm")),
        treatment=dict(path=str(trt_path), sha256=file_sha256(trt_path), arm=trt_ck.get("arm")),
    )
    rt_args.out = out_dir

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        if (out_dir / "summary.json").exists():
            print(f"[SKIP] {out_dir / 'summary.json'} already complete", flush=True)
            return {}
        total_games = 2 * len(seeds) + repeat
        write_progress(out_dir, f"eval-{mode}-control", 0, total_games, "running")
        t0 = time.monotonic()

        with arch.Engines(rt_args, f"eval_256x6_{mode}", envs) as engines:
            ctrl_rows, ctrl_sum = eval_greedy_runs(engines, "IRONCLAD", asc, seeds, ctrl_model)
            write_progress(out_dir, f"eval-{mode}-treatment", len(seeds), total_games, "running")
            trt_rows, trt_sum = eval_greedy_runs(engines, "IRONCLAD", asc, seeds, trt_model)

            write_progress(out_dir, f"eval-{mode}-repeat", 2 * len(seeds), total_games, "running")
            rep_seeds = list(reversed(seeds[:repeat]))
            rep_rows, _ = eval_greedy_runs(engines, "IRONCLAD", asc, rep_seeds, trt_model)
            rep_by_seed = {r["seed"]: r for r in rep_rows}
            exact_matches = sum(
                1
                for r in trt_rows[:repeat]
                if rep_by_seed[r["seed"]]["outcome"] == r["outcome"]
                and rep_by_seed[r["seed"]]["decisions"] == r["decisions"]
                and rep_by_seed[r["seed"]]["floor"] == r["floor"]
            )

        paired_rows = [
            dict(
                seed=c["seed"],
                control=c["outcome"],
                treatment=t["outcome"],
                control_act=c["act"],
                treatment_act=t["act"],
                control_floor=c["floor"],
                treatment_floor=t["floor"],
                control_decisions=c["decisions"],
                treatment_decisions=t["decisions"],
            )
            for c, t in zip(ctrl_rows, trt_rows, strict=True)
        ]
        paired = paired_win_summary(paired_rows, "control", "treatment")
        summary = dict(
            schema="a10-unified-256x6-eval-summary-v1",
            mode=mode,
            character="IRONCLAD",
            ascension=asc,
            wall_s=round(time.monotonic() - t0, 2),
            control_summary=ctrl_sum,
            treatment_summary=trt_sum,
            paired=paired,
            reverse_repeat_matches=exact_matches,
            reverse_repeat_total=repeat,
        )
        write_json(out_dir / "rows.json", paired_rows)
        write_json(out_dir / "summary.json", summary)
        write_progress(out_dir, "complete", total_games, total_games, "complete")

        print(
            f"[BLIND IRONCLAD {mode.upper()} {len(seeds)} seeds] "
            f"R2={paired['control']}/{paired['complete_pairs']} ({paired['control_rate_pp']:.2f}%, Boss3={ctrl_sum['final_boss_rate_pp']:.2f}%) -> "
            f"256x6={paired['treatment']}/{paired['complete_pairs']} ({paired['treatment_rate_pp']:.2f}%, Boss3={trt_sum['final_boss_rate_pp']:.2f}%) | "
            f"net={paired['net']:+d} ({paired['delta_pp']:+.2f} pp, CI95=[{paired['ci95_pp'][0]:+.2f}, {paired['ci95_pp'][1]:+.2f}], "
            f"p={paired['exact_p_two_sided']:.3e}, bounds={paired['net_bounds']}) | "
            f"repeat={exact_matches}/{repeat} ({summary['wall_s']:.1f}s)",
            flush=True,
        )
        return summary


def main() -> None:
    cli = parse_args()
    rt_args, rt_info = setup_v115_runtime(
        cli.device, envs=cli.envs, require_exact_engine_sha=not cli.allow_rebuilt_engine
    )
    a10_seeds = [f"{cli.prefix_a10}{i:06X}" for i in range(cli.seeds)]
    a0_seeds = [f"{cli.prefix_a0}{i:06X}" for i in range(cli.seeds)]
    assert_disjoint_seeds(
        mig.all_prior_v115_seeds(),
        r2_col.A10_TRAIN_SEEDS,
        r2_col.A10_VALID_SEEDS,
        r2_col.A10_EVAL_SEEDS,
        r2_col.A0_EVAL_SEEDS,
        a10_seeds,
        a0_seeds,
    )

    ctrl_exp = R2_MODEL_SHA if cli.control.resolve() == R2_MODEL_PATH.resolve() else None
    ctrl_model, ctrl_ck = load_entity_checkpoint(
        cli.control, expected_sha=ctrl_exp, vocab_sha=rt_info["vocab_sha256"]
    )
    trt_model, trt_ck = load_entity_checkpoint(cli.treatment, vocab_sha=rt_info["vocab_sha256"])
    ctrl_model = ctrl_model.to(cli.device).eval()
    trt_model = trt_model.to(cli.device).eval()

    modes = ("a10", "a0") if cli.mode == "both" else (cli.mode,)
    for m in modes:
        asc = 10 if m == "a10" else 0
        seeds = a10_seeds if m == "a10" else a0_seeds
        out_dir = Path(cli.out_root) / f"eval-{m}-{len(seeds)}"
        run_one_mode(
            m, asc, seeds, out_dir, rt_args, rt_info,
            cli.control, ctrl_model, ctrl_ck,
            cli.treatment, trt_model, trt_ck,
            cli.repeat, cli.envs,
        )


if __name__ == "__main__":
    main()
