"""Strictly-NoSL paired blind holdout evaluation for any character & policy pair.

Compares a control checkpoint (default: zero-shot Ironclad `Unified-A0A10-R2-128x4.pt`)
against a treatment checkpoint on strictly disjoint unseen seeds (`{TAG}E{ASC}0000..`),
plus a reverse-order exact reproducibility audit.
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
from scripts import study_entity_architecture as arch
from scripts.train_char_teacher_free_ppo import (
    R2_MODEL_PATH,
    R2_MODEL_SHA,
    make_holdout_seeds,
    make_val_seeds,
)
from sts2_rl.char_rl import SUPPORTED_CHARACTERS, eval_greedy_runs
from sts2_rl.local_core import (
    RUNS,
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
    p.add_argument("--character", default="DEFECT", choices=SUPPORTED_CHARACTERS)
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--control", type=Path, default=R2_MODEL_PATH)
    p.add_argument("--treatment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=512)
    p.add_argument("--repeat", type=int, default=64)
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    character = str(cli.character).upper()
    asc = int(cli.ascension)
    out_dir = Path(cli.out)

    rt_args, rt_info = setup_v115_runtime(
        cli.device, envs=cli.envs, require_exact_engine_sha=not cli.allow_rebuilt_engine
    )
    rt_args.out = out_dir

    seeds = make_holdout_seeds(character, asc, cli.seeds)
    val_seeds = make_val_seeds(character, asc, 256)
    assert_disjoint_seeds(mig.all_prior_v115_seeds(), val_seeds, seeds)

    ctrl_sha = file_sha256(cli.control)
    trt_sha = file_sha256(cli.treatment)
    ctrl_exp = R2_MODEL_SHA if cli.control.resolve() == R2_MODEL_PATH.resolve() else None
    ctrl_model, ctrl_ck = load_entity_checkpoint(
        cli.control, expected_sha=ctrl_exp, vocab_sha=rt_info["vocab_sha256"]
    )
    trt_model, trt_ck = load_entity_checkpoint(
        cli.treatment, vocab_sha=rt_info["vocab_sha256"]
    )
    ctrl_model = ctrl_model.to(cli.device).eval()
    trt_model = trt_model.to(cli.device).eval()

    plan = dict(
        schema="char-blind-paired-eval-v1",
        character=character,
        ascension=asc,
        game=rt_info["game"],
        vocab_sha256=rt_info["vocab_sha256"],
        engine_sha256=rt_info["engine_sha256"],
        seeds=len(seeds),
        seed_first=seeds[0],
        seed_last=seeds[-1],
        repeat=cli.repeat,
        control=dict(path=str(cli.control), sha256=ctrl_sha, arm=ctrl_ck.get("arm")),
        treatment=dict(path=str(cli.treatment), sha256=trt_sha, arm=trt_ck.get("arm")),
    )

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        write_progress(out_dir, "eval-control", 0, 2 * len(seeds) + cli.repeat, "running")
        t0 = time.monotonic()

        with arch.Engines(rt_args, f"eval_{character.lower()}", cli.envs) as engines:
            ctrl_rows, ctrl_sum = eval_greedy_runs(engines, character, asc, seeds, ctrl_model)
            write_progress(out_dir, "eval-treatment", len(seeds), 2 * len(seeds) + cli.repeat, "running")
            trt_rows, trt_sum = eval_greedy_runs(engines, character, asc, seeds, trt_model)

            # Reverse-order reproducibility check on first `repeat` seeds.
            write_progress(out_dir, "eval-repeat", 2 * len(seeds), 2 * len(seeds) + cli.repeat, "running")
            rep_seeds = list(reversed(seeds[: cli.repeat]))
            rep_rows, _ = eval_greedy_runs(engines, character, asc, rep_seeds, trt_model)
            rep_by_seed = {r["seed"]: r for r in rep_rows}
            exact_matches = sum(
                1
                for r in trt_rows[: cli.repeat]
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
            schema="char-blind-paired-eval-summary-v1",
            character=character,
            ascension=asc,
            wall_s=round(time.monotonic() - t0, 2),
            control_summary=ctrl_sum,
            treatment_summary=trt_sum,
            paired=paired,
            reverse_repeat_matches=exact_matches,
            reverse_repeat_total=cli.repeat,
        )
        write_json(out_dir / "rows.json", paired_rows)
        write_json(out_dir / "summary.json", summary)
        write_progress(out_dir, "complete", 2 * len(seeds) + cli.repeat, 2 * len(seeds) + cli.repeat, "complete")

        print(
            f"[BLIND {character} A{asc} {len(seeds)} seeds] "
            f"Control={paired['control']}/{paired['complete_pairs']} ({paired['control_rate_pp']:.2f}%, flr={ctrl_sum['avg_floor']:.1f}) -> "
            f"Treatment={paired['treatment']}/{paired['complete_pairs']} ({paired['treatment_rate_pp']:.2f}%, flr={trt_sum['avg_floor']:.1f}) | "
            f"net={paired['net']:+d} ({paired['delta_pp']:+.2f} pp, CI95=[{paired['ci95_pp'][0]:+.2f}, {paired['ci95_pp'][1]:+.2f}], "
            f"p={paired['exact_p_two_sided']:.3e}, bounds={paired['net_bounds']}) | "
            f"repeat={exact_matches}/{cli.repeat} ({summary['wall_s']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
