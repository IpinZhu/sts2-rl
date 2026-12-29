"""RQ2 strictly-NoSL bounded combat search (`scout_fast`) on the new A0+A10 strong baseline.

Evaluates identical weights (`Policy` vs `Policy + scout_fast`) on brand-new strictly
disjoint seeds:
  - `--mode a10`: 512 unseen A10 seeds (`LZS1000000`..`LZS10001FF`)
  - `--mode a0`:  512 unseen A0 seeds  (`LZS0000000`..`LZS0001FF`)
Preserves all frozen `eval_rq2_search.py` archives and helpers untouched.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import eval_rq2_search as rq2
from sts2_rl.combat_search import SearchConfig, SearchEnginePool, play_games_with_search
from sts2_rl.local_core import (
    RUNS,
    TOLERANCE,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    load_entity_checkpoint,
    managed_run,
    read_json,
    setup_v115_runtime,
    write_json,
    write_progress,
)


OUT_ROOT = RUNS / "local-rq2-strong-v1"
WIDTH = 32
BLOCK_SIZE = 64

A10_SEEDS = [f"LZS1{i:06X}" for i in range(512)]
A0_SEEDS = [f"LZS0{i:06X}" for i in range(512)]


def run_eval(
    args,
    runtime_info: dict,
    model,
    model_path: Path,
    model_sha: str,
    model_ck: dict,
    *,
    mode: str,
    preset_name: str,
    width: int,
    count: int,
    tag: str,
) -> dict:
    ascension = 10 if mode == "a10" else 0
    seeds = (A10_SEEDS if mode == "a10" else A0_SEEDS)[:count]
    search_cfg = rq2.PRESETS[preset_name]
    policy_cfg = SearchConfig(enabled=False)

    seen_all = (
        r2_col.all_prior_seeds_before_r2()
        | set(r2_col.A10_TRAIN_SEEDS)
        | set(r2_col.A10_VALID_SEEDS)
        | set(r2_col.A10_EVAL_SEEDS)
        | set(r2_col.A0_EVAL_SEEDS)
        | set(model_ck.get("train_seeds", ()))
        | set(model_ck.get("validation_seeds", ()))
    )
    assert_disjoint_seeds(seen_all, A10_SEEDS, A0_SEEDS)

    out_dir = OUT_ROOT / f"{tag}-{mode}-{preset_name}"
    plan = dict(
        schema="local-rq2-strong-v1",
        tag=tag,
        mode=mode,
        ascension=ascension,
        preset=preset_name,
        search_cfg=asdict(search_cfg),
        runtime=runtime_info,
        model_path=str(model_path),
        model_sha256=model_sha,
        model_arm=model_ck["arm"],
        tolerance=TOLERANCE,
        width=width,
        block_size=BLOCK_SIZE,
        prefix="LZS1" if mode == "a10" else "LZS0",
        count=len(seeds),
        driver=file_sha256(Path(__file__)),
        search_code=file_sha256(ROOT / "sts2_rl/combat_search.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )

    with managed_run(out_dir):
        bind_manifest(out_dir, plan)
        hashes = {}
        rows = []
        wall_policy_s = 0.0
        wall_search_s = 0.0
        write_progress(out_dir, f"{tag}-{mode}", 0, len(seeds))

        with SearchEnginePool(width) as pool:
            for j in range(0, len(seeds), BLOCK_SIZE):
                block = seeds[j : j + BLOCK_SIZE]
                path = out_dir / f"{j:06d}.json"
                if path.exists():
                    batch = read_json(path)
                else:
                    t0 = time.monotonic()
                    pol_res = play_games_with_search(
                        pool,
                        block,
                        model,
                        ascension=ascension,
                        search_cfg=policy_cfg,
                    )
                    tp = time.monotonic() - t0
                    t1 = time.monotonic()
                    sea_res = play_games_with_search(
                        pool,
                        block,
                        model,
                        ascension=ascension,
                        search_cfg=search_cfg,
                        heartbeat_s=60.0,
                        heartbeat_tag=f"{tag}-{mode}:{j:03d}",
                    )
                    ts = time.monotonic() - t1
                    batch = dict(Policy=pol_res, Search=sea_res, wall_policy_s=tp, wall_search_s=ts)
                    rq2.pair_batch(batch, block)
                    write_json(path, batch)
                wall_policy_s += float(batch.get("wall_policy_s", 0.0))
                wall_search_s += float(batch.get("wall_search_s", 0.0))
                rows.extend(rq2.pair_batch(batch, block))
                hashes[path.name] = file_sha256(path)
                write_progress(out_dir, f"{tag}-{mode}", len(rows), len(seeds))
                sm = rq2.summarize_rq2(rows, wall_policy_s=wall_policy_s, wall_search_s=wall_search_s)
                f = sm["full"]
                c = sm["cost"]
                print(
                    f"[rq2-strong {tag} {mode}] {len(rows):>3}/{len(seeds)} "
                    f"Pol={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
                    f"Sea={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) "
                    f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, +{f['gained']}/-{f['lost']}) "
                    f"ovr/g={c['mean_overrides_per_game']:.2f} ovh={c['wall_overhead_ratio']:.1f}x",
                    flush=True,
                )

        csv_path = out_dir / "pairs.csv"
        rq2.write_csv(csv_path, rows)
        summary = dict(
            status="complete",
            plan=plan,
            hashes=hashes,
            pairs_sha256=file_sha256(csv_path),
            **rq2.summarize_rq2(rows, wall_policy_s=wall_policy_s, wall_search_s=wall_search_s),
        )
        write_json(out_dir / "summary.json", summary)
        write_progress(out_dir, "complete", len(seeds), len(seeds), status="complete")
        f = summary["full"]
        print(
            f"[FINAL RQ2-STRONG {tag} {mode}] Pol={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%) -> "
            f"Sea={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%) "
            f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, CI95=[{f['ci95_pp'][0]:+.2f}, {f['ci95_pp'][1]:+.2f}], "
            f"p={f['exact_p_two_sided']:.4g}, bounds={f['net_bounds']})",
            flush=True,
        )
        return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="Short run label, e.g. r2 or r1")
    parser.add_argument("--mode", choices=("a10", "a0", "both"), default="both")
    parser.add_argument("--preset", choices=list(rq2.PRESETS), default="scout_fast")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime(opt.device, envs=opt.width)
    model_sha = file_sha256(opt.model)
    model, model_ck = load_entity_checkpoint(
        opt.model,
        expected_sha=model_sha,
        vocab_sha=runtime_info["vocab_sha256"],
    )
    model = model.to(args.student_device)
    for m in (["a10", "a0"] if opt.mode == "both" else [opt.mode]):
        run_eval(
            args,
            runtime_info,
            model,
            opt.model,
            model_sha,
            model_ck,
            mode=m,
            preset_name=opt.preset,
            width=opt.width,
            count=opt.count,
            tag=opt.tag,
        )


if __name__ == "__main__":
    main()
