"""Stage 1A/1B: Boss-only PUCT Gate & Counterfactual Self-Bootstrap Data Collection.

Modes:
  - `--mode gate`:    Compares Boss-only presets (`all_boss_turn`, `all_boss_deep`) on
                      256 strictly unseen A10 gate seeds (`LP{r}G`), caching the shared
                      frozen `pi_k` baseline and writing `selected_boss_preset.json`.
  - `--mode collect`: Resumable counterfactual collection over 4x256 unseen A10 training
                      seeds (`LP{r}T`) + 1x256 unseen A0 anchor seeds (`LP{r}A`), packing:
                        * `policy_shard.pt` (`public-corpus-shard-v1`, EB-shrunk MPO soft-Q
                          on verified Boss wins/flips + exact `pi_k` non-Boss/A0 anchors)
                        * `value_shard.pt` (`sts2-public-value-shard-v1` from all normal
                          PUCT rollouts for zero-extra-cost PublicValue refitting)
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import gc
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_a10_dagger_r2 as r2_col
from scripts import collect_a10_migration_corpus as mig
from scripts import collect_value_corpus as vcol
from scripts import eval_puct_search as epuct
from sts2_rl.combat_search import SearchEnginePool
from sts2_rl.corpus import pack_public_samples, validate_corpus_dict
from sts2_rl.local_core import (
    NORMAL_OUTCOMES,
    RUNS,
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
from sts2_rl.puct_flywheel import (
    MpoTargetConfig,
    extract_counterfactual_policy_samples,
    extract_value_entries_from_trace,
    verify_flywheel_disjoint,
)
from sts2_rl.puct_search import PUCT_PRESETS, PuctConfig, play_games_with_puct
from sts2_rl.value_net import load_value_checkpoint, pack_value_shard, validate_value_shard


DEFAULT_POLICY = epuct.R2_MODEL_PATH
DEFAULT_VALUE = epuct.VALUE_MODEL_PATH
GATE_PRESETS = ("all_boss_turn", "all_boss_deep")


def default_out_root(round_idx: int) -> Path:
    return RUNS / f"local-puct-flywheel-r{int(round_idx)}"


def prior_seed_sets() -> list[set[str]]:
    return [
        vcol.all_prior_seeds_before_vmp(),
        set(vcol.A10_ALL),
        set(vcol.A0_ALL),
        set(vcol.MPC_CALIB_SEEDS),
        set(vcol.MPC_A10_EVAL_SEEDS),
        set(vcol.MPC_A0_EVAL_SEEDS),
    ]


def strip_traces(ep: dict) -> dict:
    return {k: v for k, v in ep.items() if k not in ("policy_trace", "value_trace")}


def run_gate(
    cli,
    ns: dict[str, list[str]],
    out_root: Path,
    policy,
    vnet,
    policy_sha: str,
    value_sha: str,
) -> None:
    gate_dir = out_root / "gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    seeds = ns["gate_a10"][: (4 if cli.smoke else len(ns["gate_a10"]))]
    presets = [p.strip() for p in cli.gate_presets.split(",") if p.strip()]
    for p in presets:
        if p not in PUCT_PRESETS:
            raise ValueError(f"Unknown preset: {p}")

    policy_cache = gate_dir / "policy_baseline_cache.json"
    with SearchEnginePool(cli.envs) as pool:
        policy_runs = None
        wall_policy_s = 0.0
        if policy_cache.exists():
            cached = read_json(policy_cache)
            if cached.get("policy_sha256") == policy_sha and cached.get("seeds") == seeds:
                policy_runs = cached["runs"]
                wall_policy_s = float(cached["wall_s"])
                print(
                    f"[gate] Reused cached Policy baseline ({len(policy_runs)} seeds, {wall_policy_s:.1f}s)",
                    flush=True,
                )
        if policy_runs is None:
            write_progress(gate_dir, "policy-baseline", 0, len(presets) + 1, "running")
            t0 = time.perf_counter()
            policy_runs = play_games_with_puct(
                pool,
                seeds,
                policy,
                None,
                ascension=10,
                cfg=PuctConfig(enabled=False),
                heartbeat_s=cli.heartbeat_s,
                heartbeat_tag="gate-Policy",
            )
            wall_policy_s = time.perf_counter() - t0
            write_json(
                policy_cache,
                dict(
                    policy_sha256=policy_sha,
                    ascension=10,
                    seeds=seeds,
                    wall_s=round(wall_policy_s, 2),
                    runs=policy_runs,
                ),
            )

        ranking = []
        for p_idx, pname in enumerate(presets, start=1):
            pdir = gate_dir / pname
            pdir.mkdir(parents=True, exist_ok=True)
            s_path = pdir / "summary.json"
            if s_path.exists() and not cli.force:
                summary = read_json(s_path)
                if summary.get("policy_sha256") == policy_sha and summary.get("value_sha256") == value_sha:
                    f = summary["full"]
                    c = summary["cost"]
                    print(
                        f"[gate/{pname}] Reused existing summary: "
                        f"{f['control']}/{f['complete_pairs']} -> {f['treatment']}/{f['complete_pairs']} "
                        f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, {c['wall_overhead_ratio']:.1f}x)",
                        flush=True,
                    )
                    ranking.append(
                        dict(
                            preset=pname,
                            net=int(f["net"]),
                            win_rate_pp=float(f["treatment_rate_pp"]),
                            boss3_rate_pp=float(summary["final_boss"]["PUCT_rate_pp"]),
                            wall_overhead_ratio=float(c["wall_overhead_ratio"]),
                            exact_p=float(f["exact_p_two_sided"]),
                        )
                    )
                    continue

            write_progress(gate_dir, f"gate-{pname}", p_idx, len(presets) + 1, "running")
            t1 = time.perf_counter()
            puct_runs = play_games_with_puct(
                pool,
                seeds,
                policy,
                vnet,
                ascension=10,
                cfg=PUCT_PRESETS[pname],
                heartbeat_s=cli.heartbeat_s,
                heartbeat_tag=f"gate-{pname}",
            )
            wall_puct_s = time.perf_counter() - t1
            rows = epuct.pair_batch(policy_runs, puct_runs, seeds)
            summary = epuct.summarize_puct(rows, wall_policy_s, wall_puct_s)
            if int(summary["full"]["complete_pairs"]) == 0:
                raise RuntimeError(
                    f"Gate {pname} produced 0 complete pairs (all episodes failed; check Sts2Headless runtime/libicu)"
                )
            summary["mode"] = "flywheel_gate"
            summary["round"] = int(cli.round)
            summary["preset"] = pname
            summary["ascension"] = 10
            summary["policy_sha256"] = policy_sha
            summary["value_sha256"] = value_sha
            epuct.write_csv(pdir / "paired.csv", rows)
            write_json(s_path, summary)
            write_progress(pdir, "complete", len(seeds), len(seeds), "complete")

            f = summary["full"]
            fb = summary["final_boss"]
            c = summary["cost"]
            print(
                f"[GATE {pname}] Policy={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%, Boss3={fb['Policy_rate_pp']:.2f}%) -> "
                f"PUCT={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%, Boss3={fb['PUCT_rate_pp']:.2f}%) | "
                f"net={f['net']:+d} ({f['delta_pp']:+.2f} pp, +{f['gained']}/-{f['lost']}, p={f['exact_p_two_sided']:.3e}) | "
                f"ovr={c['mean_overrides']:.2f}/g wall={c['wall_puct_s']:.1f}s ({c['wall_overhead_ratio']:.1f}x)",
                flush=True,
            )
            ranking.append(
                dict(
                    preset=pname,
                    net=int(f["net"]),
                    win_rate_pp=float(f["treatment_rate_pp"]),
                    boss3_rate_pp=float(fb["PUCT_rate_pp"]),
                    wall_overhead_ratio=float(c["wall_overhead_ratio"]),
                    exact_p=float(f["exact_p_two_sided"]),
                )
            )

    # Select winner by highest net gain, then highest Boss3 win rate, then lowest wall overhead.
    ranking.sort(key=lambda x: (-x["net"], -x["boss3_rate_pp"], x["wall_overhead_ratio"]))
    selected = ranking[0]["preset"]
    sel_doc = dict(
        round=int(cli.round),
        selected=selected,
        policy_sha256=policy_sha,
        value_sha256=value_sha,
        ranking=ranking,
    )
    write_json(out_root / "selected_boss_preset.json", sel_doc)
    write_progress(gate_dir, "complete", len(presets) + 1, len(presets) + 1, "complete")
    print(f"[GATE COMPLETE] Frozen Boss preset: {selected}", flush=True)


def run_collect(
    cli,
    ns: dict[str, list[str]],
    out_root: Path,
    policy,
    vnet,
    policy_sha: str,
    value_sha: str,
) -> None:
    preset_name = cli.preset
    if not preset_name:
        sel_path = out_root / "selected_boss_preset.json"
        if sel_path.exists():
            preset_name = str(read_json(sel_path)["selected"])
        else:
            preset_name = "all_boss_turn"
    if preset_name not in PUCT_PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")
    cfg = PUCT_PRESETS[preset_name]
    mpo_cfg = MpoTargetConfig()

    corpus_root = out_root / "corpus"
    corpus_root.mkdir(parents=True, exist_ok=True)

    if cli.smoke:
        part_specs = [
            ("a10_part00", 10, ns["train_a10"][:4]),
            ("a0_part00", 0, ns["anchor_a0"][:4]),
        ]
    else:
        # 64-seed shards keep Python trace RAM <350 MB (OOM-proof on 16 GiB containers) and checkpoint every ~30m.
        chunk = max(16, int(cli.chunk_size))
        tr = ns["train_a10"]
        a0 = ns["anchor_a0"]
        part_specs = [
            (f"a10_part{idx:02d}", 10, tr[s0 : s0 + chunk])
            for idx, s0 in enumerate(range(0, len(tr), chunk))
        ] + [
            (f"a0_part{idx:02d}", 0, a0[s0 : s0 + chunk])
            for idx, s0 in enumerate(range(0, len(a0), chunk))
        ]
    if cli.parts:
        wanted = {x.strip() for x in cli.parts.split(",") if x.strip()}
        part_specs = [ps for ps in part_specs if ps[0] in wanted]

    with SearchEnginePool(cli.envs) as pool:
        for pname, asc, seeds in part_specs:
            pdir = corpus_root / pname
            pdir.mkdir(parents=True, exist_ok=True)
            s_path = pdir / "summary.json"
            pol_shard_path = pdir / "policy_shard.pt"
            val_shard_path = pdir / "value_shard.pt"

            if s_path.exists() and pol_shard_path.exists() and val_shard_path.exists() and not cli.force:
                prev = read_json(s_path)
                if (
                    prev.get("policy_sha256") == policy_sha
                    and prev.get("value_sha256") == value_sha
                    and prev.get("preset") == preset_name
                    and prev.get("policy_shard_sha256") == file_sha256(pol_shard_path)
                    and prev.get("value_shard_sha256") == file_sha256(val_shard_path)
                ):
                    print(f"[collect/{pname}] Already complete & SHA-verified, skipping.", flush=True)
                    continue

            write_progress(pdir, "running", 0, len(seeds), "running")
            t0 = time.perf_counter()
            if asc >= 10:
                pol_eps = play_games_with_puct(
                    pool,
                    seeds,
                    policy,
                    None,
                    ascension=asc,
                    cfg=PuctConfig(enabled=False),
                    heartbeat_s=cli.heartbeat_s,
                    heartbeat_tag=f"{pname}-Policy",
                    record_trace=True,
                    record_value_trace=False,
                    trace_normal_stride=2,
                )
                t_pol = time.perf_counter() - t0
                t1 = time.perf_counter()
                puct_eps = play_games_with_puct(
                    pool,
                    seeds,
                    policy,
                    vnet,
                    ascension=asc,
                    cfg=cfg,
                    heartbeat_s=cli.heartbeat_s,
                    heartbeat_tag=f"{pname}-{preset_name}",
                    record_trace=True,
                    record_value_trace=True,
                    trace_normal_stride=2,
                )
                t_puct = time.perf_counter() - t1
            else:
                pol_eps = [None] * len(seeds)
                t_pol = 0.0
                t1 = time.perf_counter()
                puct_eps = play_games_with_puct(
                    pool,
                    seeds,
                    policy,
                    None,
                    ascension=0,
                    cfg=PuctConfig(enabled=False),
                    heartbeat_s=cli.heartbeat_s,
                    heartbeat_tag=f"{pname}-A0Anchor",
                    record_trace=True,
                    record_value_trace=True,
                    trace_normal_stride=2,
                )
                t_puct = time.perf_counter() - t1

            all_pol_samples = []
            all_val_entries = []
            agg_stats = Counter()
            runs_meta = []
            for pe, pu in zip(pol_eps, puct_eps, strict=True):
                samples, st = extract_counterfactual_policy_samples(pe, pu, ascension=asc, cfg=mpo_cfg)
                all_pol_samples.extend(samples)
                agg_stats.update(st)
                all_val_entries.extend(extract_value_entries_from_trace(pu, ascension=asc, source_code=1 if asc >= 10 else 0))
                runs_meta.append(
                    dict(
                        seed=pu["run"]["seed"],
                        ascension=asc,
                        policy_outcome=pe["run"]["outcome"] if pe is not None else None,
                        puct_outcome=pu["run"]["outcome"],
                        puct_act=pu["run"]["act"],
                        puct_floor=pu["run"]["floor"],
                        overrides=pu["telemetry"]["overrides"],
                    )
                )

            pol_blob = pack_public_samples(runs_meta, all_pol_samples)
            validate_corpus_dict(pol_blob)
            save_pt(pol_shard_path, pol_blob)
            n_pol_samples = len(all_pol_samples)
            del pol_blob, all_pol_samples

            val_blob = pack_value_shard(runs_meta, all_val_entries)
            validate_value_shard(val_blob)
            save_pt(val_shard_path, val_blob)
            n_val_samples = len(all_val_entries)
            del val_blob, all_val_entries

            paired_summary = None
            if asc >= 10:
                rows = epuct.pair_batch([strip_traces(x) for x in pol_eps], [strip_traces(x) for x in puct_eps], seeds)
                paired_summary = epuct.summarize_puct(rows, t_pol, t_puct)
                if int(paired_summary["full"]["complete_pairs"]) == 0:
                    raise RuntimeError(
                        f"Collect {pname} produced 0 complete pairs (all episodes failed; check Sts2Headless runtime/libicu)"
                    )
                epuct.write_csv(pdir / "paired.csv", rows)
            elif n_pol_samples == 0:
                raise RuntimeError(
                    f"Collect {pname} produced 0 A0 anchor samples (all episodes failed; check Sts2Headless runtime/libicu)"
                )

            del pol_eps, puct_eps
            gc.collect()

            summary = dict(
                schema="puct-flywheel-corpus-part-v1",
                round=int(cli.round),
                part=pname,
                ascension=asc,
                preset=preset_name,
                n_seeds=len(seeds),
                policy_sha256=policy_sha,
                value_sha256=value_sha,
                policy_shard_sha256=file_sha256(pol_shard_path),
                value_shard_sha256=file_sha256(val_shard_path),
                policy_samples=n_pol_samples,
                value_samples=n_val_samples,
                stats=dict(sorted(agg_stats.items())),
                wall_policy_s=round(t_pol, 2),
                wall_puct_s=round(t_puct, 2),
                paired=paired_summary["full"] if paired_summary is not None else None,
                final_boss=paired_summary["final_boss"] if paired_summary is not None else None,
                mpo_cfg=asdict(mpo_cfg),
            )
            write_json(s_path, summary)
            write_progress(pdir, "complete", len(seeds), len(seeds), "complete")

            if paired_summary is not None:
                f = paired_summary["full"]
                fb = paired_summary["final_boss"]
                print(
                    f"[COLLECT {pname}] Policy={f['control']}/{f['complete_pairs']} ({f['control_rate_pp']:.2f}%, Boss3={fb['Policy_rate_pp']:.2f}%) -> "
                    f"PUCT={f['treatment']}/{f['complete_pairs']} ({f['treatment_rate_pp']:.2f}%, Boss3={fb['PUCT_rate_pp']:.2f}%) | "
                    f"net={f['net']:+d} (+{f['gained']}/-{f['lost']}) | "
                    f"flip={agg_stats['stratum:a10_boss_flip']} conf={agg_stats['stratum:a10_boss_confirm']} "
                    f"anch={agg_stats['stratum:a10_nonboss_anchor']} val={n_val_samples} ({t_puct:.1f}s)",
                    flush=True,
                )
            else:
                won_a0 = sum(1 for r in runs_meta if r["puct_outcome"] == "won")
                print(
                    f"[COLLECT {pname}] A0 anchor won={won_a0}/{len(seeds)} | "
                    f"a0_anchor={agg_stats['stratum:a0_anchor']} val={n_val_samples} ({t_puct:.1f}s)",
                    flush=True,
                )


def main() -> None:
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("gate", "collect"), required=True)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    p.add_argument("--value", type=Path, default=DEFAULT_VALUE)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--preset", default="", help="Override Boss preset for collect mode")
    p.add_argument("--gate-presets", default=",".join(GATE_PRESETS))
    p.add_argument("--parts", default="", help="Optional comma-separated part names to run")
    p.add_argument("--chunk-size", type=int, default=64, help="Seeds per resumable corpus shard (default 64 for <=16 GiB RAM)")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--heartbeat-s", type=float, default=60.0)
    p.add_argument("--allow-rebuilt-engine", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true")
    cli = p.parse_args()

    out_root = cli.out_root or default_out_root(cli.round)
    out_root.mkdir(parents=True, exist_ok=True)

    ns = verify_flywheel_disjoint(cli.round, prior_seed_sets())
    _, rt = setup_v115_runtime(
        cli.device,
        envs=cli.envs,
        require_exact_engine_sha=not cli.allow_rebuilt_engine,
    )
    device = torch.device(cli.device)

    policy, _ = load_entity_checkpoint(cli.policy, vocab_sha=V115_VOCAB_SHA)
    policy.to(device).eval().requires_grad_(False)
    vnet, _ = load_value_checkpoint(cli.value, vocab_sha=V115_VOCAB_SHA)
    vnet.to(device).eval().requires_grad_(False)

    pol_sha = file_sha256(cli.policy)
    val_sha = file_sha256(cli.value)

    plan = dict(
        schema="puct-flywheel-stage1-v1",
        mode=cli.mode,
        round=int(cli.round),
        smoke=bool(cli.smoke),
        runtime=rt,
        policy=dict(path=str(cli.policy), sha256=pol_sha),
        value=dict(path=str(cli.value), sha256=val_sha),
    )
    run_dir = out_root / ("gate" if cli.mode == "gate" else "corpus")
    run_dir.mkdir(parents=True, exist_ok=True)

    with managed_run(run_dir):
        if cli.force:
            write_json(run_dir / "manifest.json", plan)
        else:
            bind_manifest(run_dir, plan)
        if cli.mode == "gate":
            run_gate(cli, ns, out_root, policy, vnet, pol_sha, val_sha)
        else:
            run_collect(cli, ns, out_root, policy, vnet, pol_sha, val_sha)


if __name__ == "__main__":
    main()
