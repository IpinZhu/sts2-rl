"""Real-engine regression and 256-seed paired check for CombatStallGuard.

Part A reproduces known historical 6,000-step truncations (`LZJC0007A9`,
`LZJC000871`, `LZCE000E06`) with and without `CombatStallGuard`.
Part B compares frozen 3-Boss baseline with vs without `CombatStallGuard` on
256 fresh disjoint seeds (`LZUS000000`..`LZUS0000FF`) to verify zero silent
drift on non-triggered games, trigger frequency, and whole-game effect.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import study_entity_architecture as arch
from sts2_rl.local_core import (
    RUNS,
    TOLERANCE,
    assert_disjoint_seeds,
    bind_manifest,
    file_sha256,
    historical_seed_set,
    load_frozen_three_boss_baseline,
    managed_run,
    paired_win_summary,
    route_three_boss,
    setup_v115_runtime,
    stable_greedy_select,
    write_json,
    write_progress,
)
from sts2_rl.stall_guard import CombatStallGuard, GuardConfig


OUT = RUNS / "local-stall-guard-v1"
HOLDOUT_SEEDS = [f"LZUS{i:06X}" for i in range(256)]
WIDTH = 32


def run_games(engines, seeds, models, *, use_elite=False, pure_g2=False, use_guard=False, guard_cfg=None):
    games = [arch.Game(s) for s in seeds]
    tapes = [[] for _ in seeds]
    guards = [CombatStallGuard(guard_cfg or GuardConfig()) if use_guard else None for _ in seeds]
    results = [None] * len(seeds)
    commands = {i: arch.request(s) for i, s in enumerate(seeds)}
    counters = Counter()
    while commands:
        live, actions = {}, {}
        groups = defaultdict(list)
        for i, (obs, error) in engines.call(commands).items():
            g = games[i]
            status, reason = arch.outcome(obs, error, g.decisions, 6000)
            arch.set_frame(g, obs)
            if status:
                results[i] = dict(
                    run=arch.episode(g, status, reason),
                    tape=tapes[i],
                    guard=guards[i].summary() if guards[i] is not None else None,
                )
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            live[i] = obs
            if guards[i] is not None:
                guards[i].observe(obs)
            if obs.num_actions == 1:
                actions[i] = 0
                if guards[i] is not None:
                    guards[i].record_action(obs, 0, raw_choice=0, trigger=None)
                continue
            idx = 0 if pure_g2 else route_three_boss(obs, use_elite=use_elite)
            groups[idx].append((i, obs, arch.public_position(obs)))
        for idx, items in groups.items():
            lane_ids = [t[0] for t in items]
            obs_list = [t[1] for t in items]
            positions = [t[2] for t in items]
            lane_guards = [guards[i] for i in lane_ids] if use_guard else None
            chosen, raw, triggers = stable_greedy_select(
                models[idx],
                positions,
                obs_list=obs_list if use_guard else None,
                guards=lane_guards,
                tolerance=TOLERANCE,
                counters=counters,
            )
            for i, obs, act, r_act, trig in zip(lane_ids, obs_list, chosen, raw, triggers, strict=True):
                actions[i] = act
                if guards[i] is not None:
                    guards[i].record_action(obs, act, raw_choice=r_act, trigger=trig)
        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action")
            tapes[i].append(a)
            games[i].decisions += 1
        commands = {i: dict(op="step", action=actions[i]) for i in live}
    return results


def run_regression_cases(args, models):
    cases = [
        dict(name="LZJC0007A9_elite_same_turn", seed="LZJC0007A9", use_elite=True, pure_g2=False),
        dict(name="LZJC000871_base_cross_turn", seed="LZJC000871", use_elite=False, pure_g2=False),
        dict(name="LZCE000E06_g2_historical", seed="LZCE000E06", use_elite=False, pure_g2=True),
    ]
    report = []
    with arch.Engines(args, "stall-reg", 1) as engines:
        for spec in cases:
            off = run_games(
                engines,
                [spec["seed"]],
                models,
                use_elite=spec["use_elite"],
                pure_g2=spec["pure_g2"],
                use_guard=False,
            )[0]
            on = run_games(
                engines,
                [spec["seed"]],
                models,
                use_elite=spec["use_elite"],
                pure_g2=spec["pure_g2"],
                use_guard=True,
            )[0]
            entry = dict(
                name=spec["name"],
                seed=spec["seed"],
                without_guard=off["run"],
                with_guard=on["run"],
                guard=on["guard"],
            )
            report.append(entry)
            print(
                f"[regression] {spec['name']}: off={off['run']['outcome']}({off['run']['decisions']} steps)"
                f" -> on={on['run']['outcome']}({on['run']['decisions']} steps)"
                f" triggers={on['guard']['total_triggers']} (same={on['guard']['same_turn_triggers']}, cross={on['guard']['cross_turn_triggers']})",
                flush=True,
            )
    return report


def run_holdout(args, models):
    rows = []
    triggered_cases = []
    exact_match_untriggered = 0
    untriggered_total = 0
    with arch.Engines(args, "stall-holdout", WIDTH) as engines:
        for start in range(0, len(HOLDOUT_SEEDS), WIDTH):
            block = HOLDOUT_SEEDS[start : start + WIDTH]
            off_batch = run_games(engines, block, models, use_guard=False)
            on_batch = run_games(engines, block, models, use_guard=True)
            for off, on in zip(off_batch, on_batch, strict=True):
                g_info = on["guard"]
                same_tape = off["tape"] == on["tape"]
                if g_info["total_triggers"] == 0:
                    untriggered_total += 1
                    if not same_tape or off["run"] != on["run"]:
                        raise ValueError(f"Silent drift without trigger on {off['run']['seed']}")
                    exact_match_untriggered += 1
                else:
                    triggered_cases.append(
                        dict(
                            seed=off["run"]["seed"],
                            Base=off["run"],
                            Guarded=on["run"],
                            guard=g_info,
                        )
                    )
                rows.append(
                    dict(
                        seed=off["run"]["seed"],
                        Base=off["run"]["outcome"],
                        Guarded=on["run"]["outcome"],
                        Base_steps=off["run"]["decisions"],
                        Guarded_steps=on["run"]["decisions"],
                        triggers=g_info["total_triggers"],
                        same_turn=g_info["same_turn_triggers"],
                        cross_turn=g_info["cross_turn_triggers"],
                        same_tape=same_tape,
                    )
                )
            write_progress(OUT, "holdout", len(rows), len(HOLDOUT_SEEDS))
            print(f"[holdout] {len(rows)}/{len(HOLDOUT_SEEDS)} triggered={len(triggered_cases)}", flush=True)
    return dict(
        count=len(rows),
        untriggered=untriggered_total,
        exact_match_untriggered=exact_match_untriggered,
        triggered_games=len(triggered_cases),
        total_same_turn_triggers=sum(r["same_turn"] for r in rows),
        total_cross_turn_triggers=sum(r["cross_turn"] for r in rows),
        paired=paired_win_summary(rows, "Base", "Guarded"),
        outcomes=dict(
            Base=dict(Counter(r["Base"] for r in rows)),
            Guarded=dict(Counter(r["Guarded"] for r in rows)),
        ),
        triggered_cases=triggered_cases,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--regression-only", action="store_true")
    opt = parser.parse_args()

    args, runtime_info = setup_v115_runtime("cuda", envs=WIDTH)
    models, baseline_meta = load_frozen_three_boss_baseline("cuda", include_elite=True)
    assert_disjoint_seeds(historical_seed_set(), HOLDOUT_SEEDS)

    args.out = OUT
    plan = dict(
        schema="local-stall-guard-v1",
        runtime=runtime_info,
        weights=baseline_meta["weights"],
        guard_config=GuardConfig().__dict__,
        holdout_prefix="LZUS",
        holdout_count=len(HOLDOUT_SEEDS),
        driver=file_sha256(Path(__file__)),
        guard_code=file_sha256(ROOT / "sts2_rl/stall_guard.py"),
        core_code=file_sha256(ROOT / "sts2_rl/local_core.py"),
    )
    with managed_run(OUT):
        bind_manifest(OUT, plan)
        write_progress(OUT, "regression", 0, 3)
        reg = run_regression_cases(args, models)
        summary = dict(status="regression_only" if opt.regression_only else "complete", plan=plan, regression=reg)
        if not opt.regression_only:
            summary["holdout"] = run_holdout(args, models)
            print("[holdout summary]", summary["holdout"]["paired"], flush=True)
            print("[holdout triggers]", summary["holdout"]["triggered_games"], "/", len(HOLDOUT_SEEDS), flush=True)
        write_json(OUT / "summary.json", summary)
        write_progress(OUT, "complete", len(HOLDOUT_SEEDS), len(HOLDOUT_SEEDS), status="complete")


if __name__ == "__main__":
    main()
