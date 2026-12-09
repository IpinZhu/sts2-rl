"""Diagnose whether Act 1 and Act 2 combat distillation transfer to later acts."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_student_state_distillation import (
    CHECKPOINTS, Engines, NORMAL, bare_observation, check_hash, checksum, cohort_rows,
    compare_pairs, decision_group, load_confirmed_policies, load_policy, paired, prepare_engine,
    read, rollout, run_lock, write_json, policy_batch,
)


ARMS = {"reference": (), "act1-only": (0,), "act2-only": (1,), "both": (0, 1)}


def evaluate_batch(engines, args, models, labels, candidate, seeds):
    results = [dict(seed=seed, arms={}) for seed in seeds]
    for arm, acts in ARMS.items():
        entries = [{} for _ in seeds]
        changes = [Counter() for _ in seeds]

        def choose(lane, step, obs, action, is_picker):
            act = int(obs.act)
            if act in (1, 2) and str(act + 1) not in entries[lane]:
                row = bare_observation(engines, obs)
                entries[lane][str(act + 1)] = dict(
                    step=step, floor=int(obs.floor), hp=int(obs.hp), max_hp=int(obs.max_hp),
                    deck=row.get("deck", []), relics=row.get("rel", []), potions=row.get("pot", []),
                    gold=row["g"][4],
                )
            if act in acts and decision_group(obs, is_picker) == "combat":
                position = engines.project(obs, candidate.power_ids)
                selected = int(candidate(*policy_batch([position], args.device)).argmax().item())
                if selected != action:
                    changes[lane][str(act + 1)] += 1
                return selected
            return action

        _, runs = rollout(engines, seeds, *models, labels, args.device, None,
                          args.step_limit, replay_action=choose)
        for row, run, entry, changed in zip(results, runs, entries, changes, strict=True):
            row["arms"][arm] = dict(run=run, entries=entry, changes=dict(changed))
            if arm != "reference" and not changed:
                base = row["arms"]["reference"]["run"]
                if base["outcome"] in NORMAL and run["outcome"] in NORMAL and base != run:
                    raise RuntimeError(f"Identical actions diverged for {row['seed']}")
        # With Act 1 frozen, Act 2's first observed entry must be identical.
        if arm == "act2-only":
            for row in results:
                left, right = (row["arms"][key] for key in ("reference", arm))
                if left["run"]["outcome"] in NORMAL and right["run"]["outcome"] in NORMAL:
                    if left["entries"].get("2") != right["entries"].get("2"):
                        raise RuntimeError(f"Act 2 intervention changed Act 1 prefix: {row['seed']}")
    return results


def summarize(rows):
    arms, contrasts = {}, {}
    for arm in ARMS:
        records = [row["arms"][arm] for row in rows]
        runs = [r["run"] for r in records]
        complete = [r for r in runs if r["outcome"] in NORMAL]
        resources = {}
        for act in ("2", "3"):
            entries = [r["entries"][act] for r in records if act in r["entries"]]
            resources[act] = None if not entries else dict(
                n=len(entries), hp_median=median(e["hp"] for e in entries),
                hp_percent_median=median(100 * e["hp"] / e["max_hp"] for e in entries),
                deck_size_median=median(len(e["deck"]) for e in entries),
                upgrades_median=median(sum(c[1] > 0 for c in e["deck"]) for e in entries),
                relics_median=median(len(e["relics"]) for e in entries),
                potions_median=median(len(e["potions"]) for e in entries),
                gold_median=median(e["gold"] for e in entries),
            )
        arms[arm] = dict(outcomes=dict(Counter(r["outcome"] for r in runs)),
                         act2=sum(r["act"] >= 1 for r in complete), act3=sum(r["act"] >= 2 for r in complete),
                         entry_resources=resources, changed_runs=sum(bool(r["changes"]) for r in records))
    for a, b in (("reference", "act1-only"), ("reference", "act2-only"),
                 ("reference", "both"), ("act1-only", "both"), ("act2-only", "both")):
        pairs = [(row["arms"][a]["run"], row["arms"][b]["run"]) for row in rows]
        contrasts[f"{b}_minus_{a}"] = dict(
            whole_run=compare_pairs(pairs, len(rows)),
            act2=paired(pairs, lambda r: r["act"] >= 1, len(rows)),
            act3=paired(pairs, lambda r: r["act"] >= 2, len(rows)),
        )
    return dict(seeds=len(rows), arms=arms, contrasts=contrasts)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "out", "confirm-from"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--eval-count", type=int, default=256)
    parser.add_argument("--eval-prefix", default="DS3E")
    parser.add_argument("--envs", type=int, default=8)
    args = parser.parse_args()
    if min(args.eval_count, args.envs) < 1 or not args.eval_prefix.isalnum() or not args.eval_prefix.isupper():
        parser.error("Use positive budgets and a distinct uppercase alphanumeric prefix")
    if args.eval_prefix == "DS2E":
        parser.error("DS2E was already used in the confirmation experiment")
    ref = read(args.ref / "manifest.json")
    envs = args.envs
    vocab, labels = prepare_engine(args, ref)
    args.envs = envs
    paths = [check_hash(args.package / CHECKPOINTS[name][0], ref["checkpoints"][name]) for name in ("frozen", "act3")]
    paths.append(check_hash(args.ref / "picker.pt", read(args.ref / "train-summary.json")["checkpoint_sha256"]))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    source = read(args.confirm_from / "manifest.json")
    plan = dict(environment=ref, models=[checksum(p) for p in paths], teacher_sha256=source["teacher_sha256"],
                eval_prefix=args.eval_prefix, eval_count=args.eval_count, envs=args.envs,
                code_sha256=checksum(Path(__file__)), arms=ARMS)
    candidates = load_confirmed_policies(args, models[0], plan)
    # JSON round-trip keeps the persisted manifest comparable on resume (tuple -> list).
    plan = json.loads(json.dumps(plan))
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("Stage-transfer manifest changed")
        if not manifest.exists():
            write_json(manifest, plan)
        rows = cohort_rows(args, "evaluation", args.eval_prefix, args.eval_count,
                           lambda engines, seeds: evaluate_batch(engines, args, models, labels, candidates["combat"], seeds))
        result = dict(status="complete", primary_metric="whole_run_wins", diagnostic=True, evaluation=summarize(rows))
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
