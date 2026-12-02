"""Collect new Act 2 preferences and evaluate two objectives with and without a skip gate."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, time

import torch

from picker import CHECKPOINTS, Engines, checksum, compare_pairs, load_policy, paired, rollout, write_json
from preference_picker import (
    AUX_WEIGHT, KL_WEIGHT, LR, MAX_KL, check_hash, checked_batch, collect_batch, label_pair,
    first_change, prepare_engine, read, trace_batch, training_data_hash, updates,
)
from scripts.train_alphadefect_ppo import atomic_write


COLLECT_PREFIX = "Y4C1"
EVAL_PREFIX = "Y4E1"
GATE = 0.0158
OBJECTIVES = {"win": False, "win_act3": True}
ARMS = ("reference", "win", "win_gated", "win_act3", "win_act3_gated")
BATCH_SIZE = 32
UPDATE_BUDGETS = (128, 64, 32)


def grouped_seeds(prefix, offset, envs, limit=None):
    end = offset + envs if limit is None else min(offset + envs, limit)
    return [f"{prefix}{i:05X}" for i in range(offset, end)]


def phase_deadline(epoch):
    return monotonic() + (epoch - time())


def load_reference(args, plan):
    ref = read(args.ref / "manifest.json")
    if any(ref[key] != value for key, value in plan["source_environment"].items()):
        raise ValueError("The run environment differs from the original PPO")
    vocab, labels = prepare_engine(args, ref)
    hashes = {name: ref["checkpoints"][name] for name in ("frozen", "act3")}
    paths = [check_hash(args.package / CHECKPOINTS[name][0], digest) for name, digest in hashes.items()]
    paths.append(check_hash(args.ref / "picker.pt", plan["reference_sha256"]))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    return models, labels


def load_inputs(args):
    ref = read(args.ref / "manifest.json")
    proposal = read(args.deck_run / "summary.json")
    plan = proposal["manifest"]
    if (proposal["status"] != "complete" or plan["scope"] != "act2_card_rewards"
            or {COLLECT_PREFIX, EVAL_PREFIX} & {ref["train_prefix"], ref["eval_prefix"],
                                                 plan["calibration_prefix"], plan["eval_prefix"]}):
        raise ValueError("Expected the completed Act 2 deck evaluation and its original PPO")
    models, labels = load_reference(args, plan)
    digest = proposal["training"]["checkpoint_sha256"]
    plan = dict(source_environment=plan["source_environment"], reference_sha256=plan["reference_sha256"],
                proposal_sha256=digest, collect_prefix=COLLECT_PREFIX, eval_prefix=EVAL_PREFIX,
                shards=args.shards, envs_per_shard=args.envs_per_shard, collect_seconds=args.collect_seconds,
                total_seconds=args.total_seconds, eval_count=args.eval_count, skip_gate=GATE, arms=list(ARMS),
                learning_rate=LR, kl_weight=KL_WEIGHT, max_training_kl=MAX_KL, aux_weight=AUX_WEIGHT,
                batch_size=BATCH_SIZE, fit_budgets=list(UPDATE_BUDGETS),
                primary="win_gated_minus_win.wins")
    args.envs = args.envs_per_shard
    return models, labels, plan


def collect_shard(args, engines, models, labels, digest, deadline):
    path = check_hash(args.deck_run / "policies.pt", digest)
    proposal = deepcopy(models[2])
    proposal.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["existing"])
    folder = args.out / "collection"
    folder.mkdir(exist_ok=True)
    done = 0
    counts = Counter()
    for group in count(args.shard, args.shards):
        offset = group * args.envs
        seeds = grouped_seeds(COLLECT_PREFIX, offset, args.envs)
        path = folder / f"{offset:06d}.json"
        if path.is_file():
            records = checked_batch(path, seeds, "rows")["rows"]
        else:
            if monotonic() >= deadline:
                break
            records = collect_batch(engines, args, seeds, (*models, proposal), labels, deadline=deadline)
            if records is None:
                break
            write_json(path, {"rows": records})
        counts.update(record["label"]["endpoint"] for record in records if record["label"] is not None)
        done += len(seeds)
        if done % 64 == 0:
            print(f"COLLECT shard={args.shard + 1} seeds={done} labels={dict(counts)}", flush=True)
    print(f"COLLECT_DONE shard={args.shard + 1} seeds={done} labels={dict(counts)}", flush=True)


def fit_models(args, reference):
    folder = args.out / "collection"
    paths = sorted(folder.glob("*.json"))
    rows = {"win": [], "act3": []}
    for path in paths:
        seeds = grouped_seeds(COLLECT_PREFIX, int(path.stem), args.envs)
        for record in checked_batch(path, seeds, "rows")["rows"]:
            label = record["label"]
            if label is None:
                continue
            if record["status"] != "compared" or label != label_pair(record["reference"], record["alternative"],
                                                                       record["sample"]):
                raise ValueError(f"Invalid collected label for {record['seed']}")
            rows[label["endpoint"]].append(record)
    sample = dict(seeds=len(paths) * args.envs, labels={name: len(data) for name, data in rows.items()},
                  training_data_sha256=training_data_hash(rows))
    print("DATA", json.dumps(sample), flush=True)
    summary_path = args.out / "fit.json"
    checkpoint = args.out / "policies.pt"
    if summary_path.is_file():
        summary = read(summary_path)
        if summary["data"] != sample:
            raise ValueError("Collected data changed after fitting")
        if summary["status"] == "complete":
            check_hash(checkpoint, summary["checkpoint_sha256"])
        return summary
    if not all(rows.values()):
        summary = dict(status="insufficient_labels", data=sample)
    else:
        summary = dict(status="kl_limit_exceeded", data=sample)
        for steps in UPDATE_BUDGETS:
            states, metrics = {}, {}
            for name, use_aux in OBJECTIVES.items():
                model, metrics[name] = updates(reference, rows["win"], args.device, batch_size=BATCH_SIZE,
                                               update_count=steps, auxiliary_rows=rows["act3"] if use_aux else ())
                states[name] = model.state_dict()
            summary["arms"] = metrics
            if all(arm["after"]["kl"] <= MAX_KL for arm in metrics.values()):
                atomic_write(checkpoint, lambda path: torch.save(states, path))
                summary.update(status="complete", checkpoint_sha256=checksum(checkpoint))
                break
    write_json(summary_path, summary)
    print("FIT", json.dumps(summary), flush=True)
    return summary


def skip_gate(reference, candidate, labels, counts, *, observe=None):
    skip_key = labels.index("ALT:SKIP")

    def rule(batch, lanes, observations):
        base, adapted = reference(*batch), candidate(*batch)
        base_actions, new_actions = base.argmax(dim=-1), adapted.argmax(dim=-1)
        indices = torch.arange(base.size(0), device=base.device)
        skip_actions = torch.tensor(
            [next((i for i, option in enumerate(row["c"]) if option[3] == skip_key), -1)
             for row in observations], device=base.device,
        )
        to_skip = (new_actions == skip_actions) & (base_actions != new_actions)
        margins = base[indices, base_actions] - base[indices, new_actions]
        veto = to_skip & (margins >= GATE)
        counts["proposed_take_to_skip"] += int(to_skip.sum())
        counts["vetoed"] += int(veto.sum())
        if observe is not None:
            observe(lanes, observations, base, adapted, veto)
        return torch.where(veto[:, None], base, adapted)

    return rule


def read_eval(path, seeds):
    record = read(path)
    if set(record["arms"]) != set(ARMS) or any([row["seed"] for row in record["arms"][arm]] != seeds for arm in ARMS):
        raise ValueError(f"Saved evaluation batch has an invalid seed or arm at {path}")
    return record


def load_adapted(args, reference, fit):
    checkpoint = check_hash(args.out / "policies.pt", fit["checkpoint_sha256"])
    states = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapted = {name: deepcopy(reference) for name in OBJECTIVES}
    for name, model in adapted.items():
        model.load_state_dict(states[name])
    return adapted


def eval_shard(args, engines, models, labels, deadline):
    frozen, specialist, reference = models
    adapted = load_adapted(args, reference, read(args.out / "fit.json"))
    folder = args.out / "evaluation"
    folder.mkdir(exist_ok=True)
    done = 0
    for offset in range(args.shard * args.envs, args.eval_count, args.shards * args.envs):
        seeds = grouped_seeds(EVAL_PREFIX, offset, args.envs, args.eval_count)
        path = folder / f"{offset:06d}.json"
        if path.is_file():
            read_eval(path, seeds)
        else:
            gates = {name: Counter() for name in ARMS if name.endswith("_gated")}
            rules = {name: skip_gate(reference, adapted[name.removesuffix("_gated")], labels, gates[name])
                     for name in gates}
            common = (engines, seeds, frozen, specialist, reference, labels, args.device, deadline, args.step_limit)
            outcomes = {}
            for name in ARMS:
                result = rollout(*common, act2_reward=adapted.get(name), act2_rule=rules.get(name))
                if result is None:
                    break
                outcomes[name] = result[1]
            if len(outcomes) != len(ARMS):
                break
            write_json(path, dict(arms=outcomes, gates=gates))
        done += len(seeds)
        if done % 64 == 0:
            print(f"EVAL shard={args.shard + 1} paired_seeds={done}", flush=True)
    print(f"EVAL_DONE shard={args.shard + 1} paired_seeds={done}", flush=True)


def evaluate_summary(args):
    arms = {name: [] for name in ARMS}
    gates = {name: Counter() for name in ARMS if name.endswith("_gated")}
    for path in sorted((args.out / "evaluation").glob("*.json")):
        seeds = grouped_seeds(EVAL_PREFIX, int(path.stem), args.envs, args.eval_count)
        record = read_eval(path, seeds)
        for name, rows in record["arms"].items():
            arms[name].extend(rows)
        for name, counts in record["gates"].items():
            gates[name].update(counts)
    comparisons = {}
    pairs = [("reference", name) for name in ARMS[1:]] + [
        ("win", "win_gated"), ("win_act3", "win_act3_gated"),
        ("win", "win_act3"), ("win_gated", "win_act3_gated"),
    ]
    for base, candidate in pairs:
        rows = list(zip(arms[base], arms[candidate], strict=True))
        result = compare_pairs(rows, args.eval_count)
        result["act3"] = paired(rows, lambda row: row["act"] >= 2, args.eval_count)
        comparisons[f"{candidate}_minus_{base}"] = result
    results = {
        name: dict(outcomes=dict(Counter(row["outcome"] for row in rows)),
                   act3=sum(row["act"] is not None and row["act"] >= 2 for row in rows),
                   boss_entries=sum(row["boss_entry"] is not None for row in rows))
        for name, rows in arms.items()
    }
    return dict(attempted=len(arms["reference"]), planned=args.eval_count, arms=results, gate=gates, paired=comparisons)


def diagnosis_batches(run, plan, evaluation):
    gated = [name for name in ARMS if name.endswith("_gated")]
    reference = []
    batches = []
    losses = Counter()
    count, envs = plan["eval_count"], plan["envs_per_shard"]
    for offset in range(0, count, envs):
        seeds = grouped_seeds(EVAL_PREFIX, offset, envs, count)
        arms = read_eval(run / "evaluation" / f"{offset:06d}.json", seeds)["arms"]
        reference.extend(arms["reference"])
        targets = {
            name: [i for i, row in enumerate(arms[name])
                   if arms["reference"][i]["outcome"] == "won" and row["outcome"] == "lost"]
            for name in gated
        }
        if any(targets.values()):
            batches.append((seeds, arms, targets))
            for name, lanes in targets.items():
                losses[name] += len(lanes)
    if dict(Counter(row["outcome"] for row in reference)) != evaluation["arms"]["reference"]["outcomes"]:
        raise ValueError("Saved PPO outcomes differ from the summary")
    for name in gated:
        expected = evaluation["paired"][f"{name}_minus_reference"]["wins"]["lost"]
        if losses[name] != expected:
            raise ValueError(f"Saved games differ from the reported losses for {name}")
    lost = [row for row in reference if row["outcome"] == "lost"]
    floors = Counter((row["act"] + 1, row["floor"]) for row in lost)
    profile = dict(
        outcomes=evaluation["arms"]["reference"]["outcomes"],
        losses_by_act=dict(sorted(Counter(row["act"] + 1 for row in lost).items())),
        top_loss_floors=[dict(act=act, floor=floor, losses=n) for (act, floor), n in floors.most_common(10)],
        final_boss_losses=sum(row["boss_entry"] is not None for row in lost),
    )
    return batches, profile


def diagnose_batch(engines, common, arms, targets, models, adapted, labels):
    reference = models[2]
    outcomes, base_traces = trace_batch(engines, common, set().union(*targets.values()), None)
    cases = []
    for name, lanes in targets.items():
        if not lanes:
            continue
        reward_scores = {lane: [] for lane in lanes}

        def observe(lane_ids, rows, base, trained, veto):
            for index, lane in enumerate(lane_ids):
                if lane in reward_scores:
                    n = len(rows[index]["c"])
                    reward_scores[lane].append((base[index, :n].tolist(), trained[index, :n].tolist(),
                                                bool(veto[index])))

        candidate = adapted[name.removesuffix("_gated")]
        gate = skip_gate(reference, candidate, labels, Counter(), observe=observe)
        fitted_outcomes, fitted_traces = trace_batch(engines, common, lanes, gate)
        for lane in lanes:
            if outcomes[lane] != arms["reference"][lane] or fitted_outcomes[lane] != arms[name][lane]:
                raise RuntimeError(f"{outcomes[lane]['seed']} did not reproduce its saved results for {name}")
            step, base, fitted, row = first_change(base_traces[lane], fitted_traces[lane])
            index = sum(frame[1] is not None for frame in fitted_traces[lane][:step])
            base_scores, fitted_scores, vetoed = reward_scores[lane][index]
            options = [labels[card[1]] if card else labels[key] for _, card, _, key, *_ in row["c"]]
            base_action, changed_action = base[1], fitted[1]
            if (vetoed or max(range(len(options)), key=base_scores.__getitem__) != base_action
                    or max(range(len(options)), key=fitted_scores.__getitem__) != changed_action):
                raise RuntimeError("Recorded gate logits do not explain the replayed action")
            take_skip_gap = (base_scores[base_action] - base_scores[options.index("ALT:SKIP")]
                             if "ALT:SKIP" in options else None)
            first, second = ("skip" if options[action] == "ALT:SKIP" else "take"
                             for action in (base_action, changed_action))
            swapped, _ = trace_batch(engines, common, [lane], None, {lane: (step, base, changed_action)})
            restored, _ = trace_batch(engines, common, [lane], gate, {lane: (step, fitted, base_action)})
            cases.append(dict(
                seed=outcomes[lane]["seed"], arm=name, step=step, floor=row["g"][1],
                direction=f"{first}_to_{second}", reference_choice=options[base_action],
                gated_choice=options[changed_action], reference_choice_minus_skip=take_skip_gap,
                options=options, reference_logits=base_scores, fitted_logits=fitted_scores,
                original_reference=outcomes[lane]["outcome"], original_gated=fitted_outcomes[lane]["outcome"],
                reference_force_gated_once=swapped[lane]["outcome"],
                gated_force_reference_once=restored[lane]["outcome"],
            ))
    return cases


def diagnose(args):
    summary = read(args.out / "summary.json")
    manifest = read(args.out / "manifest.json")
    fit = read(args.out / "fit.json")
    plan = manifest["plan"]
    if (summary["status"] != "complete" or summary["manifest"] != manifest or summary["fit"] != fit
            or plan["eval_prefix"] != EVAL_PREFIX or plan["skip_gate"] != GATE
            or summary["evaluation"]["attempted"] != plan["eval_count"]):
        raise ValueError("Expected the completed overnight run with its original gate and seed set")
    batches, profile = diagnosis_batches(args.out, plan, summary["evaluation"])
    models, labels = load_reference(args, plan)
    adapted = load_adapted(args, models[2], fit)
    envs = plan["envs_per_shard"]
    cases = []
    if batches:
        with TemporaryDirectory(prefix="overnight-diagnosis-", dir=args.scratch) as scratch:
            runtime = Namespace(out=Path(scratch), engine_timeout=45)
            with Engines(runtime, "overnight-diagnosis", envs) as engines:
                for seeds, arms, targets in batches:
                    common = (engines, seeds, *models, labels, args.device, None, args.step_limit)
                    cases.extend(diagnose_batch(engines, common, arms, targets, models, adapted, labels))
    print(json.dumps(dict(status="complete", skip_gate=GATE, reference=profile, lost_wins=cases),
                     indent=2, allow_nan=False))


def run_shards(args, phase):
    bootstrap = os.environ.get("STS2_OVERNIGHT_BOOTSTRAP")
    command = [sys.executable, "-u"]
    if bootstrap:
        command += ["-c", bootstrap, os.environ["STS2_OVERNIGHT_BUNDLE"]]
    else:
        command.append(str(Path(__file__).resolve()))
    processes = []
    try:
        for shard in range(args.shards):
            processes.append(subprocess.Popen(command + sys.argv[1:] + ["--phase", phase, "--shard", str(shard)]))
        results = [process.wait() for process in processes]
        if any(results):
            raise RuntimeError(f"{phase} worker exit codes: {results}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--deck-run", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--envs-per-shard", type=int, default=2)
    parser.add_argument("--collect-seconds", type=int, default=14400)
    parser.add_argument("--total-seconds", type=int, default=21600)
    parser.add_argument("--eval-count", type=int, default=2048)
    parser.add_argument("--phase", choices=("collect", "eval"))
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.diagnose:
        diagnose(args)
        return
    if args.deck_run is None:
        parser.error("--deck-run is required for overnight training")
    if (min(args.shards, args.envs_per_shard, args.eval_count) < 1
            or not 0 < args.collect_seconds < args.total_seconds
            or (args.phase and not (args.shard is not None and 0 <= args.shard < args.shards))):
        parser.error("Invalid worker count, time budget, or shard")
    models, labels, plan = load_inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.is_file():
        manifest = read(path)
        if manifest["plan"] != plan:
            raise ValueError("The existing overnight run has a different plan")
    else:
        if args.phase:
            raise ValueError("The supervisor has not saved the run plan")
        manifest = dict(plan=plan, started=time())
        write_json(path, manifest)
    collect_end = manifest["started"] + args.collect_seconds
    total_end = manifest["started"] + args.total_seconds
    if args.phase:
        runtime = Namespace(out=args.out, engine_timeout=45)
        with Engines(runtime, f"{args.phase}-{args.shard}", args.envs) as engines:
            if args.phase == "collect":
                collect_shard(args, engines, models, labels, plan["proposal_sha256"], phase_deadline(collect_end))
            else:
                eval_shard(args, engines, models, labels, phase_deadline(total_end))
        return
    print("OVERNIGHT", json.dumps(plan), flush=True)
    if time() < collect_end:
        run_shards(args, "collect")
    fit = fit_models(args, models[2])
    report = dict(status=fit["status"], manifest=manifest, fit=fit)
    if fit["status"] == "complete":
        if time() < total_end:
            run_shards(args, "eval")
        result = evaluate_summary(args)
        report.update(status="complete" if result["attempted"] == args.eval_count else "partial_evaluation",
                      evaluation=result)
    write_json(args.out / "summary.json", report)
    print("OVERNIGHT_DONE", report["status"], flush=True)


if __name__ == "__main__":
    main()
