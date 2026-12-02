"""Collect and learn from single-action Act 2 picker comparisons."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

from picker import (
    CHECKPOINTS, Engines, NORMAL, checksum, compare_pairs, load_policy, paired,
    policy_batch, public_hash, rollout, write_json,
)
from sts2_rl.online_ppo import ActorCritic, reference_kl
from sts2_rl.student import encode
from scripts.train_alphadefect_ppo import export_policy


TRAIN_PREFIX = "P3F8"
EVAL_PREFIX = "Q3F8"
REPLICATION_PREFIX = "R3F8"
REPLICATION_COUNT = 4096
EXPANSION_PREFIX = "S3F8"
EXPANSION_COUNT = 2400
V2_EVAL_PREFIX = "T3F8"
V2_EVAL_COUNT = 4096
V2_BATCH_SIZE = 13
PREFERENCE_V1_SHA256 = "49b02f5a604244ea205acc18385e0ceb3bac7a7e762ca8df55154e27088e8caf"
LR = 1e-5
KL_WEIGHT = 1.
AUX_WEIGHT = 0.25
MAX_KL = 0.02
UPDATES = 32
MIN_WIN_PAIRS = 12
MIN_FALLBACK_PAIRS = 16


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Unexpected SHA-256: {path}")
    return path


def bare_observation(engines, obs):
    row = engines.describe(obs, 0, np.zeros(obs.num_actions))
    for name in ("a", "pr", "teacher_probs"):
        row.pop(name, None)
    return row


def trace_batch(engines, common, lanes, rule, forces=None):
    frames = {lane: [] for lane in lanes}
    applied = set()
    forces = forces or {}

    def record(lane, step, obs, action, is_picker):
        if lane not in frames:
            return action
        frame = (public_hash(obs), action, is_picker)
        force = forces.get(lane)
        if force is not None and step == force[0]:
            if frame != force[1] or not is_picker or obs.act != 1 or not 0 <= force[2] < obs.num_actions:
                raise RuntimeError("Single-action replay did not reach the original Act 2 frame")
            action = force[2]
            applied.add(lane)
        row = bare_observation(engines, obs) if is_picker and obs.act == 1 else None
        frames[lane].append((frame, row))
        return action

    results = rollout(*common, act2_rule=rule, replay_action=record)[1]
    if applied != forces.keys():
        raise RuntimeError("Failed to apply every planned single-action replacement")
    return results, frames


def first_change(reference, alternative):
    for step, ((base, row), (other, other_row)) in enumerate(zip(reference, alternative)):
        if (base[0], base[2]) != (other[0], other[2]):
            raise RuntimeError(f"Replay frames differ before an action divergence at step {step}")
        if base[1] != other[1]:
            if row is None or row != other_row:
                raise RuntimeError(f"The first difference is outside the shared Act 2 reward at step {step}")
            return step, base, other, row
    raise RuntimeError("A changed win has no reproduced action divergence")


def append_decision(digest, frame_hash, action):
    digest.update(bytes.fromhex(frame_hash))
    digest.update(action.to_bytes(4, "little"))


def label_pair(base, alternate, sample):
    if base["outcome"] not in NORMAL or alternate["outcome"] not in NORMAL:
        return None
    if base["outcome"] != alternate["outcome"]:
        endpoint = "win"
        base_preferred = base["outcome"] == "won"
    elif (base["act"] >= 2) != (alternate["act"] >= 2):
        endpoint = "act3"
        base_preferred = base["act"] >= 2
    else:
        return None
    a, b = sample["reference_action"], sample["alternative_action"]
    return dict(endpoint=endpoint, preferred=a if base_preferred else b,
                rejected=b if base_preferred else a)


def collect_batch(engines, args, seeds, models, labels, *, deadline=None):
    frozen, specialist, reference, lower = models
    rng = [random.Random(seed) for seed in seeds]
    targets = [None] * len(seeds)
    counts = [0] * len(seeds)
    digests = [sha256() for _ in seeds]

    def choose(i, step, obs, action, is_picker):
        if obs.act >= 2 or (targets[i] and targets[i]["source"] == "disagreement"):
            return action
        frame_hash = public_hash(obs)
        if obs.act == 1 and is_picker:
            position = engines.project(obs, lower.power_ids)
            scores = lower(*policy_batch([position], args.device))[0].tolist()
            alternative = max(range(obs.num_actions), key=scores.__getitem__)
            counts[i] += 1
            disagreement = alternative != action
            if disagreement or rng[i].randrange(counts[i]) == 0:
                observation = bare_observation(engines, obs)
                if not disagreement:
                    skip = [j for j, candidate in enumerate(observation["c"]) if labels[candidate[3]] == "ALT:SKIP"]
                    if len(skip) != 1:
                        append_decision(digests[i], frame_hash, action)
                        return action
                    skip = skip[0]
                    alternative = skip if action != skip else max(
                        (j for j in range(obs.num_actions) if j != skip), key=scores.__getitem__)
                targets[i] = dict(step=step, frame_hash=frame_hash, prefix_hash=digests[i].hexdigest(),
                                  observation=observation, reference_action=action, alternative_action=alternative,
                                  source="disagreement" if disagreement else "take_vs_skip")
        append_decision(digests[i], frame_hash, action)
        return action

    common = (engines, seeds, frozen, specialist, reference, labels, args.device, deadline, args.step_limit)
    played = rollout(*common, replay_action=choose)
    if played is None:
        return None
    base = played[1]
    digests = [sha256() for _ in seeds]
    applied = [False] * len(seeds)

    def intervene(i, step, obs, action, is_picker):
        target = targets[i]
        if target is None or step > target["step"]:
            return action
        frame_hash = public_hash(obs)
        if step < target["step"]:
            append_decision(digests[i], frame_hash, action)
        elif (is_picker and obs.act == 1 and action == target["reference_action"]
              and frame_hash == target["frame_hash"] and digests[i].hexdigest() == target["prefix_hash"]):
            applied[i] = True
            return target["alternative_action"]
        return action

    alternate = [None] * len(seeds)
    if any(targets):
        played = rollout(*common, replay_action=intervene)
        if played is None:
            return None
        alternate = played[1]
    records = []
    for seed, target, did_apply, a, b in zip(seeds, targets, applied, base, alternate, strict=True):
        label = label_pair(a, b, target) if did_apply else None
        status = "compared" if did_apply else "prefix_mismatch" if target else "no_target"
        records.append(dict(seed=seed, status=status, sample=target, reference=a,
                            alternative=b if target else None, label=label))
    return records


def checked_batch(path, seeds, key=None):
    batch = read(path)
    arms = batch.values() if key is None else (batch[key],)
    if any([row["seed"] for row in arm] != seeds for arm in arms):
        raise ValueError(f"Saved batch does not match the planned seed order: {path}")
    return batch


def collect(args, engines, models, labels, *, prefix=TRAIN_PREFIX, resume=False):
    folder = args.out / "collection"
    folder.mkdir(exist_ok=True)
    training_rows = []
    totals = Counter()
    label_directions = {"win": Counter(), "act3": Counter()}
    sample_sources = Counter()
    win_label_floors = Counter()
    for offset in range(0, args.max_collect, args.envs):
        end = min(offset + args.envs, args.max_collect)
        seeds = [f"{prefix}{i:05X}" for i in range(offset, end)]
        path = folder / f"{offset:04d}.json"
        if resume and path.is_file():
            rows = checked_batch(path, seeds, "rows")["rows"]
        else:
            rows = collect_batch(engines, args, seeds, models, labels)
            write_json(path, {"rows": rows})
        for row in rows:
            totals[row["status"]] += 1
            a, b = row["reference"], row["alternative"]
            if row["status"] == "compared":
                sample_sources[row["sample"]["source"]] += 1
            if row["status"] == "compared" and (a["outcome"] not in NORMAL or b["outcome"] not in NORMAL):
                totals["incomplete_pairs"] += 1
            if row["label"] is not None:
                training_rows.append(row)
                label = row["label"]
                totals[label["endpoint"]] += 1
                if label["endpoint"] == "win":
                    win_label_floors[str(row["sample"]["observation"]["g"][1])] += 1
                candidates = row["sample"]["observation"]["c"]
                preferred = "skip" if labels[candidates[label["preferred"]][3]] == "ALT:SKIP" else "take"
                rejected = "skip" if labels[candidates[label["rejected"]][3]] == "ALT:SKIP" else "take"
                label_directions[label["endpoint"]][f"{preferred}_over_{rejected}"] += 1
        if end % 64 == 0 or end == args.max_collect:
            print("COLLECT", end, json.dumps(dict(totals)), flush=True)
        if end >= args.collect_count and totals["win"] >= MIN_WIN_PAIRS:
            break
    diagnostics = dict(collected_seeds=end, counts=dict(totals), label_directions=label_directions,
                       sample_sources=sample_sources, win_label_floors=win_label_floors)
    write_json(args.out / "collection-summary.json", diagnostics)
    return diagnostics, training_rows


def updates(reference, rows, device, *, batch_size=32, deck_features=None, update_count=UPDATES, auxiliary_rows=()):
    model = deepcopy(reference).to(device).train()
    if deck_features is not None:
        deck_features.expand(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    def encode_rows(examples):
        data = []
        for row in examples:
            observation = row["sample"]["observation"]
            extra = deck_features.for_row(observation) if deck_features is not None else None
            data.append((encode(observation, reference.power_ids), row["label"], extra))
        return data

    data = encode_rows(rows)
    auxiliary = encode_rows(auxiliary_rows)
    rng = random.Random(261130)
    auxiliary_rng = random.Random(261131)

    def metrics(part):
        positions, labels, extra = zip(*part, strict=True)
        batch = policy_batch(positions, device)
        with torch.no_grad():
            teacher = reference(*batch)
        logits = model(*(deck_features.add_to_batch(batch, extra) if deck_features is not None else batch))
        preferred = torch.tensor([label["preferred"] for label in labels], device=device)
        rejected = torch.tensor([label["rejected"] for label in labels], device=device)
        weights = torch.tensor([1. if label["endpoint"] == "win" else AUX_WEIGHT for label in labels], device=device)
        indices = torch.arange(len(part), device=device)
        delta = logits[indices, preferred] - logits[indices, rejected]
        loss = (weights * F.softplus(-delta)).mean()
        return loss, reference_kl(teacher, logits, batch[-1]).mean(), delta.gt(0).float().mean()

    with torch.no_grad():
        before = [value.item() for value in metrics(data)]
    for _ in range(update_count):
        part = rng.sample(data, min(batch_size, len(data)))
        loss, kl, _ = metrics(part)
        objective = loss + KL_WEIGHT * kl
        if auxiliary:
            part = auxiliary_rng.sample(auxiliary, min(batch_size, len(auxiliary)))
            auxiliary_loss, auxiliary_kl, _ = metrics(part)
            objective = objective + auxiliary_loss + (AUX_WEIGHT * KL_WEIGHT) * auxiliary_kl
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        after = [value.item() for value in metrics(data)]
    return model.eval(), dict(updates=update_count, train_rows=len(rows), before=dict(zip(("loss", "kl", "pair_accuracy"), before)),
                              after=dict(zip(("loss", "kl", "pair_accuracy"), after)))


def evaluate(args, engines, models, candidate, labels, *, prefix=EVAL_PREFIX, resume=False):
    folder = args.out / "evaluation"
    folder.mkdir(exist_ok=True)
    frozen, specialist, reference = models[:3]
    rows = {"reference": [], "preference": []}
    for offset in range(0, args.eval_count, args.envs):
        end = min(offset + args.envs, args.eval_count)
        seeds = [f"{prefix}{i:05X}" for i in range(offset, end)]
        path = folder / f"{offset:04d}.json"
        if resume and path.is_file():
            batch = checked_batch(path, seeds)
            if batch.keys() != rows.keys():
                raise ValueError(f"Saved evaluation batch has unexpected policies: {path}")
        else:
            common = (engines, seeds, frozen, specialist, reference, labels, args.device, None, args.step_limit)
            batch = dict(reference=rollout(*common)[1], preference=rollout(*common, act2_reward=candidate)[1])
            write_json(path, batch)
        for name, arm in batch.items():
            rows[name].extend(arm)
        if end % 128 == 0 or end == args.eval_count:
            print(f"EVAL {end}/{args.eval_count}", flush=True)
    pairs = list(zip(rows["reference"], rows["preference"], strict=True))
    result = compare_pairs(pairs, args.eval_count)
    result["act3"] = paired(pairs, lambda row: row["act"] >= 2, args.eval_count)
    return dict(planned=args.eval_count, paired=result,
                arms={name: dict(outcomes=dict(Counter(row["outcome"] for row in arm)),
                                 act3=sum(row["act"] is not None and row["act"] >= 2 for row in arm),
                                 boss_entries=sum(row["boss_entry"] is not None for row in arm))
                      for name, arm in rows.items()})


def prepare_engine(args, ref):
    engine_dir = args.upstream / "engine"
    if (engine_dir / "game_version.txt").read_text(encoding="utf-8-sig").strip() != ref["game_version"]:
        raise ValueError("Game version differs from the source experiment")
    if str(torch.__version__) != ref["torch_version"]:
        raise ValueError("PyTorch version differs from source evaluation")
    check_hash(engine_dir / "Sts2Headless/bin/Release/net9.0/Sts2Headless.dll", ref["engine_sha256"])
    vocab = ref["vocab_sha256"]
    vocab_file = check_hash(engine_dir / "catalog/vocab.txt", vocab)
    labels = list(dict.fromkeys(line for line in vocab_file.read_text(encoding="utf-8-sig").splitlines() if line))
    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    sys.path.insert(0, str((args.upstream / "python").resolve(strict=True)))
    torch.set_num_threads(1)
    args.device = torch.device(ref["device"])
    args.envs = ref["envs"]
    args.step_limit = ref["decision_limit"]
    return vocab, labels


def load_preference_v1(args, ref):
    original = read(args.replicate / "manifest.json")
    previous = read(args.replicate / "summary.json")
    if (previous["status"], previous["label_mode"], previous["checkpoint_sha256"]) != (
        "complete", "win_only", PREFERENCE_V1_SHA256
    ):
        raise ValueError("Expected the completed preference-v1 checkpoint from the first holdout")
    if original["scope"] != "act2_card_rewards" or any(
        ref[k] != value for k, value in original["source_environment"].items()
    ):
        raise ValueError("Replication configuration differs from the original evaluation")
    if REPLICATION_PREFIX in {ref["train_prefix"], ref["eval_prefix"], original["train_prefix"], original["eval_prefix"]}:
        raise ValueError("Replication overlaps existing seeds")
    ref_hash = read(args.ref / "train-summary.json")["checkpoint_sha256"]
    if ref_hash != original["source_checkpoints"][0]:
        raise ValueError("Base PPO checkpoint differs from the original preference evaluation")
    vocab, labels = prepare_engine(args, ref)
    paths = [check_hash(args.package / CHECKPOINTS[key][0], ref["checkpoints"][key]) for key in ("frozen", "act3")]
    paths.extend((check_hash(args.ref / "picker.pt", ref_hash),
                  check_hash(args.replicate / "picker.pt", PREFERENCE_V1_SHA256)))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    return original, ref_hash, models, labels


def replicate(args, ref):
    original, ref_hash, models, labels = load_preference_v1(args, ref)
    manifest = dict(eval_prefix=REPLICATION_PREFIX, eval_count=args.eval_count, scope=original["scope"],
                    reference_sha256=ref_hash, checkpoint_sha256=PREFERENCE_V1_SHA256,
                    source_environment=original["source_environment"], primary="paired_whole_run_wins")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.is_file():
        if read(manifest_path) != manifest:
            raise ValueError("Saved replication manifest does not match the current specification")
    else:
        if (args.out / "evaluation").exists():
            raise ValueError("Saved batches have no replication manifest")
        write_json(manifest_path, manifest)
    summary = args.out / "summary.json"
    if summary.is_file():
        print("SUMMARY", json.dumps(read(summary)), flush=True)
        return
    print("REPLICATION", json.dumps(manifest), flush=True)
    runtime = Namespace(out=args.out, engine_timeout=45)
    with Engines(runtime, "preference-replication", args.envs) as engines:
        evaluation = evaluate(args, engines, models[:3], models[3], labels,
                              prefix=REPLICATION_PREFIX, resume=True)
    report = dict(status="complete", manifest=manifest, evaluation=evaluation)
    write_json(summary, report)
    print("SUMMARY", json.dumps(report, allow_nan=False), flush=True)


def audit_batch(engines, args, seeds, models, labels, saved):
    frozen, specialist, reference, candidate = models
    common = (engines, seeds, frozen, specialist, reference, labels, args.device, None, args.step_limit)

    def observe(model=None):
        traces = [[] for _ in seeds]

        def record(i, step, obs, action, is_picker):
            if obs.act >= 2:
                return action
            eligible = is_picker and obs.act == 1
            state = None
            if eligible:
                row = bare_observation(engines, obs)
                _, card, _, key, *_ = row["c"][action]
                state = dict(floor=obs.floor, hp=obs.hp, max_hp=obs.max_hp,
                             deck_size=len(row.get("deck", [])),
                             upgraded=sum(up > 0 for _, up in row.get("deck", [])),
                             choice=labels[card[1]] if card else labels[key])
            traces[i].append((public_hash(obs), action, state))
            return action

        result = rollout(*common, act2_reward=model, replay_action=record)[1]
        return result, traces

    base, before = observe()
    variant, after = observe(candidate)
    records = []
    targets = {}
    for i, seed in enumerate(seeds):
        saved_a, saved_b = saved["reference"][i], saved["preference"][i]
        a, b = before[i], after[i]
        row = dict(seed=seed, original_reference=saved_a, original_preference=saved_b,
                   reproduced=(base[i] == saved_a and variant[i] == saved_b),
                   reference_opportunities=sum(frame[2] is not None for frame in a),
                   preference_opportunities=sum(frame[2] is not None for frame in b))
        row["status"] = "not_reproduced"
        if row["reproduced"]:
            row["status"] = "unchanged" if len(a) == len(b) else "unmatched_prefix"
            for step, (left, right) in enumerate(zip(a, b)):
                if left[0] != right[0]:
                    row["status"] = "unmatched_prefix"
                    break
                if left[1] != right[1]:
                    if left[2] is None or right[2] is None:
                        row["status"] = "unmatched_prefix"
                        break
                    ref_choice, new_choice = left[2]["choice"], right[2]["choice"]
                    before_kind = "skip" if ref_choice == "ALT:SKIP" else "take"
                    after_kind = "skip" if new_choice == "ALT:SKIP" else "take"
                    row.update(status="changed", first_difference=dict(step=step, reference=left[2],
                        preference=right[2], direction=f"{before_kind}_to_{after_kind}"))
                    if saved_a["outcome"] != saved_b["outcome"]:
                        targets[i] = (step, right[1])
                    break
        records.append(row)

    if targets:
        applied = set()
        matched = set(targets)

        def swap(i, step, obs, action, is_picker):
            if i not in matched:
                return action
            target_step, alternative = targets[i]
            if step > target_step:
                return action
            if (public_hash(obs), action) != before[i][step][:2]:
                matched.remove(i)
                return action
            if step == target_step and is_picker and obs.act == 1 and 0 <= alternative < obs.num_actions:
                applied.add(i)
                return alternative
            return action

        swapped = rollout(*common, replay_action=swap)[1]
        for i in targets:
            records[i]["swap_applied"] = i in applied
            if i in applied:
                records[i]["reference_swap_once"] = swapped[i]
    return records


def audit(args, engines, ref_path, models, labels):
    folder = args.out / "audit"
    folder.mkdir(exist_ok=True)
    totals = Counter()
    directions = Counter()
    changed_floors = Counter()
    flips = []
    for offset in range(0, REPLICATION_COUNT, args.envs):
        end = min(offset + args.envs, REPLICATION_COUNT)
        seeds = [f"{REPLICATION_PREFIX}{i:05X}" for i in range(offset, end)]
        name = f"{offset:04d}.json"
        path = folder / name
        if path.is_file():
            rows = checked_batch(path, seeds, "rows")["rows"]
        else:
            saved = checked_batch(ref_path / "evaluation" / name, seeds)
            rows = audit_batch(engines, args, seeds, models, labels, saved)
            write_json(path, {"rows": rows})
        for row in rows:
            totals["audited"] += 1
            totals[row["status"]] += 1
            if row["reproduced"]:
                totals["reference_runs_with_opportunities"] += row["reference_opportunities"] > 0
                totals["reference_opportunities"] += row["reference_opportunities"]
            if row["status"] == "changed":
                first = row["first_difference"]
                directions[first["direction"]] += 1
                changed_floors[str(first["reference"]["floor"])] += 1
            a, b = row["original_reference"], row["original_preference"]
            if a["outcome"] in NORMAL and b["outcome"] in NORMAL and a["outcome"] != b["outcome"]:
                flips.append(row)
        if end % 256 == 0 or end == REPLICATION_COUNT:
            print(f"AUDIT {end}/{REPLICATION_COUNT} changed={totals['changed']}", flush=True)
    summary = dict(counts=dict(totals), first_difference_directions=dict(directions),
                   first_difference_floors=dict(changed_floors), win_flips=flips)
    write_json(args.out / "audit-summary.json", summary)
    return summary


def expand_study(args, ref):
    original, ref_hash, models, labels = load_preference_v1(args, ref)
    completed = read(args.study / "summary.json")
    prior = read(args.study / "manifest.json")
    expected = dict(eval_prefix=REPLICATION_PREFIX, eval_count=REPLICATION_COUNT, scope=original["scope"],
                    reference_sha256=ref_hash, checkpoint_sha256=PREFERENCE_V1_SHA256,
                    source_environment=original["source_environment"], primary="paired_whole_run_wins")
    if completed["status"] != "complete" or completed["manifest"] != expected or prior != expected:
        raise ValueError("Expected the completed preference-v1 replication")
    low = read(args.low / "manifest.json")
    if EXPANSION_PREFIX in {ref["train_prefix"], ref["eval_prefix"], low["train_prefix"], low["eval_prefix"],
                            original["train_prefix"], original["eval_prefix"], REPLICATION_PREFIX}:
        raise ValueError("Expansion overlaps an existing seed prefix")
    low_hash = original["source_checkpoints"][1]
    low_model = load_policy(check_hash(args.low / "picker.pt", low_hash), ref["vocab_sha256"]).to(args.device).eval()
    manifest = dict(replication=prior, expansion_prefix=EXPANSION_PREFIX, expansion_count=args.expansion_count,
                    lower_kl_sha256=low_hash, sampling="one_act2_single_action_comparison_per_seed")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Saved study manifest differs from the current plan")
    else:
        if (args.out / "audit").exists() or (args.out / "collection").exists():
            raise ValueError("Saved batches have no auditable study manifest")
        write_json(path, manifest)
    runtime = Namespace(out=args.out, engine_timeout=45)
    print("STUDY", json.dumps(manifest), flush=True)
    with Engines(runtime, "preference-audit", args.envs) as engines:
        coverage = audit(args, engines, args.study, models, labels)
    print("AUDIT COMPLETE", json.dumps(coverage["counts"]), flush=True)
    args.collect_count = args.max_collect = args.expansion_count
    with Engines(runtime, "preference-expansion", args.envs) as engines:
        collection, _ = collect(args, engines, (*models[:3], low_model), labels,
                                prefix=EXPANSION_PREFIX, resume=True)
    report = dict(status="complete", coverage=coverage, collection=collection)
    write_json(args.out / "summary.json", report)
    print("STUDY COMPLETE", json.dumps(collection), flush=True)


def read_win_pairs(path, prefix, count, envs, expected_labels):
    labels = []
    for offset in range(0, count, envs):
        seeds = [f"{prefix}{i:05X}" for i in range(offset, min(offset + envs, count))]
        for row in checked_batch(path / "collection" / f"{offset:04d}.json", seeds, "rows")["rows"]:
            label = row["label"]
            if label is None or label["endpoint"] != "win":
                continue
            sample = row["sample"]
            if row["status"] != "compared" or label != label_pair(row["reference"], row["alternative"], sample):
                raise ValueError(f"Invalid win preference for {row['seed']}")
            labels.append(row)
    if len(labels) != expected_labels:
        raise ValueError(f"Expected {expected_labels} win preferences in {path}, found {len(labels)}")
    return labels


def first_reward_difference(before, after):
    for (ref_hash, ref_action), (new_hash, new_action) in zip(before, after):
        if ref_hash != new_hash:
            return "unmatched"
        if ref_action != new_action:
            ref_kind = "skip" if ref_action[1] == "ALT:SKIP" else "take"
            new_kind = "skip" if new_action[1] == "ALT:SKIP" else "take"
            return f"{ref_kind}_to_{new_kind}"
    return "unchanged" if len(before) == len(after) else "unmatched"


def compare_v2(args, engines, models, candidate, labels):
    return compare_preference_arms(args, engines, models[:3], labels, V2_EVAL_PREFIX,
                                   {"v1": models[3], "v2": candidate})


def compare_preference_arms(args, engines, models, labels, prefix, candidates, *, use_rules=False):
    folder = args.out / "evaluation"
    folder.mkdir(exist_ok=True)
    frozen, specialist, reference = models
    first, second = candidates
    policies = {"reference": None, **candidates}
    rows = {name: [] for name in policies}
    directions = {name: Counter() for name in candidates}
    transitions = Counter()
    for offset in range(0, args.eval_count, args.envs):
        end = min(offset + args.envs, args.eval_count)
        seeds = [f"{prefix}{i:05X}" for i in range(offset, end)]
        path = folder / f"{offset:04d}.json"
        if path.is_file():
            records = checked_batch(path, seeds, "rows")["rows"]
        else:
            traces = {}
            outcomes = {}
            common = (engines, seeds, frozen, specialist, reference, labels, args.device, None, args.step_limit)
            for name, policy in policies.items():
                traces[name] = [[] for _ in seeds]

                def capture(i, _step, obs, action, is_picker):
                    if is_picker and obs.act == 1:
                        _, card, _, key, *_ = bare_observation(engines, obs)["c"][action]
                        choice = labels[card[1]] if card else labels[key]
                        traces[name][i].append((public_hash(obs), (action, choice)))
                    return action

                override = {"act2_rule" if use_rules else "act2_reward": policy}
                outcomes[name] = rollout(*common, replay_action=capture, **override)[1]
            records = [
                dict(seed=seed, outcomes={name: outcomes[name][i] for name in policies},
                     directions={name: first_reward_difference(traces["reference"][i], traces[name][i])
                                 for name in directions})
                for i, seed in enumerate(seeds)
            ]
            write_json(path, {"rows": records})
        for row in records:
            for name in policies:
                rows[name].append(row["outcomes"][name])
            for name in directions:
                directions[name][row["directions"][name]] += 1
            if all(result["outcome"] in NORMAL for result in row["outcomes"].values()):
                base, a, b = (row["outcomes"][name]["outcome"] == "won" for name in policies)
                skip = row["directions"][first] == "take_to_skip"
                transitions["complete_triplets"] += 1
                transitions[f"{first}_gains_retained"] += not base and a and b
                transitions[f"{first}_gains_lost"] += not base and a and not b
                transitions[f"{first}_losses_recovered"] += base and not a and b
                transitions[f"{first}_losses_remaining"] += base and not a and not b
                transitions[f"{first}_skip_losses_recovered"] += base and not a and b and skip
                transitions[f"{first}_skip_losses_remaining"] += base and not a and not b and skip
                transitions[f"{second}_only_gains"] += not base and not a and b
                transitions[f"{second}_only_losses"] += base and a and not b
        if end % 128 == 0 or end == args.eval_count:
            print(f"EVAL {end}/{args.eval_count}", flush=True)
    pairs = {}
    for left, right in ((first, second), ("reference", second), ("reference", first)):
        comparable = list(zip(rows[left], rows[right], strict=True))
        name = f"{right}_minus_{left}"
        pairs[name] = compare_pairs(comparable, args.eval_count)
        pairs[name]["act3"] = paired(comparable, lambda row: row["act"] >= 2, args.eval_count)
    arms = {name: dict(outcomes=dict(Counter(row["outcome"] for row in arm)),
                       act3=sum(row["act"] is not None and row["act"] >= 2 for row in arm),
                       boss_entries=sum(row["boss_entry"] is not None for row in arm)) for name, arm in rows.items()}
    return dict(planned=args.eval_count, arms=arms, paired=pairs,
                win_transitions=dict(transitions), first_difference_directions=directions)


def load_expansion_data(args, ref):
    original, ref_hash, models, labels = load_preference_v1(args, ref)
    expansion = read(args.fit_expansion / "manifest.json")
    completed = read(args.fit_expansion / "summary.json")
    if (completed["status"] != "complete" or expansion["expansion_count"] != EXPANSION_COUNT
            or expansion["expansion_prefix"] != EXPANSION_PREFIX
            or expansion["replication"]["checkpoint_sha256"] != PREFERENCE_V1_SHA256
            or expansion["replication"]["reference_sha256"] != ref_hash
            or expansion["replication"]["source_environment"] != original["source_environment"]
            or expansion["lower_kl_sha256"] != original["source_checkpoints"][1]):
        raise ValueError("Expected the completed, matching preference-v1 expansion")
    disallowed = {ref["train_prefix"], ref["eval_prefix"], original["train_prefix"], original["eval_prefix"],
                  expansion["expansion_prefix"], expansion["replication"]["eval_prefix"]}
    old_collection = read(args.replicate / "collection-summary.json")
    if old_collection["counts"]["win"] != 13 or completed["collection"]["counts"]["win"] != 42:
        raise ValueError("Expected 13 original and 42 expansion win preferences")
    rows = read_win_pairs(args.replicate, original["train_prefix"], old_collection["collected_seeds"], args.envs, 13)
    rows.extend(read_win_pairs(args.fit_expansion, EXPANSION_PREFIX, EXPANSION_COUNT, args.envs, 42))
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training seed")
    return original, ref_hash, models, labels, rows, disallowed


def training_data_hash(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fit_expansion(args, ref):
    original, ref_hash, models, labels, rows, disallowed = load_expansion_data(args, ref)
    if V2_EVAL_PREFIX in disallowed:
        raise ValueError("v2 evaluation seed prefix overlaps a prior cohort")
    data_hash = training_data_hash(rows)
    manifest = dict(train_rows=55, original_win_pairs=13, expansion_win_pairs=42, training_data_sha256=data_hash,
                    source_environment=original["source_environment"], scope=original["scope"],
                    reference_sha256=ref_hash, v1_sha256=PREFERENCE_V1_SHA256, lr=LR, updates=UPDATES,
                    batch_size=V2_BATCH_SIZE, kl_weight=KL_WEIGHT, max_training_kl=MAX_KL,
                    eval_prefix=V2_EVAL_PREFIX, eval_count=args.eval_count, primary="v2_minus_v1.wins")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    train_path = args.out / "train-summary.json"
    checkpoint = args.out / "picker.pt"
    if manifest_path.is_file():
        if read(manifest_path) != manifest:
            raise ValueError("Saved v2 manifest differs from the current plan")
    else:
        if train_path.exists() or (args.out / "evaluation").exists():
            raise ValueError("Saved v2 results have no manifest")
        write_json(manifest_path, manifest)
    if train_path.is_file():
        training = read(train_path)
        check_hash(checkpoint, training["checkpoint_sha256"])
    else:
        if (args.out / "evaluation").exists():
            raise ValueError("Saved v2 batches have no checkpoint record")
        candidate, training = updates(models[2], rows, args.device, batch_size=V2_BATCH_SIZE)
        if training["after"]["kl"] > MAX_KL:
            write_json(args.out / "summary.json", dict(status="kl_limit_exceeded", manifest=manifest, training=training))
            return
        export_policy(checkpoint, ActorCritic(candidate), ref["vocab_sha256"], UPDATES)
        training["checkpoint_sha256"] = checksum(checkpoint)
        write_json(train_path, training)
    candidate = load_policy(checkpoint, ref["vocab_sha256"]).to(args.device).eval()
    print("V2 TRAINED", json.dumps(training), flush=True)
    runtime = Namespace(out=args.out, engine_timeout=45)
    with Engines(runtime, "preference-v2", args.envs) as engines:
        evaluation = compare_v2(args, engines, models, candidate, labels)
    report = dict(status="complete", manifest=manifest, training=training, evaluation=evaluation)
    write_json(args.out / "summary.json", report)
    print("V2 COMPLETE", json.dumps(evaluation), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "low", "package", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--collect-count", type=int, default=256)
    parser.add_argument("--max-collect", type=int, default=1024)
    parser.add_argument("--eval-count", type=int)
    parser.add_argument("--replicate", type=Path, metavar="PREFERENCE_RUN")
    parser.add_argument("--study", type=Path, metavar="REPLICATION_RUN")
    parser.add_argument("--fit-expansion", type=Path, metavar="EXPANSION_RUN")
    parser.add_argument("--expansion-count", type=int, default=EXPANSION_COUNT)
    args = parser.parse_args()
    if args.eval_count is None:
        args.eval_count = V2_EVAL_COUNT if args.fit_expansion else REPLICATION_COUNT if args.replicate else 1024
    if not 0 < args.collect_count <= args.max_collect or args.eval_count < 1 or args.expansion_count < 1:
        parser.error("Invalid collection or evaluation budget")
    if (args.study or args.fit_expansion) and not args.replicate:
        parser.error("The study or expanded fit requires the original preference run")
    ref = read(args.ref / "manifest.json")
    if args.fit_expansion:
        fit_expansion(args, ref)
        return
    if args.study:
        expand_study(args, ref)
        return
    if args.replicate:
        replicate(args, ref)
        return
    low = read(args.low / "manifest.json")
    keys = ("game_version", "checkpoints", "vocab_sha256", "engine_sha256", "device",
            "torch_version", "envs", "decision_limit", "evaluation")
    if any(ref[key] != low[key] for key in keys):
        raise ValueError("Source runs disagree on the engine, checkpoints, or evaluation configuration")
    if {TRAIN_PREFIX, EVAL_PREFIX} & {ref["eval_prefix"], low["eval_prefix"], ref["train_prefix"], low["train_prefix"]}:
        raise ValueError("Collection or evaluation seeds overlap source training or evaluation")
    vocab, labels = prepare_engine(args, ref)
    paths = [check_hash(args.package / CHECKPOINTS[key][0], ref["checkpoints"][key]) for key in ("frozen", "act3")]
    source_hashes = [read(run / "train-summary.json")["checkpoint_sha256"] for run in (args.ref, args.low)]
    paths.extend(check_hash(run / "picker.pt", digest) for run, digest in zip((args.ref, args.low), source_hashes, strict=True))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    args.out.mkdir(parents=True)
    write_json(args.out / "manifest.json", dict(source_checkpoints=source_hashes, source_environment={k: ref[k] for k in keys},
        train_prefix=TRAIN_PREFIX, eval_prefix=EVAL_PREFIX, collect_count=args.collect_count,
        max_collect=args.max_collect, eval_count=args.eval_count, learning_rate=LR, update_limit=UPDATES,
        kl_weight=KL_WEIGHT, max_training_kl=MAX_KL, auxiliary_weight=AUX_WEIGHT,
        min_win_pairs=MIN_WIN_PAIRS, min_fallback_pairs=MIN_FALLBACK_PAIRS, scope="act2_card_rewards"))
    runtime = Namespace(out=args.out, engine_timeout=45)
    with Engines(runtime, "preference-collection", args.envs) as engines:
        collection, rows = collect(args, engines, models, labels)
    strong = [row for row in rows if row["label"]["endpoint"] == "win"]
    mode = "win_only" if len(strong) >= MIN_WIN_PAIRS else "win_plus_act3"
    report = dict(collection=collection, label_mode=mode)
    if mode == "win_only":
        rows = strong
    if len(rows) < (MIN_WIN_PAIRS if mode == "win_only" else MIN_FALLBACK_PAIRS):
        report["status"] = "insufficient_preferences"
    else:
        candidate, training = updates(models[2], rows, args.device)
        report["training"] = training
        if training["after"]["kl"] > MAX_KL:
            report["status"] = "kl_limit_exceeded"
        else:
            checkpoint = args.out / "picker.pt"
            export_policy(checkpoint, ActorCritic(candidate), vocab, UPDATES)
            report["checkpoint_sha256"] = checksum(checkpoint)
            write_json(args.out / "train-summary.json", dict(training, label_mode=mode))
            with Engines(runtime, "preference-eval", args.envs) as engines:
                report["evaluation"] = evaluate(args, engines, models, candidate, labels)
            report["status"] = "complete"
    write_json(args.out / "summary.json", report)
    print("SUMMARY", json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
