"""Test visible deck features in Act 2 card rewards at matched change coverage."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from pathlib import Path

import json
import math

import torch
from torch.nn.utils.rnn import pad_sequence

from picker import Engines, NORMAL, checksum, rollout, write_json
from preference_picker import (
    KL_WEIGHT, LR, MAX_KL, UPDATES, V2_BATCH_SIZE, V2_EVAL_PREFIX, check_hash, checked_batch,
    compare_preference_arms, load_expansion_data, read, training_data_hash, updates,
)
from scripts.train_alphadefect_ppo import atomic_write
from sts2_rl.student import _append_inputs


CALIBRATION_PREFIX = "U3F8"
EVAL_PREFIX = "V3F8"
TRAINING_DATA_HASH = "496957411ee91a346ada2a78cd98a59cd953a0eb47bff0bbcdff6e3b7a9da571"
ARMS = ("existing", "deck")


class DeckFeatures:
    def __init__(self, reference):
        self.embeddings = reference.entity.weight.detach().cpu().clone()
        self.width = 3 + self.embeddings.shape[1]

    def for_row(self, row):
        copies = Counter(card_id for card_id, _ in row["deck"])
        upgraded = Counter(card_id for card_id, level in row["deck"] if level > 0)
        count = upgraded.total()
        upgrade_embedding = self.embeddings[
            torch.tensor(list(upgraded.elements()), dtype=torch.long)
        ].sum(dim=0) / max(1, len(row["deck"]))
        features = []
        for _, card, *_ in row["c"]:
            card_id = card[1] if card is not None else 0
            features.append((math.log1p(copies[card_id]), math.log1p(upgraded[card_id]), count / 30))
        counts = torch.tensor(features, dtype=self.embeddings.dtype)
        return torch.cat((counts, upgrade_embedding.expand(len(features), -1)), dim=-1)

    def expand(self, model):
        layer = model.score[0]
        device = layer.weight.device
        model.score[0] = _append_inputs(layer.cpu(), self.width).to(device)

    def add_to_batch(self, batch, extra):
        context, entities, candidates, features, legal = batch
        deck = pad_sequence(extra, batch_first=True).to(features.device)
        return context, entities, candidates, torch.cat((features, deck), dim=-1), legal


def fit_or_load(args, reference, rows, deck_features):
    summary = args.out / "train-summary.json"
    checkpoint = args.out / "policies.pt"
    if summary.is_file():
        training = read(summary)
        models = {}
        if training["status"] == "complete":
            check_hash(checkpoint, training["checkpoint_sha256"])
            models = torch.load(checkpoint, map_location="cpu", weights_only=True)
        return models, training
    if (args.out / "calibration").exists() or (args.out / "evaluation").exists():
        raise ValueError("Saved rollouts have no matching training summary")
    models, metrics = {}, {}
    for name in ARMS:
        features = deck_features if name == "deck" else None
        model, metrics[name] = updates(reference, rows, args.device, batch_size=V2_BATCH_SIZE,
                                       deck_features=features)
        models[name] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    training = dict(status="complete", arms=metrics)
    if any(arm["after"]["kl"] > MAX_KL for arm in metrics.values()):
        training["status"] = "kl_limit_exceeded"
    else:
        atomic_write(checkpoint, lambda path: torch.save(models, path))
        training["checkpoint_sha256"] = checksum(checkpoint)
    write_json(summary, training)
    return models, training


def fitted_scores(batch, observations, models, deck_features):
    extra = [deck_features.for_row(row) for row in observations]
    return {
        "existing": models["existing"](*batch),
        "deck": models["deck"](*deck_features.add_to_batch(batch, extra)),
    }


def first_crossing(reference, adapted):
    """Earliest blend weight at which an alternate action can beat the reference choice."""
    best = max(range(len(reference)), key=reference.__getitem__)
    crossings = []
    for action, score in enumerate(adapted):
        if action == best:
            continue
        lead = score - adapted[best]
        if lead > 0 or (lead == 0 and action < best):
            gap = reference[best] - reference[action]
            crossings.append(gap / (gap + lead) if gap else 0.)
    return min(crossings, default=None)


def matched_weights(samples):
    crossings = {
        name: sorted(row["crossings"][name] for row in samples if row["crossings"][name] is not None)
        for name in ARMS
    }
    # Only pick weights between distinct change thresholds. A tie at weight 1
    # follows the fitted policy's argmax, just as it did when collecting the thresholds.
    choices = {}
    for name, values in crossings.items():
        points = {0: 0., len(values): 1.} if values else {0: 0.}
        for i, (low, high) in enumerate(zip(values, values[1:]), start=1):
            if low < high:
                points[i] = (low + high) / 2
        choices[name] = points
    target = max(set(choices["existing"]) & set(choices["deck"]))
    return dict(complete=len(samples), matched_changed=target,
                raw_changed={name: len(values) for name, values in crossings.items()},
                blend_weights={name: choices[name][target] for name in ARMS})


def calibrate(args, engines, models, adapted, labels, features):
    folder = args.out / "calibration"
    folder.mkdir(exist_ok=True)
    frozen, specialist, reference = models
    samples = []
    for offset in range(0, args.calibration_count, args.envs):
        end = min(offset + args.envs, args.calibration_count)
        seeds = [f"{CALIBRATION_PREFIX}{i:05X}" for i in range(offset, end)]
        path = folder / f"{offset:04d}.json"
        if path.is_file():
            records = checked_batch(path, seeds, "rows")["rows"]
        else:
            records = [dict(seed=seed, eligible=False, crossings=dict.fromkeys(ARMS)) for seed in seeds]

            def capture(batch, lanes, observations):
                teacher = reference(*batch)
                predictions = fitted_scores(batch, observations, adapted, features)
                scores = {name: tensor.tolist() for name, tensor in predictions.items()}
                for index, lane in enumerate(lanes):
                    record = records[lane]
                    record["eligible"] = True
                    count = len(observations[index]["c"])
                    anchor = teacher[index, :count].tolist()
                    for name in ARMS:
                        crossing = first_crossing(anchor, scores[name][index][:count])
                        previous = record["crossings"][name]
                        if crossing is not None and (previous is None or crossing < previous):
                            record["crossings"][name] = crossing
                return teacher

            outcomes = rollout(engines, seeds, frozen, specialist, reference, labels, args.device,
                               None, args.step_limit, act2_rule=capture)[1]
            for record, outcome in zip(records, outcomes, strict=True):
                record["outcome"] = outcome["outcome"]
            write_json(path, {"rows": records})
        samples.extend(row for row in records if row["outcome"] in NORMAL)
        if end % 128 == 0 or end == args.calibration_count:
            print(f"CALIBRATION {end}/{args.calibration_count}", flush=True)
    return dict(planned=args.calibration_count, eligible=sum(row["eligible"] for row in samples),
                **matched_weights(samples))


def blend_rule(reference, model, weight, features):
    def score(batch, _lanes, observations):
        if weight == 0:
            return reference(*batch)
        adapted_batch = (features.add_to_batch(batch, [features.for_row(row) for row in observations])
                         if features is not None else batch)
        adapted = model(*adapted_batch)
        if weight == 1:
            return adapted
        base = reference(*batch)
        return torch.lerp(base, adapted, weight).masked_fill(~batch[-1], -torch.inf)

    return score


def restore_models(reference, states, features):
    adapted = {name: deepcopy(reference) for name in ARMS}
    features.expand(adapted["deck"])
    for name, model in adapted.items():
        model.load_state_dict(states[name])
        model.eval()
    return adapted


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "low", "package", "upstream", "game-bin", "dotnet", "out", "replicate", "fit-expansion"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--calibration-count", type=int, default=1024)
    parser.add_argument("--eval-count", type=int, default=4096)
    args = parser.parse_args()
    if min(args.calibration_count, args.eval_count) <= 0:
        parser.error("Calibration and evaluation require positive seed counts")

    original, ref_hash, all_models, labels, rows, disallowed = load_expansion_data(args, read(args.ref / "manifest.json"))
    if {CALIBRATION_PREFIX, EVAL_PREFIX} & (disallowed | {V2_EVAL_PREFIX}):
        raise ValueError("Calibration or evaluation reuses earlier seeds")
    digest = training_data_hash(rows)
    if digest != TRAINING_DATA_HASH:
        raise ValueError("Expected exactly the training examples used for preference-v2")
    models = all_models[:3]
    reference = models[2]
    features = DeckFeatures(reference)
    manifest = dict(
        schema="act2-deck-preference-v1", scope=original["scope"], source_environment=original["source_environment"],
        reference_sha256=ref_hash, train_rows=len(rows), training_data_sha256=digest,
        deck_features=["candidate_owned_count", "candidate_upgraded_count", "deck_upgraded_count",
                       "deck_upgraded_card_embedding"],
        lr=LR, updates=UPDATES, batch_size=V2_BATCH_SIZE, kl_weight=KL_WEIGHT, max_training_kl=MAX_KL,
        calibration_prefix=CALIBRATION_PREFIX, calibration_count=args.calibration_count,
        calibration_rule="largest_shared_first_change_count_with_logit_blending",
        eval_prefix=EVAL_PREFIX, eval_count=args.eval_count, primary="deck_minus_existing.wins",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.is_file():
        if read(path) != manifest:
            raise ValueError("Saved deck preference run has a different manifest")
    else:
        if any(args.out.iterdir()):
            raise ValueError("Saved deck preference results have no manifest")
        write_json(path, manifest)
    states, training = fit_or_load(args, reference, rows, features)
    report = dict(status=training["status"], manifest=manifest, training=training)
    print("DECK TRAINED", json.dumps(training), flush=True)
    if training["status"] == "complete":
        adapted = restore_models(reference, states, features)
        runtime = Namespace(out=args.out, engine_timeout=45)
        with Engines(runtime, "deck-preference", args.envs) as engines:
            calibration_path = args.out / "calibration-summary.json"
            if calibration_path.is_file():
                coverage = read(calibration_path)
            else:
                if (args.out / "evaluation").exists():
                    raise ValueError("Saved evaluation has no frozen calibration")
                coverage = calibrate(args, engines, models, adapted, labels, features)
                write_json(calibration_path, coverage)
            report["calibration"] = coverage
            print("CALIBRATION COMPLETE", json.dumps(coverage), flush=True)
            if coverage["matched_changed"] == 0:
                report["status"] = "no_positive_matched_coverage"
            else:
                rules = {name: blend_rule(reference, adapted[name], coverage["blend_weights"][name],
                                          features if name == "deck" else None) for name in ARMS}
                evaluation = compare_preference_arms(args, engines, models, labels, EVAL_PREFIX, rules, use_rules=True)
                evaluation["coverage"] = {
                    name: dict(changed=sum(count for direction, count in counts.items() if "_to_" in direction),
                               unknown=counts.get("unmatched", 0), planned=args.eval_count)
                    for name, counts in evaluation["first_difference_directions"].items()
                }
                report["evaluation"] = evaluation
    write_json(args.out / "summary.json", report)
    print("DECK COMPLETE", report["status"], flush=True)


if __name__ == "__main__":
    main()
