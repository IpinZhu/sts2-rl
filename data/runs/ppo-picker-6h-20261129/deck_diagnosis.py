"""Replay paired win changes from the completed deck-feature experiment."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deck_preference import ARMS, DeckFeatures, blend_rule, fitted_scores, restore_models
from picker import CHECKPOINTS, Engines, load_policy, policy_batch
from preference_picker import check_hash, checked_batch, first_change, prepare_engine, read, trace_batch
from sts2_rl.student import encode


def win_change(row, arm):
    base = row["outcomes"]["reference"]["outcome"]
    candidate = row["outcomes"][arm]["outcome"]
    return {("lost", "won"): "gained", ("won", "lost"): "lost"}.get((base, candidate))


def changed_batches(run, manifest, envs):
    count = manifest["eval_count"]
    prefix = manifest["eval_prefix"]
    for offset in range(0, count, envs):
        seeds = [f"{prefix}{i:05X}" for i in range(offset, min(offset + envs, count))]
        rows = checked_batch(run / "evaluation" / f"{offset:04d}.json", seeds, "rows")["rows"]
        targets = {
            i: row for i, row in enumerate(rows)
            if any(win_change(row, arm) is not None for arm in ARMS)
        }
        if targets:
            yield seeds, targets


@torch.no_grad()
def score_frame(row, labels, reference, models, features, weights, device, base_action, new_action):
    batch = policy_batch([encode(row, reference.power_ids)], device)
    base = reference(*batch)
    fitted = fitted_scores(batch, [row], models, features)
    scores = {"reference": base[0].tolist()}
    for name in ARMS:
        weight = weights[name]
        blended = fitted[name] if weight == 1 else torch.lerp(base, fitted[name], weight)
        scores[name] = blended[0].tolist()
    options = [labels[card[1]] if card else labels[key] for _, card, _, key, *_ in row["c"]]
    margins = {name: values[new_action] - values[base_action] for name, values in scores.items()}
    visible_deck = Counter(card for card, _ in row["deck"])
    upgraded = Counter(card for card, upgrade in row["deck"] if upgrade > 0)
    result = dict(
        floor=row["g"][1], hp=row["g"][2], max_hp=row["g"][3],
        deck_size=len(row["deck"]),
        upgraded_cards=upgraded.total(),
        reference_choice=options[base_action], variant_choice=options[new_action],
        compared_card_copies={
            options[action]: dict(owned=visible_deck[card[1]], upgraded=upgraded[card[1]])
            for action in (base_action, new_action) if (card := row["c"][action][1]) is not None
        },
        options=options, scores=scores, variant_minus_reference_choice=margins,
    )
    if "ALT:SKIP" in (options[base_action], options[new_action]):
        sign = -1 if options[new_action] == "ALT:SKIP" else 1
        result["take_minus_skip"] = {name: sign * margin for name, margin in margins.items()}
        result["deck_minus_existing_margin"] = sign * (margins["deck"] - margins["existing"])
    return result


def diagnose_batch(engines, common, targets, rules, reference, models, features, weights, labels, device):
    traces = {}
    for name, rule in {"reference": None, **rules}.items():
        outcomes, traces[name] = trace_batch(engines, common, targets, rule)
        for lane, saved in targets.items():
            if outcomes[lane] != saved["outcomes"][name]:
                raise RuntimeError(f"{saved['seed']} did not reproduce its saved result for {name}")
    cases = {i: dict(seed=row["seed"], original=row["outcomes"], decisions=[], branches={})
             for i, row in targets.items()}
    decisions = {}
    reference_swaps = {}
    for name in ARMS:
        for lane, saved in targets.items():
            change = win_change(saved, name)
            if change is None:
                continue
            step, base, other, row = first_change(traces["reference"][lane], traces[name][lane])
            first, second = ("skip" if labels[row["c"][frame[1]][3]] == "ALT:SKIP" else "take"
                             for frame in (base, other))
            direction = f"{first}_to_{second}"
            if direction != saved["directions"][name]:
                raise RuntimeError(f"{saved['seed']} did not reproduce its saved first-change direction for {name}")
            key = (lane, step, base, other[1])
            if key not in decisions:
                state = score_frame(row, labels, reference, models, features, weights, device, base[1], other[1])
                decisions[key] = len(cases[lane]["decisions"])
                cases[lane]["decisions"].append(dict(step=step, frame_sha256=base[0], direction=direction, **state))
            restored, _ = trace_batch(engines, common, [lane], rules[name], {lane: (step, other, base[1])})
            if key not in reference_swaps:
                swapped, _ = trace_batch(engines, common, [lane], None, {lane: (step, base, other[1])})
                reference_swaps[key] = swapped[lane]
            swapped = reference_swaps[key]
            cases[lane]["branches"][name] = dict(
                win_change=change, decision_index=decisions[key],
                reference_flip_reproduced=swapped["outcome"] == saved["outcomes"][name]["outcome"],
                variant_flip_reversed=restored[lane]["outcome"] == saved["outcomes"]["reference"]["outcome"],
                variant_force_reference_once=restored[lane], reference_force_variant_once=swapped,
            )
    return list(cases.values())


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "deck-run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    result = read(args.deck_run / "summary.json")
    manifest = read(args.deck_run / "manifest.json")
    if (result["status"] != "complete" or result["manifest"] != manifest
            or manifest["schema"] != "act2-deck-preference-v1"):
        raise ValueError("Expected the completed deck-feature evaluation")
    environment = manifest["source_environment"]
    vocab, labels = prepare_engine(args, environment)
    paths = [check_hash(args.package / CHECKPOINTS[key][0], environment["checkpoints"][key])
             for key in ("frozen", "act3")]
    paths.append(check_hash(args.ref / "picker.pt", manifest["reference_sha256"]))
    frozen, specialist, reference = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    checkpoint = check_hash(args.deck_run / "policies.pt", result["training"]["checkpoint_sha256"])
    features = DeckFeatures(reference)
    models = restore_models(reference, torch.load(checkpoint, map_location="cpu", weights_only=True), features)
    calibration = read(args.deck_run / "calibration-summary.json")
    if calibration != result["calibration"]:
        raise ValueError("Saved calibration differs from the completed evaluation")
    weights = calibration["blend_weights"]
    rules = {name: blend_rule(reference, models[name], weights[name], features if name == "deck" else None)
             for name in ARMS}
    batches = list(changed_batches(args.deck_run, manifest, args.envs))
    counts = Counter((arm, change) for _, targets in batches for row in targets.values() for arm in ARMS
                     if (change := win_change(row, arm)) is not None)
    by_arm = {arm: {change: counts[arm, change] for change in ("gained", "lost")} for arm in ARMS}
    for arm in ARMS:
        expected = result["evaluation"]["paired"][f"{arm}_minus_reference"]["wins"]
        if any(expected[change] != count for change, count in by_arm[arm].items()):
            raise ValueError(f"Saved batches disagree with the reported win changes for {arm}")
    cases = []
    if batches:
        with TemporaryDirectory(prefix="deck-diagnosis-", dir=args.scratch) as scratch:
            with Engines(Namespace(out=Path(scratch), engine_timeout=45), "deck-diagnosis", args.envs) as engines:
                for seeds, targets in batches:
                    common = (engines, seeds, frozen, specialist, reference, labels, args.device, None, args.step_limit)
                    cases.extend(diagnose_batch(engines, common, targets, rules, reference, models,
                                               features, weights, labels, args.device))
    print(json.dumps(dict(status="complete", replayed=len(cases), win_changes_by_arm=by_arm, cases=cases),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
