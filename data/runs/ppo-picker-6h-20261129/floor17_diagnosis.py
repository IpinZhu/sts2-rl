"""Compare floor 17 combat traces from the original overnight evaluation."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory

import numpy as np

from picker import CHECKPOINTS, Engines, NORMAL, load_policy, rollout, write_json
from replay_picker import check_inputs, checked_file, combat_rounds, combat_step, configure_replay, read_json


FLOOR = 17
SELECTION_SEED = 20261201
FOCUS_BOSS = "MONSTER.LAGAVULIN_MATRIARCH"


def choose_batches(run, summary, per_group):
    plan = summary["manifest"]["plan"]
    count, envs = plan["eval_count"], plan["envs_per_shard"]
    prefix = plan["eval_prefix"]
    candidates = {"lost": [], "passed": []}
    batches, outcomes = {}, Counter()
    for offset in range(0, count, envs):
        seeds = [f"{prefix}{i:05X}" for i in range(offset, min(offset + envs, count))]
        rows = read_json(run / "evaluation" / f"{offset:06d}.json")["arms"]["reference"]
        if [row["seed"] for row in rows] != seeds:
            raise ValueError(f"Saved seed order differs at offset {offset}")
        batches[offset] = (seeds, rows)
        for lane, row in enumerate(rows):
            outcomes[row["outcome"]] += 1
            if row["outcome"] == "lost" and row["act"] == 0 and row["floor"] == FLOOR:
                candidates["lost"].append((offset, lane))
            elif row["outcome"] in NORMAL and row["act"] >= 1:
                candidates["passed"].append((offset, lane))
    if dict(outcomes) != summary["evaluation"]["arms"]["reference"]["outcomes"]:
        raise ValueError("Saved reference outcomes differ from the overnight summary")
    random = Random(SELECTION_SEED)
    selected = defaultdict(dict)
    for name, items in candidates.items():
        if not items:
            raise ValueError(f"The evaluation has no valid floor 17 {name} games")
        for offset, lane in random.sample(items, min(per_group, len(items))):
            selected[offset][lane] = name
    return [(*batches[offset], selected[offset]) for offset in sorted(selected)], {
        name: len(items) for name, items in candidates.items()
    }


def replay_batch(engines, seeds, saved, targets, models, labels, device, limit):
    from sts2env.protocol import ActionKind

    traces = {lane: [] for lane in targets}
    precombat = {}
    entries = {}
    exits = {}
    starter = {"CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD"}

    def capture(lane, step, obs, action, _is_picker):
        if lane not in targets or lane in exits:
            return action
        if obs.act == 0 and obs.floor == FLOOR and obs.in_combat:
            row = engines.describe(obs, action, np.zeros(obs.num_actions))
            if lane not in entries:
                if lane not in precombat:
                    raise RuntimeError(f"Missing the last visible precombat deck for {seeds[lane]}")
                deck = precombat[lane]["cards"]
                entries[lane] = dict(
                    step=step, hp=obs.hp, max_hp=obs.max_hp,
                    potions=[labels[entry[0]] for entry in row["pot"]],
                    relics=[labels[entry[0]] for entry in row["rel"]],
                    enemies=sorted(labels[enemy["n"]] for enemy in row["en"] if enemy["al"]),
                    deck_step=precombat[lane]["step"], deck_floor=precombat[lane]["floor"], deck=deck,
                    deck_size=len(deck), upgraded_cards=sum(level > 0 for _, level in deck),
                    basic_strikes_and_defends=sum(card in starter for card, _ in deck),
                )
            frame = combat_step(engines, obs, action, labels, row=row)
            frame["kind"] = ActionKind(row["c"][action][0]).name
            frame["playable_cards"] = sorted({labels[option[1][1]] for option in row["c"]
                                              if option[0] == ActionKind.PLAY_CARD and option[1] is not None})
            frame["intents"] = [
                dict(enemy=labels[enemy["n"]], hp=enemy["hp"], damage_per_hit=enemy["it"][0],
                     hits=enemy["it"][1]) for enemy in row["en"] if enemy["al"]
            ]
            frame["block"] = row["pl"]["b"]
            traces[lane].append(frame)
        elif lane in entries:
            exits[lane] = int(obs.hp)
        elif obs.act == 0 and not obs.in_combat:
            row = engines.describe(obs, action, np.zeros(obs.num_actions))
            if "deck" in row:
                precombat[lane] = dict(step=step, floor=obs.floor,
                                       cards=[(labels[card], level) for card, level in row["deck"]])
        return action

    outcomes = rollout(engines, seeds, *models, labels, device, None, limit, replay_action=capture)[1]
    cases = []
    for lane, group in targets.items():
        if outcomes[lane] != saved[lane] or lane not in entries:
            raise RuntimeError(f"Did not reproduce the saved result and floor {FLOOR} for {seeds[lane]}")
        if group == "passed" and lane not in exits:
            raise RuntimeError(f"No postcombat observation for {seeds[lane]}")
        hp_after = exits[lane] if lane in exits else 0
        frames = traces[lane]
        rounds = combat_rounds(frames, hp_after)
        turn_index = 0
        for i, frame in enumerate(frames):
            following_hp = frames[i + 1]["hp"] if i + 1 < len(frames) else hp_after
            if i and frames[i - 1]["turn"] != frame["turn"]:
                turn_index += 1
            turn = rounds[turn_index]
            loss = max(0, frame["hp"] - following_hp)
            if frame["kind"] == "END_TURN":
                turn["end_turn_frame"] = dict(hp=frame["hp"], block=frame["block"], energy=frame["energy"],
                                               playable_cards=frame["playable_cards"], intents=frame["intents"],
                                               hp_decrease_to_next_observation=loss)
            turn["observed_hp_decrease"] = turn.get("observed_hp_decrease", 0) + loss
        cases.append(dict(
            seed=seeds[lane], group=group, outcome=outcomes[lane]["outcome"], entry=entries[lane],
            combat_completed=lane in exits, hp_after_combat=hp_after,
            observed_hp_decrease=sum(turn["observed_hp_decrease"] for turn in rounds),
            potions_used=sum(frame["kind"] == "USE_POTION" for frame in frames), rounds=rounds,
        ))
    return cases


def summarize(cases):
    cohorts = {"lost": [], "passed": []}
    for case in cases:
        cohorts[case["group"]].append(case)
    report = {}
    for name, rows in cohorts.items():
        entries = [row["entry"] for row in rows]
        turns = defaultdict(list)
        for row in rows:
            for turn in row["rounds"]:
                turns[turn["turn"]].append(turn["observed_hp_decrease"])
        encounters = defaultdict(list)
        for entry in entries:
            encounters[" + ".join(entry["enemies"])].append(entry["hp"] / entry["max_hp"])
        report[name] = dict(
            n=len(rows), completed_combat=sum(row["combat_completed"] for row in rows),
            entry_hp_median=median(entry["hp"] for entry in entries),
            entry_hp_fraction_median=median(entry["hp"] / entry["max_hp"] for entry in entries),
            entry_potions_median=median(len(entry["potions"]) for entry in entries),
            entries_without_potions=sum(not entry["potions"] for entry in entries),
            entries_with_potions_used=sum(row["potions_used"] > 0 for row in rows if row["entry"]["potions"]),
            deck_size_median=median(entry["deck_size"] for entry in entries),
            upgraded_cards_median=median(entry["upgraded_cards"] for entry in entries),
            basic_strikes_and_defends_median=median(entry["basic_strikes_and_defends"] for entry in entries),
            by_encounter={boss: dict(n=len(hp), entry_hp_fraction_median=median(hp))
                          for boss, hp in sorted(encounters.items())},
            turn_hp_decrease=[dict(turn=turn, reached=len(values), hp_decrease_median=median(values),
                                   total_hp_decrease=sum(values)) for turn, values in sorted(turns.items())],
        )
    return report


def compare_saved(run):
    details = read_json(run / "floor17-diagnosis.json")
    if details["floor"] != FLOOR:
        raise ValueError("Expected floor 17 replay details")
    cases = [case for case in details["cases"] if case["entry"]["enemies"] == [FOCUS_BOSS]]
    if {case["group"] for case in cases} != {"lost", "passed"}:
        raise ValueError(f"Need at least one death and one clear against {FOCUS_BOSS}")
    groups = summarize(cases)
    for name, group in groups.items():
        rows = [case for case in cases if case["group"] == name]
        group.pop("by_encounter")
        group["full_hp_entries"] = sum(row["entry"]["hp"] == row["entry"]["max_hp"] for row in rows)
        group["entry_potions_used_counts"] = dict(sorted(Counter(row["potions_used"] for row in rows).items()))
        for turn in group["turn_hp_decrease"]:
            frames = [frame for row in rows for frame in row["rounds"] if frame["turn"] == turn["turn"]]
            turn["player_hp_start_median"] = median(frame["hp_start"] for frame in frames)
            turn["boss_hp_start_median"] = median(sum(hp for _, hp in frame["enemies"]) for frame in frames)
    game_rows = []
    for case in cases:
        entry = case["entry"]
        rounds = case["rounds"]
        game_rows.append(dict(
            seed=case["seed"], group=case["group"], hp=entry["hp"], max_hp=entry["max_hp"],
            potions=entry["potions"], potions_used=case["potions_used"], deck_size=entry["deck_size"],
            upgraded_cards=entry["upgraded_cards"], rounds=len(rounds), hp_after=case["hp_after_combat"],
            hp_start_by_turn=[frame["hp_start"] for frame in rounds],
            boss_hp_start_by_turn=[sum(hp for _, hp in frame["enemies"]) for frame in rounds],
            hp_decrease_by_turn=[frame["observed_hp_decrease"] for frame in rounds],
        ))
    worst_rounds = sorted(
        ((case, frame) for case in cases if case["group"] == "lost" for frame in case["rounds"]),
        key=lambda item: item[1]["observed_hp_decrease"], reverse=True,
    )[:3]
    return dict(floor=FLOOR, encounter=FOCUS_BOSS, groups=groups, cases=game_rows,
                largest_loss_rounds=[dict(seed=case["seed"], **frame) for case, frame in worst_rounds])


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "overnight-run"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--per-group", type=int, default=24)
    parser.add_argument("--compare-saved", action="store_true")
    args = parser.parse_args()
    if args.compare_saved:
        print(json.dumps(compare_saved(args.overnight_run), indent=2, allow_nan=False))
        return
    if args.per_group < 1:
        parser.error("--per-group must be positive")
    summary = read_json(args.overnight_run / "summary.json")
    manifest = read_json(args.overnight_run / "manifest.json")
    plan = manifest["plan"]
    if (summary["status"] != "complete" or summary["manifest"] != manifest
            or summary["evaluation"]["attempted"] != plan["eval_count"]):
        raise ValueError("Expected the completed overnight evaluation")
    ref = read_json(args.ref / "manifest.json")
    if any(ref[key] != value for key, value in plan["source_environment"].items()):
        raise ValueError("Run environment differs from the original PPO")
    vocab = check_inputs(args, ref, ref)
    labels, device = configure_replay(args, ref, vocab)
    paths = [checked_file(args.package / CHECKPOINTS[name][0], ref["checkpoints"][name])
             for name in ("frozen", "act3")]
    paths.append(checked_file(args.ref / "picker.pt", plan["reference_sha256"]))
    models = [load_policy(path, ref["vocab_sha256"]).to(device).eval() for path in paths]
    batches, population = choose_batches(args.overnight_run, summary, args.per_group)
    cases = []
    with TemporaryDirectory(prefix="floor17-diagnosis-", dir=args.scratch) as scratch:
        runtime = Namespace(out=Path(scratch), engine_timeout=45)
        with Engines(runtime, "floor17-diagnosis", plan["envs_per_shard"]) as engines:
            for i, (seeds, rows, targets) in enumerate(batches, start=1):
                cases.extend(replay_batch(engines, seeds, rows, targets, models, labels, device, ref["decision_limit"]))
                if i % 12 == 0 or i == len(batches):
                    print(f"Floor {FLOOR}: {i}/{len(batches)} original batches replayed", file=sys.stderr, flush=True)
    details = args.overnight_run / "floor17-diagnosis.json"
    groups = summarize(cases)
    write_json(details, dict(floor=FLOOR, selection_seed=SELECTION_SEED, population=population, groups=groups, cases=cases))
    print(json.dumps(dict(status="complete", floor=FLOOR, selection_seed=SELECTION_SEED,
                          population=population, groups=groups, details=str(details)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
