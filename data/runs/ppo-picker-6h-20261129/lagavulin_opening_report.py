"""Compare wins and deaths within encounters in the saved Lagavulin rescue replays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(report):
    summary = report["summary"]
    opening_summary = summary["early_act2"]
    floors = set(opening_summary["floors"])
    by_encounter = defaultdict(list)
    by_node = Counter()
    deaths_by_node = Counter()
    map_gains = defaultdict(list)
    deaths = []
    cases = report["cases"]
    if len({case["seed"] for case in cases}) != len(cases) or len(cases) != summary["rescued"]:
        raise ValueError("Saved seed count differs from the rescue summary")

    for case in cases:
        seed = case["seed"]
        opening = case["early_act2"]
        fight_counts = Counter(fight["floor"] for fight in opening["fights"])
        combat_drops = defaultdict(list)
        for change in opening["hp_changes"]:
            delta = change["hp_after"] - change["hp_before"]
            if change["decision"] == "MAP" and delta > 0:
                step = (change["from_act"], change["from_floor"], change["to_act"], change["to_floor"], change["action"])
                map_gains[step].append((seed, delta, change["hp_after"] == change["max_hp_after"]))
            if delta < 0 and change["combat"] and change["from_act"] == 2 and change["to_act"] == 2:
                floor = change["from_floor"]
                if floor == change["to_floor"]:
                    combat_drops[floor].append(-delta)

        for fight in opening["fights"]:
            floor = fight["floor"]
            if floor not in floors:
                continue
            node = fight["node"]
            enemies = tuple(sorted(fight["enemies"]))
            largest_drop = (max(combat_drops[floor], default=0) if fight_counts[floor] == 1 else None)
            by_encounter[node, enemies].append((fight, largest_drop))
            by_node[node] += 1
            if fight["outcome"] == "lost":
                deaths_by_node[node] += 1
                deaths.append(dict(seed=seed, floor=floor, node=node, enemies=enemies,
                                   entry_hp=fight["hp_in"], max_hp=fight["max_hp_in"],
                                   potions_in=fight["potions_in"], potions_used=fight["potions_used"],
                                   largest_observed_nonterminal_drop=largest_drop))

    expected = opening_summary["combat_exposure_by_node"]
    if (by_node != Counter({node: row["fights"] for node, row in expected.items()})
            or deaths_by_node != Counter({node: row["deaths"] for node, row in expected.items()})):
        raise ValueError("Saved fight counts differ from the opening summary")
    expected_map_hp = sum(row["positive_hp_changes_total_by_source"].get("MAP", 0)
                          for row in opening_summary["resources_by_outcome"].values())
    within_act_gains = sum(delta for step, rows in map_gains.items() if step[0] == step[2]
                           for _, delta, _ in rows)
    if within_act_gains != expected_map_hp:
        raise ValueError("Saved MAP HP changes differ from the opening summary")

    encounters = []
    for (node, enemies), rows in by_encounter.items():
        losses = [(fight, drop) for fight, drop in rows if fight["outcome"] == "lost"]
        if losses:
            wins = [(fight, drop) for fight, drop in rows if fight["outcome"] == "won"]
            encounters.append(dict(node=node, enemies=enemies, losses=fight_stats(losses), wins=fight_stats(wins)))
    encounters.sort(key=lambda row: (-row["losses"]["n"], row["node"], row["enemies"]))
    deaths.sort(key=lambda row: (row["floor"], row["seed"]))
    map_transitions = [dict(from_act=step[0], from_floor=step[1], to_act=step[2], to_floor=step[3], action=step[4],
                            transitions=len(rows), seeds=len({seed for seed, _, _ in rows}),
                            total_hp_gained=sum(delta for _, delta, _ in rows), reaches_full_hp=sum(full for _, _, full in rows))
                       for step, rows in sorted(map_gains.items())]
    return dict(floors=sorted(floors), encounters_with_deaths=encounters,
                deaths=deaths, map_hp_gains_by_transition=map_transitions)


def fight_stats(rows):
    drops = [drop for _, drop in rows if drop is not None]
    return dict(n=len(rows), entry_hp_median=median(fight["hp_in"] for fight, _ in rows) if rows else None,
                entry_hp_percent_median=(median(100 * fight["hp_in"] / fight["max_hp_in"] for fight, _ in rows)
                                         if rows else None),
                largest_observed_nonterminal_drop_median=median(drops) if drops else None,
                drop_observations=len(drops))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case_file", type=Path)
    args = parser.parse_args()
    report = json.loads(args.case_file.read_text(encoding="utf-8-sig"))
    print(json.dumps(summarize(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
