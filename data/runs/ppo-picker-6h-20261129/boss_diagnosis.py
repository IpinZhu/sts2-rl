"""Locate the paired runs behind changes in final Boss arrival and wins."""

from collections import Counter
import json
from pathlib import Path
import sys


NORMAL = {"won", "lost"}
GROUPS = ("both_enter", "lower_kl_only", "reference_only", "neither_enter")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(run):
    manifest = read(run / "manifest.json")
    summary = read(run / "summary.json")
    rows = {}
    for path in sorted((run / "batches").glob("*.json")):
        for row in read(path)["ppo"]:
            seed = row["seed"]
            if seed in rows:
                raise ValueError(f"Duplicate seed {seed} in {run}")
            rows[seed] = row
    if len(rows) != summary["attempted"]:
        raise ValueError(f"Batch count differs from summary in {run}")
    return manifest, rows


def describe(row):
    entry = row["boss_entry"]
    if entry is None:
        act = row["act"]
        return f"{row['outcome']}@A{act + 1 if act is not None else '?'}/F{row['floor']}"
    return f"{row['outcome']} HP={entry['hp']}/{entry['max_hp']} pots={entry['potions']}"


def paired_report(ref_dir, low_dir):
    ref_manifest, ref = load(ref_dir)
    low_manifest, low = load(low_dir)
    fields = ("game_version", "checkpoints", "vocab_sha256", "engine_sha256", "eval_prefix", "eval_count")
    if any(ref_manifest[name] != low_manifest[name] for name in fields):
        raise ValueError("These runs do not share an evaluation configuration")
    common = ref.keys() & low.keys()
    totals = {group: Counter() for group in GROUPS}
    changed = []
    for seed in sorted(common):
        a, b = ref[seed], low[seed]
        if a["outcome"] not in NORMAL or b["outcome"] not in NORMAL:
            continue
        a_enter, b_enter = a["boss_entry"] is not None, b["boss_entry"] is not None
        group = GROUPS[(not a_enter) * 1 + (not b_enter) * 2]
        wins = a["outcome"] == "won", b["outcome"] == "won"
        tally = totals[group]
        tally["pairs"] += 1
        tally["reference_wins"] += wins[0]
        tally["lower_kl_wins"] += wins[1]
        tally["wins_gained"] += not wins[0] and wins[1]
        tally["wins_lost"] += wins[0] and not wins[1]
        if a_enter != b_enter or wins[0] != wins[1]:
            changed.append((group, seed, a, b))

    print(f"Shared seeds: {len(common)}; complete pairs: {sum(c['pairs'] for c in totals.values())}")
    print(f"{'Boss arrival':<16} {'Pairs':>5} {'Ref wins':>8} {'Low wins':>8} {'Gained':>6} {'Lost':>6}")
    for group, row in totals.items():
        print(f"{group:<16} {row['pairs']:>5} {row['reference_wins']:>8} {row['lower_kl_wins']:>8}"
              f" {row['wins_gained']:>6} {row['wins_lost']:>6}")
    print("\nChanged seeds (reference -> lower KL)")
    for group, seed, a, b in sorted(changed, key=lambda item: (GROUPS.index(item[0]), item[1])):
        entry_note = ""
        if a["boss_entry"] and b["boss_entry"]:
            same = a["boss_entry"]["sha256"] == b["boss_entry"]["sha256"]
            entry_note = f" | same_entry_hash={same}"
        print(f"{group:<16} {seed} {describe(a)} -> {describe(b)}{entry_note}")


if __name__ == "__main__":
    paired_report(*map(Path, sys.argv[1:]))
