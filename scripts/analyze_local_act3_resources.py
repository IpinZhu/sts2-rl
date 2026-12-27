"""Compare public Act 3 inventories and outcomes in the frozen confirmation run."""

from collections import Counter
import csv
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from scripts import collect_local_act3_resources as replay
from scripts.collect_local_act3_resources import ROOT, arch, base, confirm
from scripts.train_alphadefect_ppo import atomic_write


CATALOG = base.local.RUNTIME / "upstream/game-v0.115.0/engine/catalog/v0.115.0/catalog.json"
CATALOG_SHA = "92e68730eefaea42566fda5b68b73dd3440e4dfb305dd82313b5cb4c4a152bda"


def load_verified():
    report = arch.read(confirm.ROOT / "summary.json")
    data = {a: {} for a in confirm.ARMS}
    for name in confirm.PARTS:
        folder = ROOT / name
        plan = report["plan"]
        if arch.read(folder / "manifest.json") != replay.manifest(name, plan):
            raise ValueError("Replay manifest mismatch")
        hashes = {}
        for arm, key, block in replay.batches(replay.reference(name, plan)):
            rows = arch.read(folder / key)
            hashes[key] = arch.digest(folder / key)
            replay.validate(rows, block)
            for r in rows:
                seed = r["run"]["seed"]
                if seed in data[arm] or r["run"]["outcome"] not in ("won", "lost"):
                    raise ValueError(f"Invalid replay {arm} {seed}")
                data[arm][seed] = r
        if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes):
            raise ValueError("Replay file changed")
    for arm, rows in data.items():
        if (len(rows) != report["strict"]["act3"]["counts"][arm]
                or sum(r["run"]["outcome"] == "won" for r in rows.values()) != report["strict"]["wins"]["counts"][arm]):
            raise ValueError("Entrants or wins differ from confirmation")
    return data, report


def catalog():
    if arch.digest(CATALOG) != CATALOG_SHA:
        raise ValueError("Unexpected game catalog")
    return {e["id"]: e for e in arch.read(CATALOG)["entities"]}


def describe(row, entities):
    e, fights = row["entry"], row["fights"]
    first = fights[0] if fights else None
    boss = next((f for f in fights if f["room"] == 3), None)
    cards = [entities[i] for i, *_ in e["cards"]]
    upgraded = sum(level > 0 for _, level, *_ in e["cards"])
    return dict(hp=e["hp"], max_hp=e["max_hp"], hp_pct=100*e["hp"]/e["max_hp"],
                gold=e["gold"], slots=e["slots"], potions=len(e["potions"]), empty=int(not e["potions"]),
                rare_potions=sum(entities[i]["rarity"] == "Rare" for i in e["potions"]),
                relics=len(e["relics"]), usable_relics=sum(not (f[2] or f[4]) for _, f in e["relics"]),
                cards=len(cards), upgraded=upgraded, upgraded_pct=100*upgraded/len(cards) if cards else None,
                basic=sum(c["rarity"] == "Basic" for c in cards),
                rare=sum(c["rarity"] == "Rare" for c in cards),
                attacks=sum(c["type"] == "Attack" for c in cards),
                skills=sum(c["type"] == "Skill" for c in cards),
                powers=sum(c["type"] == "Power" for c in cards),
                curses=sum(c["type"] == "Curse" for c in cards),
                first_hp=first["hp"] if first else None,
                first_max_hp=first["max_hp"] if first else None,
                first_full=int(first["hp"] == first["max_hp"]) if first else None,
                first_potions=first["potions"] if first else None,
                first_gold=first["gold"] if first else None, boss=int(boss is not None),
                boss_hp=boss["hp"] if boss else None, boss_max_hp=boss["max_hp"] if boss else None,
                boss_potions=boss["potions"] if boss else None, won=int(row["run"]["outcome"] == "won"))


def inventory(e):
    """Ignore order, keep duplicate items. Card variants include upgrades and enchantments."""
    return dict(potions=sorted(e["potions"]), relics=sorted(i for i, _ in e["relics"]),
                relic_states=sorted(e["relics"]), cards=sorted(i for i, *_ in e["cards"]),
                variants=sorted(e["cards"]))


def differences(a, b):
    x, y = inventory(a), inventory(b)
    flags = {k: x[k] != y[k] for k in x}
    flags.update({k: a[k] != b[k] for k in ("hp", "max_hp", "gold", "slots")})
    flags["carry"] = any(flags[k] for k in ("max_hp", "gold", "slots", "potions", "relic_states", "variants"))
    flags["any"] = flags["carry"] or flags["hp"]
    return flags


def stats(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    wins, bosses = sum(r["won"] for r in rows), sum(r["boss"] for r in rows)
    if any(r["won"] and not r["boss"] for r in rows):
        raise ValueError("Won without observing the final boss")
    return dict(n=n, wins=wins, pre_boss_losses=n-bosses, boss_losses=bosses-wins,
                first_fights=sum(r["first_full"] is not None for r in rows),
                full_first_fights=sum(r["first_full"] == 1 for r in rows),
                means={k: fmean(v) if (v := [r[k] for r in rows if r[k] is not None]) else None for k in rows[0]})


def paired_values(pairs, key):
    values = [(a[key], b[key]) for a, b in pairs if a[key] is not None and b[key] is not None]
    n = len(values)
    if not n:
        return dict(n=0)
    d = [y-x for x, y in values]
    mean = fmean(d)
    radius = 1.96*stdev(d)/sqrt(n) if n > 1 else None
    return dict(n=n, left=fmean(x for x, _ in values), right=fmean(y for _, y in values),
                delta=mean, ci95=[mean-radius, mean+radius] if n > 1 else None,
                more=sum(x > 0 for x in d), fewer=sum(x < 0 for x in d))


def tally(pairs):
    gained = sum(b["won"] > a["won"] for a, b in pairs)
    lost = sum(b["won"] < a["won"] for a, b in pairs)
    return dict(n=len(pairs), gained=gained, lost=lost, net=gained-lost)


def compare(pairs):
    return dict(**tally(pairs), left=stats([a for a, _ in pairs]), right=stats([b for _, b in pairs]),
                metrics={k: paired_values(pairs, k) for k in pairs[0][0]} if pairs else {})


def item_counts(entries, entities):
    counts = Counter()
    for e in entries:
        for item in e["potions"] + [i for i, _ in e["relics"]] + [i for i, *_ in e["cards"]]:
            counts[entities[item]["key"]] += 1
    return counts


def item_table(pairs, entities):
    left, right = (item_counts((p[j] for p in pairs), entities) for j in range(2))
    return {k: dict(left=left[k], right=right[k], delta=right[k]-left[k]) for k in sorted(left.keys() | right.keys())}


def deficits(pairs, first, second):
    groups = {"neither": [], first: [], second: [], "both": []}
    for x, y in pairs:
        lower = [k for k in (first, second) if y[k] < x[k]]
        key = "both" if len(lower) == 2 else lower[0] if lower else "neither"
        groups[key].append((x, y))
    return {name: tally(group) for name, group in groups.items()}


def summarize(data, metrics, entities):
    a, b = (metrics[arm] for arm in confirm.ARMS)
    common = sorted(a.keys() & b.keys())
    common_set = set(common)
    pairs = [(a[s], b[s]) for s in common]
    entries = [(data["G2"][s]["entry"], data["Combat"][s]["entry"]) for s in common]
    flags = [differences(*p) for p in entries]
    changes = {k: tally([p for f, p in zip(flags, pairs) if f[k]]) for k in flags[0]}
    combinations = {}
    for label, pots, deck in (("neither", False, False), ("potions", True, False),
                              ("deck", False, True), ("both", True, True)):
        combinations[label] = tally([p for f, p in zip(flags, pairs)
                                     if f["potions"] == pots and f["variants"] == deck])
    directions = {}
    for k in ("hp", "max_hp", "potions", "gold", "relics", "usable_relics", "cards", "upgraded",
              "curses", "powers", "first_hp", "first_potions", "boss_hp", "boss_potions"):
        groups = {x: [] for x in ("more", "same", "fewer")}
        for x, y in pairs:
            if x[k] is not None and y[k] is not None:
                groups["more" if y[k] > x[k] else "fewer" if y[k] < x[k] else "same"].append((x, y))
        directions[k] = {label: tally(group) for label, group in groups.items()}
    gained = [(x, y) for x, y in pairs if x["won"] < y["won"]]
    lost = [(x, y) for x, y in pairs if x["won"] > y["won"]]
    flips = [(x, y) if y["won"] else (y, x) for x, y in pairs if x["won"] != y["won"]]
    bosses = [(x, y) for x, y in pairs if x["boss"] and y["boss"]]
    boss_flips = [(x, y) for x, y in flips if x["boss"] and y["boss"]]
    flip_entries = [(u, v) if y["won"] else (v, u) for (x, y), (u, v) in zip(pairs, entries)
                    if x["won"] != y["won"]]
    by_part = {}
    for name, (lo, hi) in confirm.PARTS.items():
        seeds = set(confirm.SEEDS[lo:hi])
        subset = [p for s, p in zip(common, pairs) if s in seeds]
        by_part[name] = compare(subset)
    return dict(all_entrants={arm: stats(list(group.values())) for arm, group in metrics.items()},
                unique={arm: stats([r for seed, r in group.items() if seed not in common_set])
                        for arm, group in metrics.items()},
                common=compare(pairs), gained=compare(gained), lost=compare(lost), by_part=by_part,
                both_boss=compare(bosses), boss_loser_vs_winner=compare(boss_flips),
                boss_deficits=deficits(bosses, "boss_hp", "boss_potions"),
                potion_deficits=deficits(bosses, "potions", "boss_potions"),
                loser_vs_winner=compare(flips), changed=changes, directions=directions, combinations=combinations,
                items=item_table(entries, entities), loser_vs_winner_items=item_table(flip_entries, entities))


def write_rows(path, data, metrics, entities):
    def name(i):
        return entities[i]["key"].split(".", 1)[-1]

    def card(c):
        i, level, extra, amount = c
        return name(i) + (f"+{level}" if level else "") + (f"@{name(extra)}:{amount}" if extra else "")

    common = data["G2"].keys() & data["Combat"].keys()
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for seed in sorted(data["G2"].keys() | data["Combat"].keys()):
            for arm in confirm.ARMS:
                if seed not in data[arm]:
                    continue
                row = data[arm][seed]
                e = row["entry"]
                out = dict(seed=seed, arm=arm, both_entered=int(seed in common), entry_floor=e["floor"],
                           last_act2_hp=row["before"]["hp"], **metrics[arm][seed],
                           end_floor=row["run"]["floor"],
                           potion_list=" | ".join(map(name, e["potions"])),
                           relic_list=" | ".join(name(i) + ("*" if (f[2] or f[4]) else "") for i, f in e["relics"]),
                           deck=" | ".join(map(card, e["cards"])))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(out))
                    writer.writeheader()
                writer.writerow(out)


def main():
    data, ref = load_verified()
    entities = catalog()
    metrics = {arm: {s: describe(row, entities) for s, row in group.items()} for arm, group in data.items()}
    report = summarize(data, metrics, entities)
    counts = Counter((row["before"]["decision"], row["entry"]["decision"],
                      row["before"]["hp"] == row["entry"]["hp"]) for group in data.values() for row in group.values())
    csv_path = ROOT / "entrants.csv"
    atomic_write(csv_path, lambda path: write_rows(path, data, metrics, entities))
    arch.write_json(ROOT / "summary.json", dict(status="complete", reference=replay.REFERENCE,
                    analysis=arch.digest(Path(__file__)), catalog=CATALOG_SHA, csv=arch.digest(csv_path),
                    excluded=ref["excluded"], transition=[dict(before=k[0], entry=k[1], hp_equal=k[2], n=v)
                                                        for k, v in sorted(counts.items())], **report))
    print("Common entrants:", {k: report["common"][k] for k in ("n", "gained", "lost", "net")})
    print(csv_path)


if __name__ == "__main__":
    main()
