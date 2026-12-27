"""Audit completed Act 1 confirmation batches and describe public combat observations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts import confirm_local_act1_boss as trial
from scripts.collect_local_boss import VOCAB
from scripts.confirm_local_act1_boss import PARTS, ROOT, WIDTH, arch, pilot


ROOMS = {1: "normal", 2: "elite", 3: "boss"}


def batches(report):
    if report["status"] != "complete" or report["pairs"] != arch.digest(ROOT/"pairs.csv"):
        raise ValueError("Missing or changed paired results")
    rows = []
    for part, seeds in PARTS.items():
        folder = ROOT/part
        summary = folder/"summary.json"
        if (arch.digest(summary) != report["archives"][part]
                or arch.read(folder/"manifest.json") != dict(report["plan"], part=part)):
            raise ValueError("Changed confirmation partition")
        hashes = arch.read(summary)["hashes"]
        for i in range(0, len(seeds), WIDTH):
            path = folder/f"{i:06d}.json"
            if arch.digest(path) != hashes[path.name]:
                raise ValueError("Changed fight archive")
            batch = arch.read(path)
            block = trial.validate(batch, seeds[i:i+WIDTH])
            rows.extend(block)
            for r, a, b in zip(block, batch["control"], batch["treatment"], strict=True):
                if r["valid"]:
                    yield r, a, b
    if any(report[k] != v for k, v in pilot.summarize(rows).items()):
        raise ValueError("Results differ from paired summary")


def before_handoff(game):
    prefix = []
    for f in game["fights"]:
        if f["act"] != 1:
            break
        if f["room"] == 3:
            prefix.append(dict(f, exit_hp=None))
            break
        prefix.append(f)
    return prefix


def observe(game, rooms, outside):
    run, fights = game["run"], game["fights"]
    died = run["outcome"] == "lost"
    if died and not game["last_room"]:
        outside[run["act"]+1] += 1
    elif died and (not fights or (fights[-1]["act"], fights[-1]["room"]) != (run["act"]+1, game["last_room"])):
        raise ValueError("Terminal room mismatch")
    for i, f in enumerate(fights):
        if "exit_hp" not in f or f["room"] not in ROOMS or f["act"] not in (1, 2, 3):
            raise ValueError("Incomplete combat observation")
        fatal = died and i == len(fights)-1 and bool(game["last_room"])
        rooms[f["act"], f["room"]].append((f, fatal))


def describe(sample, basics):
    complete = [f for f in sample if f["size"] and f["size"] == len(f["prior_deck"])]
    if not sample:
        return dict(n=0)
    result = dict(n=len(sample), complete_decks=len(complete), **{
        k: mean(f[k] for f in sample) for k in ("hp", "max_hp", "size", "potions")})
    if complete:
        result["basic_fraction"] = mean(sum(c in basics for c in f["prior_deck"])/f["size"] for f in complete)
    return result


def summarize_rooms(rooms, basics):
    out = {}
    for (act, room), items in sorted(rooms.items()):
        net = [f["hp"]-f["exit_hp"] for f, _ in items]
        deaths = sum(fatal for _, fatal in items)
        low_hp = [fatal for f, fatal in items if 2*f["hp"] <= f["max_hp"]]
        out[f"{act}_{ROOMS[room]}"] = dict(
            fights=len(items), deaths=deaths, death_rate=deaths/len(items), mean_net_hp_loss=mean(net),
            half_hp_or_less=dict(fights=len(low_hp), deaths=sum(low_hp)),
            net_loss_20_or_more=sum(x >= 20 for x in net),
            survived=describe([f for f, fatal in items if not fatal], basics),
            died=describe([f for f, fatal in items if fatal], basics))
    return out


def first_boss_decks(items, basics):
    """Compare decks at a common mix of Act 1 bosses and entry HP bands."""
    strata = defaultdict(lambda: [[], []])
    totals = [[], []]
    for f, fatal in items:
        if not f["size"] or len(f["prior_deck"]) != f["size"]:
            continue
        high = 2*sum(c in basics for c in f["prior_deck"]) >= f["size"]
        band = sum(4*f["hp"] > level*f["max_hp"] for level in (2, 3))
        strata[f["encounter"], band][high].append(fatal)
        totals[high].append(fatal)
    shared = [s for s in strata.values() if all(s)]
    n = sum(len(a)+len(b) for a, b in shared)
    result = dict(overlap=n, missing=len(items)-sum(map(len, totals)))
    for i, key in enumerate(("below_half", "at_least_half")):
        rate = sum((len(s[0])+len(s[1]))*mean(s[i]) for s in shared)/n if n else None
        result[key] = dict(n=len(totals[i]), deaths=sum(totals[i]), standardized_rate=rate)
    return result


def analyze(records, basics):
    rooms, outside = [defaultdict(list), defaultdict(list)], [Counter(), Counter()]
    matched, changed, same = [], [], []
    n = 0
    for row, a, b in records:
        n += 1
        if before_handoff(a) != before_handoff(b):
            raise ValueError("Divergent combat observations before handoff")
        for i, game in enumerate((a, b)):
            observe(game, rooms[i], outside[i])
        pair = [next((f for f in game["fights"] if f["act"] == 2), None) for game in (a, b)]
        if all(pair):
            matched.append(pair)
            if all(f["size"] and len(f["prior_deck"]) == f["size"] for f in pair):
                equal = Counter(pair[0]["prior_deck"]) == Counter(pair[1]["prior_deck"])
                (same if equal else changed).append(row)
    comparison = dict(n=len(matched), missing_decks=len(matched)-len(same)-len(changed),
                      same_hp=sum(a["hp"] == b["hp"] for a, b in matched),
                      more_potions=sum(a["potions"] < b["potions"] for a, b in matched),
                      fewer_potions=sum(a["potions"] > b["potions"] for a, b in matched),
                      same_cards=pilot.stats.compare(same, "Base", "Act1"),
                      changed_cards=pilot.stats.compare(changed, "Base", "Act1"))
    result = dict(pairs=n, first_act2_combat=comparison)
    for i, name in enumerate(("control", "treatment")):
        comparison[name] = describe([p[i] for p in matched], basics)
        result[name] = dict(rooms=summarize_rooms(rooms[i], basics), outside_deaths=dict(outside[i]),
                            first_boss_decks=first_boss_decks(rooms[i].get((1, 3), []), basics))
    return result


def repeat(report):
    """Reverse the first 16 lanes of each partition and play without the observer."""
    args, g2, first, second, final, plan = trial.prepare()
    if plan != report["plan"]:
        raise ValueError("Changed confirmation plan")
    width = WIDTH//2
    args.out = ROOT/"repeat"
    changes, unknown, seeds = [], [], []
    with trial.source.running(args.out):
        trial.base.bind(args.out, dict(plan, repeat_width=width, source=arch.digest(ROOT/"summary.json"),
                                       check=arch.digest(Path(__file__))))
        with arch.Engines(args, "repeat", width) as engines:
            for part, group in PARTS.items():
                block = group[:width][::-1]
                old = arch.read(ROOT/part/"000000.json")
                new = dict(control=trial.study.confirmed.pilot.play(engines, block, g2, second, final),
                           treatment=pilot.play(engines, block, g2, first, second, final))
                for arm in new:
                    for seed, a, b in zip(block, old[arm][:width][::-1], new[arm], strict=True):
                        if a["run"]["seed"] != seed or b["run"]["seed"] != seed:
                            raise ValueError("Unexpected repeat order")
                        keys = [k for k in ("tape", "entries", "specialist_steps", "run") if a[k] != b[k]]
                        if keys:
                            changes.append(dict(seed=seed, arm=arm, keys=keys))
                        if b["run"]["outcome"] not in arch.NORMAL:
                            unknown.append(dict(seed=seed, arm=arm))
                arch.write_json(args.out/(part+".json"), new)
                seeds.extend(block)
                arch.progress(args, "repeat", len(seeds), width*len(PARTS))
        result = dict(status="failed" if changes or unknown else "complete", seeds=seeds, games=2*len(seeds),
                      changes=changes, unknown=unknown)
        arch.write_json(args.out/"summary.json", result)
        arch.write_json(args.out/"progress.json", dict(status=result["status"], completed=len(seeds), planned=len(seeds)))
        if changes or unknown:
            raise ValueError("Repeat check failed, see repeat/summary.json")
        print("Matched all", result["games"], "unobserved reruns")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Also repeat 48 pairs without logging combat boundaries")
    options = parser.parse_args()
    summary = ROOT/"summary.json"
    report = arch.read(summary)
    vocab = VOCAB.read_text(encoding="utf-8").splitlines()
    basics = [vocab.index("CARD."+name+"_IRONCLAD") for name in ("STRIKE", "DEFEND")]
    result = analyze(batches(report), basics)
    result.update(source=arch.digest(summary), analyzer=arch.digest(Path(__file__)), vocab=arch.digest(VOCAB))
    arch.write_json(ROOT/"diagnostics.json", result)
    print(result["first_act2_combat"])
    if options.repeat:
        repeat(report)
