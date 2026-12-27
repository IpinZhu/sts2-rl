"""Describe third-act economy, final decks and matched public-policy handoffs."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch

from scripts import analyze_local_act3_resources as resources
from scripts import eval_local_boss_handoff as trials
from scripts import eval_local_boss_opening as opening
from scripts.collect_local_boss import ROOT, arch, confirm
from scripts.eval_local_boss_handoff import vocab
from scripts.train_alphadefect_ppo import atomic_write


def split(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return dict(sorted(groups.items()))


def economy(row):
    shops = row["shops"]
    last = shops[-1] if shops else None
    exits = [s for s in shops if s["kind"] == 11]
    options = [i for i, _ in last["offers"]] if last and last["kind"] == 11 else []
    if not last:
        bucket = "no_visit"
    elif last["kind"] != 11:
        bucket = "other_exit"
    elif last["gold"] < 300:
        bucket = "below_300_at_exit"
    elif any(trials.extra_item(i) for i in options):
        bucket = "relic_or_potion"
    elif options:
        bucket = "other_buys"
    else:
        bucket = "no_buy"
    shop_id = vocab().index("MAPNODE:Shop")
    bypass = [m for m in row["maps"] if shop_id in m["options"] and m["picked"] != shop_id]
    return dict(shops=len({s["floor"] for s in shops}), exit_group=bucket,
                last_gold=last["gold"] if last and last["kind"] == 11 else None,
                last_floor=last["floor"] if last else None,
                left_buyable=int(any(trials.eligible(s) for s in exits)),
                bypass=int(bool(bypass)), bypass_rich=int(any(m["gold"] >= 300 for m in bypass)),
                purchases=sum(s["kind"] == 14 for s in shops))


def battle(actions, entities):
    played = [a for a in actions if a["kind"] == 2]
    potions = [a for a in actions if a["kind"] == 3]
    return dict(turns=max(a["turn"] for a in actions), played=len(played), used=len(potions),
                first_turn_pots=sum(a["turn"] == 1 for a in potions),
                first_turn_plays=sum(a["turn"] == 1 for a in played),
                first_turn_powers=sum(a["turn"] == 1 and entities[a["item"]]["type"] == "Power" for a in played),
                last_pots=len(actions[-1]["potions"]), could_use=int(actions[-1]["can_use"]))


def flatten(row, entities):
    run = row["run"]
    result = dict(seed=run["seed"], boss=vocab()[row["boss"]], won=int(run["outcome"] == "won"),
                  reached=int(bool(row["actions"])), entry_gold=row["entry_gold"], **economy(row))
    if not row["actions"]:
        if result["won"]:
            raise ValueError("Win without boss")
        return result
    start, deck = row["start"], row["deck"]
    if (start["boss"] != row["boss"] or deck["decision"] != "MAP"
            or start["cards"] != len(deck["cards"]) or row["fights"][-1]["room"] != 3):
        raise ValueError(f"Unverified final deck {run['seed']}")
    cards = [entities[i] for i, *_ in deck["cards"]]
    pots = row["actions"][0]["potions"]
    result.update(hp=start["hp"], max_hp=start["max_hp"], gold=start["gold"],
                  potions=len(pots), relics=sum(not (f[2] or f[4]) for _, f in deck["relics"]),
                  cards=len(cards), upgraded=sum(level > 0 for _, level, *_ in deck["cards"]),
                  basic=sum(c["rarity"] == "Basic" for c in cards),
                  rare=sum(c["rarity"] == "Rare" for c in cards),
                  powers=sum(c["type"] == "Power" for c in cards),
                  attacks=sum(c["type"] == "Attack" for c in cards),
                  skills=sum(c["type"] == "Skill" for c in cards),
                  curses=sum(c["type"] == "Curse" for c in cards),
                  **battle(row["actions"], entities))
    return result


def stats(rows):
    n = len(rows)
    wins = sum(r["won"] for r in rows)
    return dict(n=n, wins=wins, losses=n-wins, win_rate=wins/n if n else None)


def band(powers):
    return "0-2" if powers <= 2 else "3-4" if powers <= 4 else "5+"


def describe(rows):
    if not rows:
        return dict(n=0)
    metrics = ("hp", "max_hp", "gold", "potions", "relics", "cards", "upgraded", "basic", "rare",
               "powers", "attacks", "skills", "curses", "turns", "played", "used", "first_turn_pots",
               "first_turn_powers", "last_pots", "could_use")
    return dict(**stats(rows), means={k: fmean(r[k] for r in rows) for k in metrics},
                empty_last=sum(r["last_pots"] == 0 for r in rows))


def report_arm(rows):
    bosses = [r for r in rows if r["reached"]]
    rich = [r for r in bosses if r["gold"] >= 300]
    visits = [r for r in bosses if r["last_gold"] is not None]
    by_boss = {}
    for b, group in split(bosses, "boss").items():
        by_boss[b] = dict(total=describe(group), wins=describe([r for r in group if r["won"]]),
                          losses=describe([r for r in group if not r["won"]]),
                          power_bands={k: stats([r for r in group if band(r["powers"]) == k])
                                       for k in ("0-2", "3-4", "5+")})
    return dict(entrants=stats(rows), reached=describe(bosses), by_boss=by_boss,
                economy=dict(mean_entry=fmean(r["entry_gold"] for r in bosses),
                             mean_exit=fmean(r["last_gold"] for r in visits),
                             after_exit=fmean(r["gold"]-r["last_gold"] for r in visits),
                             median=median(r["gold"] for r in bosses), rich=stats(rich),
                             rich_groups={k: stats(g) for k, g in split(rich, "exit_group").items()},
                             rich_skip=sum(r["bypass_rich"] for r in rich),
                             no_shop=sum(not r["shops"] for r in bosses),
                             no_shop_rich_skip=sum(not r["shops"] and r["bypass_rich"] for r in rich),
                             no_shop_rich_option=sum(not r["shops"] and r["bypass"] for r in rich),
                             undeployed=sum(r["left_buyable"] for r in bosses),
                             over_500=sum(r["gold"] >= 500 for r in bosses),
                             over_1000=sum(r["gold"] >= 1000 for r in bosses)))


def paired_boss(arms):
    a, b = [{r["seed"]: r for r in arms[k] if r["reached"]} for k in confirm.ARMS]
    groups = defaultdict(list)
    for seed in sorted(a.keys() & b.keys()):
        if a[seed]["boss"] != b[seed]["boss"]:
            raise ValueError("Different bosses for the same seed")
        groups[a[seed]["boss"]].append(b[seed]["won"] - a[seed]["won"])
    return {k: dict(net=sum(d), **confirm.pilot.paired.effect(d, len(d))) for k, d in groups.items()}


def design(row, metrics):
    # The diagnostic classifier receives information available before the first play.
    boss = metrics["boss"]
    base = Counter({boss: 1.0})
    for k, scale in (("hp", 20), ("max_hp", 20), ("gold", 300), ("potions", 1), ("relics", 4)):
        base[k] = metrics[k]/scale
    for i, f in row["deck"]["relics"]:
        if not (f[2] or f[4]):
            base[vocab()[i]] += 1
    base.update(vocab()[i] for i in row["actions"][0]["potions"])
    cards = Counter()
    for i, level, *_ in row["deck"]["cards"]:
        cards[vocab()[i]] += 1
        if level:
            cards[vocab()[i]+"+"] += 1
    cards["size"] = metrics["cards"]/5
    cards["upgraded"] = metrics["upgraded"]/3
    interactions = Counter({boss + "/" + k: v for k, v in cards.items()})
    return base, cards, interactions


def auc(y, probability):
    pos = probability[y == 1, None]
    neg = probability[y == 0][None, :]
    return float(((pos > neg) + 0.5*(pos == neg)).mean())


def ridge(train, y, test):
    x, z = train-train.mean(0), test-train.mean(0)
    w = torch.zeros(x.size(1), dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x@w+b, y, reduction="sum") + 5*w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return torch.sigmoid(z@w+b).detach().numpy()


def predict(rows, metrics):
    # One row per G2 seed. Compare nested feature sets on identical out-of-fold games.
    pairs = [(r, m) for r, m in zip(rows, metrics, strict=True) if m["reached"]]
    features = [design(*pair) for pair in pairs]
    fold = np.array([int(sha256(m["seed"].encode()).hexdigest(), 16) % 5 for _, m in pairs])
    y = np.array([1-m["won"] for _, m in pairs], dtype=np.float64)
    results = {}
    for n, name in enumerate(("resources", "deck", "boss_interactions"), 1):
        combined = [sum(fields[:n], Counter()) for fields in features]
        keys = sorted({k for f in combined for k in f})
        x = torch.tensor([[f[k] for k in keys] for f in combined], dtype=torch.float64)
        p = np.empty_like(y)
        for i in range(5):
            p[fold == i] = ridge(x[fold != i], torch.from_numpy(y[fold != i]), x[fold == i])
        by_boss = {}
        for b in sorted({m["boss"] for _, m in pairs}):
            idx = np.array([m["boss"] == b for _, m in pairs])
            by_boss[b] = auc(y[idx], p[idx])
        results[name] = dict(auc=auc(y, p), brier=float(np.mean((y-p)**2)), by_boss=by_boss)
    return results


def trial_report(trial, original, entities):
    folder = opening.OUT if trial == "opening" else ROOT / trial
    summary = arch.read(folder / "summary.json")
    manifest = arch.read(folder / "manifest.json")
    if (manifest["script"] != arch.digest(Path(trials.__file__)) or summary["status"] != "complete"
            or (trial == "boss" and arch.read(folder / "audit.json")["status"] != "passed")):
        raise ValueError("Trial script or audit mismatch")
    if trial == "opening" and (manifest["driver"] != arch.digest(Path(opening.__file__))
                               or manifest["comparison"] != arch.digest(ROOT / "boss/summary.json")):
        raise ValueError("Opening trial mismatch")
    records = []
    for key, checksum in sorted(summary["hashes"].items()):
        if arch.digest(folder / key) != checksum:
            raise ValueError("Changed trial batch")
        batch = arch.read(folder / key)
        if trial == "opening":
            for r, ref in zip(batch, arch.read(ROOT / "boss" / key), strict=True):
                if r["anchor"] != ref["anchor"] or opening.first_turn(r) != opening.first_turn(ref):
                    raise ValueError("Different first turn")
        records.extend(batch)
    if summary["total"] != trials.effect(records):
        raise ValueError("Trial outcome mismatch")
    comparison = []
    for ref, row in zip(trials.subset(original, trial), records, strict=True):
        if (ref["run"] != row["reference"] or row["reference"]["seed"] != row["run"]["seed"]
                or vocab()[ref["boss"]] != row["boss"] or len(row["anchor"]) != 64):
            raise ValueError("Trial selection changed")
        out = dict(seed=row["run"]["seed"], trial=trial, boss=row["boss"],
                   original=row["reference"]["outcome"], variant=row["run"]["outcome"],
                   prefix=row["prefix"], anchor=row["anchor"])
        if trial == "shop":
            out.update(item=row["item"], price=row["price"], gold=row["gold"], after=row.get("after"))
        else:
            out["powers"] = sum(entities[i]["type"] == "Power" for i, *_ in ref["deck"]["cards"])
            for tag, actions in (("g2", ref["actions"]), ("variant", row["actions"])):
                if actions:
                    out.update({tag+"_"+k: v for k, v in battle(actions, entities).items()})
        comparison.append(out)
    result = dict(total=summary["total"], bosses=summary["bosses"])
    if trial == "shop":
        result["charged"] = sum(r.get("after", r["gold"]) < r["gold"] for r in records)
        result["mean_immediate_spend"] = fmean(r["gold"]-r["after"] for r in records if "after" in r)
        result["large_balance"] = trials.effect([r for r in records if r["gold"] >= 300])
        for category in ("RELIC", "POTION", "RELIC.FAKE_"):
            result[category] = trials.effect([r for r in records if r["item"].startswith(category)])
        result["other_relics"] = trials.effect([r for r in records if r["item"].startswith("RELIC.")
                                               and not r["item"].startswith("RELIC.FAKE_")])
    else:
        for b, group in split(comparison, "boss").items():
            valid = [r for r in group if r["variant"] in arch.NORMAL]
            keys = [k for k in valid[0] if k.startswith(("g2_", "variant_"))]
            result["bosses"][b]["means"] = {k: fmean(r[k] for r in valid) for k in keys}
            result["bosses"][b]["power_bands"] = {
                k: trials.effect([r for r, m in zip(records, comparison) if m["boss"] == b and band(m["powers"]) == k])
                for k in ("0-2", "3-4", "5+")}
    return result, comparison


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def deck_names(row):
    return " | ".join(vocab()[i].split(".")[-1] + (f"+{lv}" if lv else "")
                      for i, lv, *_ in row["deck"]["cards"])


def main():
    torch.set_num_threads(2)
    plan = arch.read(confirm.ROOT / "summary.json")["plan"]
    entities = resources.catalog()
    data = {arm: trials.verified(arm, plan) for arm in confirm.ARMS}
    arms = {arm: [flatten(r, entities) for r in rows] for arm, rows in data.items()}
    report = dict(status="complete", analysis=arch.digest(Path(__file__)), catalog=resources.CATALOG_SHA,
                  arms={arm: report_arm(rows) for arm, rows in arms.items()}, paired=paired_boss(arms),
                  prediction=predict(data["G2"], arms["G2"]), files={})
    entrants = [dict(arm=arm, **m, deck=deck_names(r) if m["reached"] else "")
                for arm in arms for r, m in zip(data[arm], arms[arm], strict=True)]
    comparisons = []
    for trial in (*trials.TRIALS, "opening"):
        report[trial], rows = trial_report(trial, data["G2"], entities)
        comparisons.extend(rows)
    by_trial = split(comparisons, "trial")
    later = []
    for x, y in zip(by_trial["opening"], by_trial["boss"], strict=True):
        if x["seed"] != y["seed"] or x["anchor"] != y["anchor"]:
            raise ValueError("Unmatched teacher comparison")
        if x["variant"] in arch.NORMAL and y["variant"] in arch.NORMAL:
            later.append(int(y["variant"] == "won") - int(x["variant"] == "won"))
    report["full_minus_opening"] = confirm.pilot.paired.effect(later, len(by_trial["boss"]))
    for name, rows in (("entrants.csv", entrants), ("trials.csv", comparisons)):
        atomic_write(ROOT / name, lambda path: write_table(path, rows))
        report["files"][name] = arch.digest(ROOT / name)
    arch.write_json(ROOT / "summary.json", report)
    print(ROOT, len(entrants), len(comparisons))


if __name__ == "__main__":
    main()
