"""Verify the three-arm trial, report paired whole-run effects and combat diagnostics."""

from argparse import ArgumentParser
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scripts import local_elite_cards as trial
from scripts.collect_local_boss import VOCAB
from scripts.local_elite_cards import ARMS, PARTS, ROOT, SEEDS, WIDTH, arch, frozen, prior
from scripts.train_alphadefect_ppo import atomic_write


def first_elite(a, b):
    """The intervention has not yet acted when this first fight begins."""
    x, y = [next((f for f in g["fights"] if f["room"] == 2 and f["act"] <= 2), None)
            for g in (a, b)]
    if x is None and y is None:
        return dict(first_elite_act=None, Base_first_loss=None, Elite_first_loss=None)
    if not x or not y or dict(x, exit_hp=None) != dict(y, exit_hp=None):
        raise ValueError("First elite entry mismatch")
    return dict(first_elite_act=x["act"], Base_first_loss=x["hp"]-x["exit_hp"],
                Elite_first_loss=y["hp"]-y["exit_hp"])


def first_card_change(a, b):
    step = next((i for i, (x, y) in enumerate(zip(a["tape"], b["tape"])) if x != y), None)
    if step is None:
        return None
    choices = {7: "pick", 8: "alternative"}
    return "_to_".join(choices[next(t["action_kind"] for t in g["targets"] if t["step"] == step)]
                        for g in (a, b))


def flatten(batch, basics):
    rows = []
    for games in zip(*(batch[k] for k in ARMS), strict=True):
        row = dict(seed=games[0]["run"]["seed"], valid=all(g["run"]["outcome"] in arch.NORMAL for g in games))
        row.update(first_elite(games[0], games[1]) if row["valid"] else
                   dict(first_elite_act=None, Base_first_loss=None, Elite_first_loss=None))
        row["card_change"] = first_card_change(games[0], games[2]) if row["valid"] else None
        for k, g in zip(ARMS, games, strict=True):
            run, fs = g["run"], g["fights"]
            row[k] = run["outcome"]
            row[k+"_reason"] = run["reason"]
            row[k+"_act"] = run["act"]+1
            row[k+"_floor"] = run["floor"]
            row[k+"_room"] = g["last_room"]
            row[k+"_changed"] = games[0]["tape"] != g["tape"]
            row[k+"_teacher"] = len(g["teacher_steps"])
            choices = [t for t in g["targets"] if t["arm"] == "Cards"]
            row[k+"_cards"] = len(choices)
            row[k+"_picks"] = sum(t["action_kind"] == 7 for t in choices)
            for act in (1, 2):
                elites = [f for f in fs if f["room"] == 2 and f["act"] == act]
                if row["valid"] and any("exit_hp" not in f for f in elites):
                    raise ValueError("Unclosed elite fight")
                row[f"{k}_elite{act}"] = len(elites)
                row[f"{k}_hp_loss{act}"] = sum(f["hp"]-f["exit_hp"] for f in elites if "exit_hp" in f)
            boss = next((f for f in fs if f["room"] == 3 and f["act"] == 1), None)
            if row["valid"] and bool(boss) != bool(g["entries"][0]):
                raise ValueError("First boss entry mismatch")
            for key in ("hp", "potions", "size"):
                row[k+"_boss1_"+key] = boss[key] if boss else None
            complete = boss and boss["size"] and boss["size"] == len(boss["prior_deck"])
            row[k+"_basic_fraction"] = (sum(c in basics for c in boss["prior_deck"])/boss["size"]
                                        if complete else None)
            row[k+"_final"] = bool(g["entries"][2])
        rows.append(row)
    return rows


def compare(rows, a, b, stage=None):
    common = [r for r in rows if r["valid"]]
    def values(k):
        return [int(r[k+"_act"] >= stage if stage else r[k] == "won") for r in common]
    x, y = values(a), values(b)
    effect = prior.pilot.stats.effect([j-i for i, j in zip(x, y)], len(rows))
    return dict(effect, control=sum(x), treatment=sum(y))


def holm(full):
    order = sorted(("Elite", "Cards"), key=lambda k: full[k]["exact_p_two_sided"])
    p = 0
    for i, k in enumerate(order):
        p = max(p, min(1., (2-i)*full[k]["exact_p_two_sided"]))
        full[k]["holm_p"] = p


def boss_summary(rows, k):
    entries = [r for r in rows if r[k+"_boss1_hp"] is not None]
    def avg(name):
        data = [r[k+"_"+name] for r in entries if r[k+"_"+name] is not None]
        return mean(data) if data else None
    return dict(entries=len(entries), hp=avg("boss1_hp"), potions=avg("boss1_potions"),
                size=avg("boss1_size"), basic_fraction=avg("basic_fraction"),
                missing_decks=sum(r[k+"_basic_fraction"] is None for r in entries),
                advanced=sum(r[k+"_act"] >= 2 for r in entries))


def describe(rows, k):
    def total(name):
        return sum(r[k+"_"+name] for r in rows)
    def elite(act):
        fights = total(f"elite{act}")
        loss = total(f"hp_loss{act}")
        deaths = sum(r[k] == "lost" and r[k+"_room"] == 2 and r[k+"_act"] == act for r in rows)
        return dict(fights=fights, deaths=deaths, net_hp_loss=loss, per_fight=loss/fights if fights else None)
    return dict(won=sum(r[k] == "won" for r in rows), act2=sum(r[k+"_act"] >= 2 for r in rows),
                act3=sum(r[k+"_act"] >= 3 for r in rows), final=total("final"), changed=total("changed"),
                teacher_steps=total("teacher"), touched=sum(bool(r[k+"_teacher"]) for r in rows),
                choices=total("cards"), picks=total("picks"), boss1=boss_summary(rows, k),
                elite1=elite(1), elite2=elite(2))


def summarize(rows):
    valid = [r for r in rows if r["valid"]]
    if not valid:
        raise ValueError("No complete triples")
    matched = [r for r in valid if all(r[k+"_boss1_hp"] is not None for k in ARMS)]
    fights = [r for r in valid if r["first_elite_act"]]
    saved = [r["Base_first_loss"]-r["Elite_first_loss"] for r in fights]
    first = dict(n=len(fights))
    if saved:
        first.update(base=mean(r["Base_first_loss"] for r in fights),
                     elite=mean(r["Elite_first_loss"] for r in fights), saved=mean(saved))
    if len(saved) > 1:
        half = 1.96*stdev(saved)/sqrt(len(saved))
        first["approx_95ci_hp"] = [mean(saved)-half, mean(saved)+half]
    full = {k: compare(rows, "Base", k) for k in ARMS[1:]}
    holm(full)
    return dict(complete=len(valid), excluded=[r for r in rows if not r["valid"]],
                outcomes={k: dict(Counter(r[k] for r in rows)) for k in ARMS},
                full=full, elite_vs_cards=compare(rows, "Cards", "Elite"),
                act2={k: compare(rows, "Base", k, 2) for k in ARMS[1:]},
                act3={k: compare(rows, "Base", k, 3) for k in ARMS[1:]},
                metrics={k: describe(valid, k) for k in ARMS},
                first_elite=first, first_card_change=dict(Counter(r["card_change"] or "same" for r in valid)),
                common_boss1={k: boss_summary(matched, k) for k in ARMS},
                quarters=[{k: compare(rows[i:i+512], "Base", k) for k in ARMS[1:]}
                          for i in range(0, len(rows), 512)])


def repeat(args, models, plan):
    """Cross-check the original frozen runner and repeat both teacher arms with reordered lanes."""
    width = WIDTH//2
    args.out = ROOT/"repeat"
    changes, unknown = [], []
    with trial.source.running(args.out):
        trial.base.bind(args.out, dict(plan, width=width, summary=arch.digest(ROOT/"summary.json")))
        teacher = arch.Teacher(args)
        with arch.Engines(args, "repeat", width) as engines:
            for i, (part, seeds) in enumerate(PARTS.items()):
                block = seeds[:width][::-1]
                reference = arch.read(ROOT/part/"000000.json")
                fresh = {"Base": prior.pilot.play(engines, block, *models)}
                for k in ARMS[1:]:
                    fresh[k] = trial.play(engines, block, models, k, teacher)
                for k in ARMS:
                    for seed, a, b in zip(block, reference[k][:width][::-1], fresh[k], strict=True):
                        if a["run"]["seed"] != seed or b["run"]["seed"] != seed:
                            raise ValueError("Wrong repeat seed")
                        keys = ("tape", "entries", "run") if k == "Base" else a.keys()
                        diff = [key for key in keys if a[key] != b[key]]
                        if diff:
                            changes.append(dict(seed=seed, arm=k, keys=diff,
                                                outcome_changed=a["run"]["outcome"] != b["run"]["outcome"]))
                        if b["run"]["outcome"] not in arch.NORMAL:
                            unknown.append(dict(seed=seed, arm=k))
                arch.write_json(args.out/(part+".json"), fresh)
                arch.progress(args, "repeat", width*(i+1), width*len(PARTS))
        count = width*len(PARTS)
        report = dict(status="complete", games=count*len(ARMS), changes=changes, unknown=unknown)
        arch.write_json(args.out/"summary.json", report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=count, planned=count))
        print(report)


def main(check=False):
    args, models, plan = trial.prepare()
    vocab = VOCAB.read_text(encoding="utf-8").splitlines()
    basics = [vocab.index("CARD."+name+"_IRONCLAD") for name in ("STRIKE", "DEFEND")]
    rows, archives = [], {}
    for part, seeds in PARTS.items():
        folder = ROOT/part
        if arch.read(folder/"manifest.json") != dict(plan, part=part):
            raise ValueError("Changed trial manifest")
        audit = arch.read(folder/"audit.json")
        if audit["status"] != "passed" or not audit["checks"] or not all(c["passed"] for c in audit["checks"]):
            raise ValueError("Unverified teacher inputs")
        hashes = {}
        for i in range(0, len(seeds), WIDTH):
            path = folder/f"{i:06d}.json"
            batch = arch.read(path)
            trial.validate(batch, seeds[i:i+WIDTH])
            rows.extend(flatten(batch, basics))
            hashes[path.name] = arch.digest(path)
        if arch.read(folder/"summary.json") != dict(status="complete", hashes=hashes, audit=arch.digest(folder/"audit.json")):
            raise ValueError("Changed trajectory archive")
        archives[part] = arch.digest(folder/"summary.json")
    if [r["seed"] for r in rows] != SEEDS:
        raise ValueError("Unexpected trial ordering")
    result = summarize(rows)
    with arch.run_lock(ROOT):
        csv, dest = ROOT/"triples.csv", ROOT/"summary.json"
        atomic_write(csv, lambda path: frozen.pilot.write_pairs(path, rows))
        report = dict(status="complete", plan=plan, archives=archives, triples=arch.digest(csv),
                      analyzer=arch.digest(Path(__file__)), vocab=arch.digest(VOCAB), **result)
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed final result")
        arch.write_json(dest, report)
    print(result["full"])
    if check:
        repeat(args, models, plan)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Repeat the first 16 triples of each part")
    main(parser.parse_args().repeat)
