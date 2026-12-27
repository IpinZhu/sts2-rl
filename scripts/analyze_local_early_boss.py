"""Verify the four-arm early-boss archives and estimate paired whole-run effects."""

from collections import Counter, defaultdict
from pathlib import Path

from scripts import local_early_boss as trial
from scripts.local_early_boss import ARMS, PARTS, ROOT, SEEDS, WIDTH, arch, base, data, frozen
from scripts.train_alphadefect_ppo import atomic_write


effect = data.prior.pilot.paired.effect


def flatten(batch):
    rows = []
    for group in zip(*(batch[k] for k in ARMS), strict=True):
        row = dict(seed=group[0]["run"]["seed"])
        for arm, item in zip(ARMS, group, strict=True):
            run = item["run"]
            row[arm] = run["outcome"]
            row[arm+"_reason"] = run["reason"]
            row[arm+"_act"] = run["act"]+1
            row[arm+"_floor"] = run["floor"]
            row[arm+"_teacher"] = len(item["teacher_steps"])
            for j, e in enumerate(item["entries"], 1):
                row[f"{arm}_boss{j}"] = e["encounter"] if e else ""
            if arm != "Base":
                parent, _ = trial.PARENTS[arm]
                row[arm+"_changed"] = item["tape"] != batch[parent][len(rows)]["tape"]
        rows.append(row)
    return rows


def archive(part, plan):
    folder = ROOT / part
    if arch.read(folder/"manifest.json") != dict(plan, part=part):
        raise ValueError("Wrong trial manifest")
    audit = arch.read(folder/"audit.json")
    if audit["status"] != "passed" or not audit["checks"] or not all(c["passed"] for c in audit["checks"]):
        raise ValueError("Missing teacher audit")
    hashes, rows = {}, []
    seeds = PARTS[part]
    for i in range(0, len(seeds), WIDTH):
        path = folder / f"{i:06d}.json"
        hashes[path.name] = arch.digest(path)
        batch = arch.read(path)
        trial.validate(batch, seeds[i:i+WIDTH])
        rows.extend(flatten(batch))
    report = dict(status="complete", hashes=hashes, audit=arch.digest(folder/"audit.json"))
    if arch.read(folder/"summary.json") != report:
        raise ValueError("Changed trial archive")
    return rows


def won(r, arm):
    return int(r[arm] == "won")


def compare(rows, control, treatment):
    valid = [r for r in rows if r[control] in arch.NORMAL and r[treatment] in arch.NORMAL]
    values = [won(r, treatment)-won(r, control) for r in valid]
    return dict(**effect(values, len(rows)), control=sum(won(r, control) for r in valid),
                treatment=sum(won(r, treatment) for r in valid))


def handoff(rows, arm):
    parent, act = trial.PARENTS[arm]
    key = f"{parent}_boss{act+1}"
    matched = [r for r in rows if r[key] and r[arm] in arch.NORMAL and r[parent] in arch.NORMAL]
    groups = defaultdict(list)
    for r in matched:
        groups[r[key]].append(r)

    def describe(group):
        keep = [r for r in group if min(r[parent+"_act"], r[arm+"_act"]) > act+1]
        rescued = [r for r in group if r[parent+"_act"] <= act+1 < r[arm+"_act"]]
        dropped = [r for r in group if r[arm+"_act"] <= act+1 < r[parent+"_act"]]
        return dict(n=len(group), changed=sum(r[arm+"_changed"] for r in group),
                    control_advanced=len(keep)+len(dropped), treatment_advanced=len(keep)+len(rescued),
                    rescued=len(rescued), dropped=len(dropped),
                    rescued_wins=sum(won(r, arm) for r in rescued),
                    dropped_wins=sum(won(r, parent) for r in dropped),
                    both_advanced=compare(keep, parent, arm), games=compare(group, parent, arm))

    return dict(parent=parent, total=describe(matched), encounters={k: describe(g) for k, g in groups.items()})


def summarize(rows):
    common = [r for r in rows if all(r[k] in arch.NORMAL for k in ARMS)]
    outcomes = {k: dict(Counter(r[k] for r in rows)) for k in ARMS}
    stages = {k: dict(entered_act2=sum(r[k+"_act"] >= 2 for r in common),
                      entered_act3=sum(r[k+"_act"] >= 3 for r in common),
                      final_boss=sum(bool(r[k+"_boss3"]) for r in common),
                      won=sum(won(r, k) for r in common)) for k in ARMS}
    comparisons = {k: compare(rows, "Base", k) for k in ARMS[1:]}
    comparisons.update(Both_vs_Act1=compare(rows, "Act1", "Both"),
                       Both_vs_Act2=compare(rows, "Act2", "Both"),
                       Act2_vs_Act1=compare(rows, "Act1", "Act2"))
    interaction = effect([won(r, "Both")-won(r, "Act1")-won(r, "Act2")+won(r, "Base")
                          for r in common], len(rows), interaction=True)
    return dict(outcomes=outcomes, common=len(common), stages=stages, comparisons=comparisons,
                interaction=interaction, handoff={k: handoff(rows, k) for k in ARMS[1:]},
                excluded=[r for r in rows if any(r[k] not in arch.NORMAL for k in ARMS)])


def main():
    args, _, _, plan = trial.prepare()
    rows = [r for part in PARTS for r in archive(part, plan)]
    if ([r["seed"] for r in rows] != SEEDS or arch.digest(base.G2) != plan["fallback"]
            or arch.digest(frozen.training.MODEL) != plan["final_boss"] or arch.digest(args.teacher) != plan["teacher"]):
        raise ValueError("Unexpected seeds or weights")
    archives = {k: arch.digest(ROOT/k/"summary.json") for k in PARTS}
    with arch.run_lock(ROOT):
        dest, csv = ROOT / "summary.json", ROOT / "pairs.csv"
        atomic_write(csv, lambda p: frozen.pilot.write_pairs(p, rows))
        report = dict(status="complete", plan=plan, archives=archives, pairs=arch.digest(csv),
                      analysis=arch.digest(Path(__file__)), **summarize(rows),
                      halves=[summarize(rows[i:i+1024])["comparisons"] for i in (0, 1024)])
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed summary")
        arch.write_json(dest, report)
        print(report["stages"])
        print(report["comparisons"])


if __name__ == "__main__":
    main()
