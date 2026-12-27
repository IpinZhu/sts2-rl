"""Evaluate the frozen G2 prefix and a distilled final boss policy on new games."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

from scripts import train_local_boss_distill as training
from scripts.collect_local_boss_distill import ROOT, WIDTH, TEST, arch, base, handoff, prior, source
from scripts.train_alphadefect_ppo import atomic_write


OUT = ROOT / "evaluation"


def compare_batch(engines, block, g2, boss):
    # The two controllers are identical until the final fight. Replay the prefix
    # twice, including a G2 control in the new batch layout to detect divergence.
    control, _ = training.data.branch(engines, block, g2, specialist=g2)
    candidate, _ = training.data.branch(engines, block, g2, specialist=boss)
    result = []
    for ref, a, b in zip(block, control, candidate, strict=True):
        if a["run"] != ref["run"] or not a["matched"] or a["choices"] != ref["choices"]:
            raise ValueError(f"Unstable G2 replay {ref['run']['seed']}")
        if b["run"]["seed"] != ref["run"]["seed"]:
            raise ValueError("Wrong intervention seed")
        changed = a["choices"] != b["choices"]
        if (not changed and b["run"]["outcome"] in arch.NORMAL
                and (a["suffix"] != b["suffix"] or a["run"] != b["run"])):
            raise ValueError("Changed trajectory without action changes")
        result.append(dict(seed=ref["run"]["seed"], anchor=ref["anchor"], control=a,
                           candidate=b, changed=changed))
    return result


def merge(references, interventions):
    paired = {r["seed"]: r for r in interventions}
    expected = {r["run"]["seed"] for r in references if r["anchor"] and r["run"]["outcome"] in arch.NORMAL}
    if len(paired) != len(interventions) or set(paired) != expected:
        raise ValueError("Missing or duplicate final fight")
    rows = []
    for ref in references:
        run = ref["run"]
        seed, a = run["seed"], run["outcome"]
        if a == "won" and not ref["anchor"]:
            raise ValueError("Missing boss entry")
        p = paired.get(seed)
        if p is not None:
            if (p["anchor"] != ref["anchor"] or p["control"]["run"] != run or not p["control"]["matched"]
                    or p["candidate"]["run"]["seed"] != seed):
                raise ValueError("Mismatched intervention")
            b = p["candidate"]["run"]["outcome"]
            if b in arch.NORMAL and not p["candidate"]["matched"]:
                raise ValueError("Missing entry match")
        else:
            # A confirmed pre-boss death has the same outcome under both policies.
            b = a if a in arch.NORMAL or not ref["anchor"] else "not_evaluated"
        rows.append(dict(seed=seed, boss=handoff.vocab()[ref["boss"]] if ref["anchor"] else "",
                         G2=a, Boss=b, changed=bool(p and p["changed"]),
                         delta=int(b == "won")-int(a == "won") if a in arch.NORMAL and b in arch.NORMAL else None))
    return rows


def effect(rows):
    valid = [r for r in rows if r["delta"] is not None]
    return dict(**prior.pilot.paired.effect([r["delta"] for r in valid], len(rows)),
                G2=sum(r["G2"] == "won" for r in valid), Boss=sum(r["Boss"] == "won" for r in valid),
                changed=sum(r["changed"] for r in valid))


def summarize(rows):
    fights = [r for r in rows if r["boss"]]
    groups = defaultdict(list)
    for r in fights:
        groups[r["boss"]].append(r)
    return dict(full=effect(rows), final_fights=effect(fights),
                by_boss={k: effect(group) for k, group in groups.items()},
                excluded={r["seed"]: [r["G2"], r["Boss"]] for r in rows if r["delta"] is None},
                outcomes={k: dict(Counter(r[k] for r in rows)) for k in ("G2", "Boss")})


def write_pairs(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args, g2, _, plan = training.data.prepare()
    boss, fit = training.load(plan)
    boss = boss.to(args.student_device)
    args.out = OUT
    with source.running(OUT):
        base.bind(OUT, dict(plan, evaluation=arch.digest(Path(__file__)), weights=fit["checkpoint_sha256"],
                            reference=arch.digest(ROOT / "reference/summary.json"),
                            statistics=arch.digest(Path(prior.pilot.paired.__file__))))
        refs = [r for batch in training.verified_batches("reference", plan) for r in batch["rows"]]
        if [r["run"]["seed"] for r in refs] != TEST:
            raise ValueError("Invalid evaluation schedule")
        cases = [r for r in refs if r["anchor"] and r["run"]["outcome"] in arch.NORMAL]
        treatments, hashes = [], {}
        arch.progress(args, "paired-boss", 0, len(cases))
        with arch.Engines(args, "paired", WIDTH) as engines:
            for j in range(0, len(cases), WIDTH):
                block = cases[j:j+WIDTH]
                path = OUT / f"{j:06d}.json"
                if not path.exists():
                    arch.write_json(path, compare_batch(engines, block, g2, boss))
                treatments.extend(arch.read(path))
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired-boss", len(treatments), len(cases))
                print("paired bosses", len(treatments), "/", len(cases), flush=True)
        rows = merge(refs, treatments)
        atomic_write(ROOT / "pairs.csv", lambda p: write_pairs(p, rows))
        result = dict(status="complete", plan=plan, training=fit, **summarize(rows), hashes=hashes,
                      pairs=arch.digest(ROOT / "pairs.csv"))
        dest = ROOT / "summary.json"
        if dest.exists() and arch.read(dest) != result:
            raise ValueError("Evaluation archive changed")
        arch.write_json(dest, result)
        arch.write_json(OUT / "progress.json", dict(status="complete", completed=len(cases), planned=len(cases)))
        print(result["full"], result["final_fights"])


if __name__ == "__main__":
    main()
