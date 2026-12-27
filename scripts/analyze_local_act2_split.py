"""Validate matched prefixes, then compare the four frozen second-act policies."""

from collections import Counter, defaultdict
from pathlib import Path

from scripts import eval_local_act2_split as study
from scripts import study_entity_ar19_paired as paired
from scripts.study_entity_followup import canonical_hash


arch, root = study.arch, study.ROOT
G, C, N, B = study.ARMS
PAIRS = [(C, N), (C, G), (N, G), (B, G), (B, N), (B, C)]


def check_trace(record, arm):
    row, t = record["row"], record["trace"]
    if row["start_source_seed"] is not None:
        raise ValueError("Unexpected start snapshot")
    if row["outcome"] in arch.NORMAL:
        if not 0 < t["steps"] <= row["decisions"] or (row["act"] >= 1) != bool(t["entry"]):
            raise ValueError("Incomplete prefix")
    if t["first"] != next(iter(t["events"]), None):
        raise ValueError("Wrong first change")
    if t["first"] and t["first"]["step"] != t["steps"]-1:
        raise ValueError("Incorrect intervention step")
    if (Counter(e["kind"] for e in t["events"]) != t["changes"]
            or any(e["g2"] == e["act2"] for e in t["events"])
            or any(count > t["eligible"].get(key, 0) for key, count in t["changes"].items())):
        raise ValueError("Invalid change counters")
    for key in t["eligible"]:
        category = key.split("/")[0]
        if category not in (C, N) or arm not in (category, B):
            raise ValueError("Out of scope intervention")
    if arm == G and len(t["checkpoints"]) != t["steps"]:
        raise ValueError("Missing G2 prefix hashes")


def issue(baseline, candidate):
    if baseline["row"]["outcome"] not in arch.NORMAL or candidate["row"]["outcome"] not in arch.NORMAL:
        return "unknown_terminal"
    a, b = baseline["trace"], candidate["trace"]
    if a["entry"] != b["entry"]:
        return "entry"
    n = b["steps"]
    if not 0 < n <= len(a["checkpoints"]) or a["checkpoints"][n-1] != b["prefix"]:
        return "prefix"
    if b["first"] is None and baseline["row"] != candidate["row"]:
        return "terminal_without_intervention"
    return None


def read_group(group):
    folder = root / group
    plan = arch.read(folder / "manifest.json")
    if (plan.pop("group") != group or plan["evaluator"] != arch.digest(Path(study.__file__))
            or plan["groups"] != canonical_hash(study.GROUPS) or plan["specialist"] != study.SHA
            or plan["g2_sha256"] != study.base.G2_SHA):
        raise ValueError("Unexpected experiment provenance")
    files = {}
    results = {}
    seeds = study.GROUPS[group]
    for arm in study.ARMS:
        results[arm] = {}
        for offset in range(0, len(seeds), study.ENVS):
            key = f"{arm}/{offset:06d}.json"
            rows = arch.read(folder / key)["runs"]
            study.check_batch(rows, seeds[offset:offset+study.ENVS])
            files[key] = arch.digest(folder / key)
            for record in rows:
                check_trace(record, arm)
                results[arm][record["row"]["seed"]] = record
    if arch.read(folder / "summary.json") != dict(status="complete", hashes=files):
        raise ValueError("Changed evaluation records")
    return plan, results


def original_matches(records):
    counts = {}
    for arm, name in ((G, "G2"), (B, "Act2")):
        folder = study.pilot.ROOT / name
        archive = [r for offset in range(0, len(study.pilot.HOLDOUT), study.ENVS)
                   for r in arch.read(folder / f"eval-{name}/{offset:06d}.json")["runs"]]
        if (canonical_hash(archive) != arch.read(folder / "summary.json")["rows_sha256"]
                or [r["seed"] for r in archive] != study.pilot.HOLDOUT):
            raise ValueError("Original pilot records changed")
        mismatch = [r["seed"] for r in archive if r != records[arm][r["seed"]]["row"]]
        counts[arm] = dict(matched=len(archive)-len(mismatch), mismatches=mismatch)
    return counts


def sensitivity(data, samples):
    """Same-seed estimates without conditioning on identical public prefixes."""
    results = {}
    for a, b in PAIRS:
        rows = [(data[a][s]["row"], data[b][s]["row"]) for s in samples]
        normal = [(x, y) for x, y in rows if x["outcome"] in arch.NORMAL and y["outcome"] in arch.NORMAL]
        results[f"{a}_minus_{b}"] = {
            name: paired.effect([int(test(x))-int(test(y)) for x, y in normal], len(samples))
            for name, test in (("wins", lambda r: r["outcome"] == "won"),
                               ("act3", lambda r: r["act"] >= 2))}
    return results


def summarize(data):
    seeds = list(data[G])
    if any(list(group) != seeds for group in data.values()):
        raise ValueError("Mismatched cohorts")
    errors, stats, coverage = {}, {}, {}
    for arm, records in data.items():
        errors[arm] = {s: why for s in seeds if (why := issue(data[G][s], records[s]))}
        outcomes = Counter(x["row"]["outcome"] for x in records.values())
        rows = [r["row"] for r in records.values() if r["row"]["outcome"] in arch.NORMAL]
        stats[arm] = dict(outcomes=dict(outcomes), complete=len(rows), unknown=len(seeds)-len(rows),
                          wins=outcomes["won"], win_rate_pp=100*outcomes["won"]/len(rows) if rows else None,
                          act2=sum(r["act"] >= 1 for r in rows), act3=sum(r["act"] >= 2 for r in rows))
        good = [v["trace"] for s, v in records.items() if s not in errors[arm]]
        details = {}
        for field in ("eligible", "changes"):
            counts = Counter()
            for t in good:
                counts.update(t[field])
            details[field] = dict(counts)
        coverage[arm] = dict(changed_seeds=sum(bool(t["first"]) for t in good), **details)

    def score(arm, s, metric):
        r = data[arm][s]["row"]
        return int(r["outcome"] == "won" if metric == "wins" else r["act"] >= 2)

    comparisons, breakdown = {}, {}
    for a, b in PAIRS:
        ok = [s for s in seeds if s not in errors[a] and s not in errors[b]]
        row = {}
        for metric in ("wins", "act3"):
            row[metric] = paired.effect([score(a, s, metric)-score(b, s, metric) for s in ok], len(seeds))
        comparisons[f"{a}_minus_{b}"] = row
        if b == G:
            # Descriptive only. Later actions can change after this first disagreement.
            by_kind = defaultdict(list)
            for s in ok:
                first = data[a][s]["trace"]["first"]
                if first:
                    by_kind[first["kind"]].append(s)
            breakdown[a] = {}
            for kind, group in by_kind.items():
                detail = dict(seeds=len(group))
                for metric in ("wins", "act3"):
                    diffs = [score(a, s, metric)-score(G, s, metric) for s in group]
                    detail[metric] = dict(gained=diffs.count(1), lost=diffs.count(-1), net=sum(diffs))
                breakdown[a][kind] = detail
    common = [s for s in seeds if all(s not in errors[a] for a in study.ARMS)]
    interaction = {}
    for metric in ("wins", "act3"):
        values = [score(B, s, metric)-score(C, s, metric)-score(N, s, metric)+score(G, s, metric)
                  for s in common]
        interaction[metric] = paired.effect(values, len(seeds), interaction=True)
    return dict(planned=len(seeds), common=len(common), evaluation=stats, excluded=errors, coverage=coverage,
                comparisons=comparisons, interaction=interaction, first_change=breakdown,
                all_normal=sensitivity(data, seeds), same_four=sensitivity(data, common))


def main():
    if (arch.digest(study.base.G2) != study.base.G2_SHA
            or arch.digest(study.pilot.ROOT / "Act2/Act2.pt") != study.SHA):
        raise ValueError("Weights changed")
    plan, previous = read_group("previous")
    old = summarize(previous)
    old["archive"] = original_matches(previous)
    del previous
    fresh = {arm: {} for arm in study.ARMS}
    for name in ("new0", "new1"):
        config, group = read_group(name)
        if config != plan:
            raise ValueError("Evaluation plan mismatch")
        for arm in study.ARMS:
            fresh[arm].update(group[arm])
    if list(fresh[G]) != study.NEW:
        raise ValueError("Incomplete independent holdout")
    result = dict(status="complete", plan=plan, analysis=arch.digest(Path(__file__)),
                  paired_code=arch.digest(Path(paired.__file__)), previous=old, fresh=summarize(fresh))
    with arch.run_lock(root):
        arch.write_json(root / "summary.json", result)
    for name in ("previous", "fresh"):
        print(name, result[name]["evaluation"], result[name]["comparisons"]["Combat_minus_Noncombat"]["wins"])


if __name__ == "__main__":
    main()
