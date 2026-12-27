"""Compare deaths, advancement and public boss-entry resources on complete pairs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scripts.eval_local_elite import ARMS, ROOT, SCHEDULE, WIDTH, arch, pairs, partitions, summarize


def contrast(items):
    delta = [b-a for a, b in items]
    if not delta:
        return dict(n=0)
    result = dict(n=len(items), Base=mean(a for a, b in items), Elite=mean(b for a, b in items),
                  delta=mean(delta))
    if len(delta) > 1:
        half = 1.96*stdev(delta)/sqrt(len(delta))
        result["approx_95ci"] = [mean(delta)-half, mean(delta)+half]
    return result


def diagnose(records):
    resources = defaultdict(list)
    deaths = {arm: Counter() for arm in ARMS}
    stages = {act: defaultdict(Counter) for act in (2, 3)}
    n = 0
    for row, a, b in records:
        if not row["valid"]:
            continue
        n += 1
        for arm in ARMS:
            if row[arm] == "lost":
                room = ("outside", "normal", "elite", "boss")[row[arm+"_room"]]
                deaths[arm][f'{row[arm+"_act"]}_{room}'] += 1
        for act, groups in stages.items():
            key = "+".join(k for k in ARMS if row[k+"_act"] >= act) or "neither"
            groups[key].update(n=1, Base=int(row["Base"] == "won"), Elite=int(row["Elite"] == "won"))
        for act in (1, 2, 3):
            entries = [next((f for f in r["fights"] if f["act"] == act and f["room"] == 3), None)
                       for r in (a, b)]
            if all(entries):
                for key in ("hp", "max_hp", "potions", "size"):
                    resources[f"act{act}_{key}"].append(tuple(f[key] for f in entries))
    return dict(complete=n, deaths=deaths, stages={str(k): dict(v) for k, v in stages.items()},
                common_boss={k: contrast(v) for k, v in resources.items()})


def records(phase, summary):
    rows = []
    for part, seeds in partitions(phase).items():
        folder = ROOT/phase/part
        path = folder/"summary.json"
        if arch.digest(path) != summary["archives"][part]:
            raise ValueError("Changed partition")
        hashes = arch.read(path)["hashes"]
        for j in range(0, len(seeds), WIDTH):
            path = folder/f"{j:06d}.json"
            if arch.digest(path) != hashes[path.name]:
                raise ValueError("Changed archive")
            batch = arch.read(path)
            block = pairs(batch, seeds[j:j+WIDTH])
            rows.extend(block)
            yield from zip(block, batch["Base"], batch["Elite"], strict=True)
    if any(summary[k] != v for k, v in summarize(rows).items()):
        raise ValueError("Inconsistent paired summary")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SCHEDULE, default="pilot")
    phase = parser.parse_args().phase
    path = ROOT/phase/"summary.json"
    result = diagnose(records(phase, arch.read(path)))
    arch.write_json(path.with_name("diagnostics.json"), dict(result, source=arch.digest(path),
                                                              analyzer=arch.digest(Path(__file__))))
    print(phase, result["complete"], result["deaths"])
