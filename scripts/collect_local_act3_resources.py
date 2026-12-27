"""Replay confirmed Act 3 entrants, observing public resources without changing play."""

from argparse import ArgumentParser
from pathlib import Path

from scripts import confirm_local_combat as confirm
from scripts import stable_g2 as stable
from scripts.stable_g2 import arch, base, source


ROOT = base.local.RUNS / "local-g2-v115-act3-resources-v1"
REFERENCE = "be3bc68226284739897afc56e208ce0b5534897c81294e3dcf539de944ce3280"


def snapshot(obs):
    from sts2env.protocol import TokenKind, Zone

    arch.check_visible(obs)
    cards, relics, potions = [], [], []
    slots = size = None
    for (kind, item, zone, _, extra), f in zip(obs.tok_ints.tolist(), obs.tok_feats, strict=True):
        if kind == TokenKind.GLOBAL:
            slots, size = int(f[11]), int(f[12])
        elif kind == TokenKind.CARD and zone == Zone.DECK:
            cards.append([item, int(f[3]), extra, int(f[13])])
        elif kind == TokenKind.RELIC and zone == Zone.ALLY:
            relics.append([item, f.tolist()])
        elif kind == TokenKind.POTION and zone == Zone.ALLY:
            potions.append(item)
    if size != len(cards) or slots is None or slots < len(potions):
        raise ValueError("Incomplete public inventory")
    return dict(hp=obs.hp, max_hp=obs.max_hp, gold=obs.gold, floor=obs.floor,
                decision=obs.decision.name, slots=slots, cards=cards, potions=potions, relics=relics)


class Observer:
    """Read replies only. Retain the last pre-transition frame until the first Act 3 choice."""

    def __init__(self, engines, count):
        self.engines = engines
        self.previous = [None] * count
        self.records = [dict(fights=[]) for _ in range(count)]

    def replace(self, i):
        self.engines.replace(i)

    def call(self, commands):
        replies = self.engines.call(commands)
        for i, (obs, error) in replies.items():
            if error is not None or obs.done or obs.stuck:
                continue
            row = self.records[i]
            if obs.act == 1:
                self.previous[i] = obs
            elif obs.act == 2:
                if "entry" not in row:
                    row["before"] = snapshot(self.previous[i])
                    row["entry"] = snapshot(obs)
                    self.previous[i] = None
                fights = row["fights"]
                if obs.in_combat and (not fights or fights[-1]["floor"] != obs.floor):
                    fights.append(dict(floor=obs.floor, hp=obs.hp, max_hp=obs.max_hp, gold=obs.gold,
                                       room=int(obs.tok_feats[0, 14]),
                                       potions=int((obs.tok_ints[:, 0] == 6).sum())))
        return replies


def reference(name, plan):
    path = confirm.ROOT / "summary.json"
    if arch.digest(path) != REFERENCE:
        raise ValueError("Changed confirmation report")
    report = arch.read(path)
    folder = confirm.ROOT / name
    lo, hi = confirm.PARTS[name]
    if report["plan"] != plan or arch.read(folder / "manifest.json") != dict(plan, part=name, lo=lo, hi=hi):
        raise ValueError("Unexpected confirmation manifest")
    hashes, chosen = {}, {}
    for arm in confirm.ARMS:
        rows, files = confirm.read_arm(folder, name, arm)
        hashes.update(files)
        chosen[arm] = [(r, t) for r, t in rows if r["seed"] not in report["excluded"] and r["act"] == 2]
        # Compact similar-length games into batches. Every public frame and action
        # must still match the original run via the stored trajectory digest.
        chosen[arm].sort(key=lambda pair: pair[0]["decisions"])
    if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes):
        raise ValueError("Changed confirmation archive")
    return chosen


def manifest(name, plan):
    return dict(reference=REFERENCE, part=name, plan=plan, collector=arch.digest(Path(__file__)))


def batches(chosen):
    for offset in range(0, max(map(len, chosen.values())), confirm.WIDTH):
        for arm, rows in chosen.items():
            block = rows[offset:offset+confirm.WIDTH]
            if block:
                yield arm, f"{arm}/{offset:06d}.json", block


def validate(rows, block):
    for saved, (row, trace) in zip(rows, block, strict=True):
        if (saved["run"] != row or saved["trajectory"] != trace["trajectory"]
                or "entry" not in saved or "before" not in saved):
            raise ValueError(f"Unmatched run {row['seed']}")


def collect(name):
    args, g2, specialist, plan = confirm.prepare()
    args.out = ROOT / name
    chosen = reference(name, plan)
    total = sum(map(len, chosen.values()))
    with source.running(args.out):
        base.bind(args.out, manifest(name, plan))
        for arm in confirm.ARMS:
            (args.out / arm).mkdir(exist_ok=True)
        hashes, done, pending = {}, 0, []
        for arm, key, block in batches(chosen):
            path = args.out / key
            if path.exists():
                validate(arch.read(path), block)
                hashes[key] = arch.digest(path)
                done += len(block)
            else:
                pending.append((arm, key, block))
        if pending:
            arch.progress(args, "replay", done, total)
            with arch.Engines(args, "replay", confirm.WIDTH) as engines:
                for arm, key, block in pending:
                    observer = Observer(engines, len(block))
                    seeds = [r["seed"] for r, _ in block]
                    batch, _ = stable.play(observer, seeds, g2, specialist if arm == "Combat" else None,
                                           capture=arm == "G2")
                    if list(zip(batch["runs"], batch["traces"], strict=True)) != block:
                        raise ValueError(f"Replay divergence in {key}")
                    rows = [dict(state, run=r, trajectory=t["trajectory"])
                            for state, (r, t) in zip(observer.records, block, strict=True)]
                    validate(rows, block)
                    arch.write_json(args.out / key, rows)
                    hashes[key] = arch.digest(args.out / key)
                    done += len(block)
                    arch.progress(args, arm, done, total)
                    print(name, arm, done, "/", total, flush=True)
        summary = dict(status="complete", hashes=hashes)
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != summary:
            raise ValueError("Changed replay archive")
        arch.write_json(dest, summary)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=done, planned=total))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=confirm.PARTS, required=True)
    collect(parser.parse_args().part)
