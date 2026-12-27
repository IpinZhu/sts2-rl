"""Confirm the fixed Act 1 boss specialist on 4096 new paired openings."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from scripts import collect_local_act1_boss as study
from scripts import eval_local_act1_boss as pilot
from scripts.collect_local_act1_boss import WIDTH, arch, assert_disjoint, base, combat, data, early, frozen, source
from scripts.train_alphadefect_ppo import atomic_write


ROOT = base.local.RUNS / "local-g2-v115-act1-boss-confirm-v1"
ORIGINAL = study.ROOT/"summary.json"
PILOT_SHA = "eb87f042dc865ac6fe972d79fd657487e54b115b4891cddf161b1a335d7457c0"
MODEL_SHA = "dd825d4bc8194913d20946c26236edab3d3706cc9a72765372f82e714c1fe280"
SEEDS = [f"LZFC{i:06X}" for i in range(4096)]
PARTS = {"part0": SEEDS[:1376], "part1": SEEDS[1376:2752], "part2": SEEDS[2752:]}


def check_split(checkpoints, original):
    combat.confirm.check_split(checkpoints, original, SEEDS)
    assert_disjoint(SEEDS, study.TRAIN, study.VALID, study.TEST, study.confirmed.SEEDS,
                    study.study.TRAIN, study.study.VALID, study.study.TEST, early.SEEDS, study.study.previous.TEST, frozen.SEEDS,
                    data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS, combat.SEEDS, combat.TEST,
                    combat.confirm.SEEDS, combat.split.NEW, combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sum(PARTS.values(), []) != SEEDS or len(SEEDS) != 4096 or any(len(v) % WIDTH for v in PARTS.values()):
        raise ValueError("Incorrect confirmation split")


def prepare():
    if arch.digest(ORIGINAL) != PILOT_SHA:
        raise ValueError("Changed initial evaluation")
    args, g2, second, final, previous = study.prepare()
    first, fit = pilot.training.load(previous)
    report = arch.read(ORIGINAL)
    if (report["plan"] != previous or report["training"] != fit or report["status"] != "complete"
            or fit["checkpoint_sha256"] != MODEL_SHA or previous["scope"] != "act1_boss_only"):
        raise ValueError("Unexpected frozen student")
    for name in study.EVAL:
        folder = study.ROOT/name
        if (arch.digest(folder/"summary.json") != report["hashes"][name]
                or arch.read(folder/"manifest.json") != pilot.manifest(name, previous, fit)):
            raise ValueError("Changed evaluation protocol")
    weights = {"G2": base.G2, "Act1Boss": pilot.training.MODEL,
               "Act2Boss": study.confirmed.pilot.training.MODEL, "Boss": frozen.training.MODEL}
    check_split({k: torch.load(p, map_location="cpu", weights_only=True) for k, p in weights.items()},
                arch.read(base.SOURCE/"dataset.json"))
    plan = dict(schema="act1-boss-confirm-v1", previous=PILOT_SHA, G2=base.G2_SHA, final=frozen.BOSS_SHA,
                first=MODEL_SHA, second=study.confirmed.MODEL_SHA, prefix="LZFC", count=len(SEEDS), width=WIDTH, teacher=False,
                scope=previous["scope"], tolerance=previous["tolerance"], primary="full.delta_pp",
                driver=arch.digest(Path(__file__)), runner=arch.digest(Path(pilot.__file__)),
                baseline=arch.digest(Path(study.confirmed.pilot.__file__)), stats=arch.digest(Path(pilot.stats.__file__)),
                paired=arch.digest(Path(data.prior.pilot.paired.__file__)))
    return args, g2, first.to(args.student_device), second, final, plan


class Observer:
    """Record only the public fight boundaries. Neither controller sees these diagnostics."""

    def __init__(self, engines, count):
        self.engines = engines
        self.fights = [[] for _ in range(count)]
        self.last = {}
        self.room = [None]*count

    def replace(self, i):
        self.engines.replace(i)

    def call(self, commands):
        replies = self.engines.call(commands)
        for i, (o, error) in replies.items():
            if error or o is None or o.stuck:
                continue
            fights = self.fights[i]
            if fights and "exit_hp" not in fights[-1] and (o.done or not o.in_combat or fights[-1]["floor"] != o.floor):
                fights[-1]["exit_hp"] = int(o.hp)
            if o.done:
                continue
            self.room[i] = int(o.tok_feats[0, 14]) if o.in_combat else 0
            if not o.in_combat:
                self.last[i] = o
            elif not fights or "exit_hp" in fights[-1]:
                before = self.last.get(i)
                deck = []
                if before is not None:
                    from sts2env.protocol import TokenKind, Zone
                    mask = (before.tok_ints[:, 0] == TokenKind.CARD) & (before.tok_ints[:, 2] == Zone.DECK)
                    deck = before.tok_ints[mask, 1].tolist()
                fights.append(dict(act=int(o.act)+1, room=self.room[i], floor=int(o.floor),
                                   hp=int(o.hp), max_hp=int(o.max_hp), encounter=int(o.header[16]),
                                   potions=int((o.tok_ints[:, 0] == 6).sum()),
                                   size=int(o.tok_feats[0, 12]), prior_deck=deck))
        return replies

    def attach(self, rows):
        for i, row in enumerate(rows):
            row.update(fights=self.fights[i], last_room=self.room[i])
        return rows


def run_batch(engines, seeds, g2, first, second, final):
    a = Observer(engines, len(seeds))
    control = a.attach(study.confirmed.pilot.play(a, seeds, g2, second, final))
    b = Observer(engines, len(seeds))
    treatment = b.attach(pilot.play(b, seeds, g2, first, second, final))
    return dict(control=control, treatment=treatment)


def validate(batch, seeds):
    pilot.reference.validate(batch["control"], seeds)
    rows = [pilot.pair(a, b) for a, b in zip(batch["control"], batch["treatment"], strict=True)]
    if any(r["Base_boss1"] and r["Base_boss1"] not in study.BOSSES for r in rows):
        raise ValueError("Unexpected first boss encounter")
    return rows


def collect(args, g2, first, second, final, plan, part):
    args.out, seeds = ROOT/part, PARTS[part]
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        rows, hashes = [], {}
        arch.progress(args, "paired", 0, len(seeds))
        with arch.Engines(args, "direct", WIDTH) as engines:
            for i in range(0, len(seeds), WIDTH):
                block = seeds[i:i+WIDTH]
                path = args.out/f"{i:06d}.json"
                batch = arch.read(path) if path.exists() else run_batch(engines, block, g2, first, second, final)
                rows.extend(validate(batch, block))
                if not path.exists():
                    arch.write_json(path, batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired", len(rows), len(seeds))
                print(part, len(rows), "/", len(seeds), flush=True)
        dest = args.out/"summary.json"
        report = dict(status="complete", hashes=hashes, **pilot.summarize(rows))
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed confirmation results")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(rows), planned=len(seeds)))


def finalize(plan):
    rows, archives = [], {}
    for part, seeds in PARTS.items():
        folder = ROOT/part
        if arch.read(folder/"manifest.json") != dict(plan, part=part):
            raise ValueError("Incompatible confirmation")
        group, hashes = [], {}
        for i in range(0, len(seeds), WIDTH):
            path = folder/f"{i:06d}.json"
            hashes[path.name] = arch.digest(path)
            group.extend(validate(arch.read(path), seeds[i:i+WIDTH]))
        if arch.read(folder/"summary.json") != dict(status="complete", hashes=hashes, **pilot.summarize(group)):
            raise ValueError("Changed paired archive")
        archives[part] = arch.digest(folder/"summary.json")
        rows.extend(group)
    if ([r["seed"] for r in rows] != SEEDS or arch.digest(base.G2) != plan["G2"]
            or arch.digest(frozen.training.MODEL) != plan["final"] or arch.digest(pilot.training.MODEL) != plan["first"]
            or arch.digest(study.confirmed.pilot.training.MODEL) != plan["second"]
            or arch.digest(ORIGINAL) != PILOT_SHA):
        raise ValueError("Changed seed schedule or weights")
    csv, dest = ROOT/"pairs.csv", ROOT/"summary.json"
    atomic_write(csv, lambda path: frozen.pilot.write_pairs(path, rows))
    report = dict(status="complete", plan=plan, archives=archives, pairs=arch.digest(csv),
                  quarters=[pilot.stats.compare(rows[i:i+1024], "Base", "Act1") for i in range(0, len(rows), 1024)],
                  **pilot.summarize(rows))
    if dest.exists() and arch.read(dest) != report:
        raise ValueError("Changed final report")
    arch.write_json(dest, report)
    print(report["full"], report["act3"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, g2, first, second, final, plan = prepare()
    for part in [opt.part] if opt.part else PARTS:
        collect(args, g2, first, second, final, plan, part)
    if all((ROOT/k/"summary.json").exists() for k in PARTS):
        with arch.run_lock(ROOT):
            finalize(plan)
