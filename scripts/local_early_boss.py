"""Paired early-boss interventions on top of the frozen G2 + final Boss student."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts import local_boss_ppo_data as previous
from scripts.local_boss_ppo_data import WIDTH, arch, assert_disjoint, base, combat, data, frozen, source
from scripts.stable_g2 import greedy


ROOT = base.local.RUNS / "local-g2-v115-early-boss-v1"
SEEDS = [f"LZHE{i:06X}" for i in range(2048)]
PARTS = {"part0": SEEDS[:1024], "part1": SEEDS[1024:]}
ARMS = ("Base", "Act1", "Act2", "Both")
PARENTS = {"Act1": ("Base", 0), "Act2": ("Base", 1), "Both": ("Act1", 1)}


def check_split(ck, original):
    combat.confirm.check_split({"Boss": ck}, original, SEEDS)
    assert_disjoint(SEEDS, previous.TEST, frozen.SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS,
                    combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sum(PARTS.values(), []) != SEEDS or len(SEEDS) != 2048:
        raise ValueError("Invalid schedule")


def prepare():
    args, g2, boss, ck, _, prior = previous.prepare()
    check_split(ck, arch.read(base.SOURCE / "dataset.json"))
    if arch.digest(args.teacher) != arch.TEACHER_SHA:
        raise ValueError("Changed public teacher")
    args.prefix = "LZH"
    plan = dict(schema="early-boss-v1", game="v0.115.0", fallback=base.G2_SHA, final_boss=frozen.BOSS_SHA,
                teacher=arch.TEACHER_SHA, teacher_rule="legal_argmax", parents={k: list(v) for k, v in PARENTS.items()},
                prefix="LZHE", count=len(SEEDS), width=WIDTH, tolerance=prior["tolerance"], max_decisions=6000,
                driver=arch.digest(Path(__file__)), primary="paired_game_wins", reference="Base")
    return args, g2, boss, plan


def is_boss(o):
    return o.in_combat and int(o.tok_feats[0, 14]) == 3


def entry(o, offset):
    return dict(index=offset, digest=data.handoff.digest_frame(o), encounter=data.handoff.vocab()[int(o.header[16])],
                floor=int(o.floor), hp=int(o.hp))


def branch_start(parent, act):
    start = parent["entries"][act]
    return dict(seed=parent["run"]["seed"], tape=parent["tape"][:start["index"]],
                entries=parent["entries"][:act], start=start)


def play(engines, starts, g2, student, teacher=None, act=None):
    """Reset independently or replay only the parent's actions strictly before this fight."""
    if (teacher is None) != (act is None) or act not in (None, 0, 1):
        raise ValueError("Expected one early boss controller")
    games = [arch.Game(s["seed"], decisions=len(s["tape"])) for s in starts]
    rows = [dict(entries=s["entries"] + [None]*(3-len(s["entries"])), tape=list(s["tape"]),
                 teacher_steps=[], matched=False) for s in starts]
    replies = engines.call({i: dict(arch.request(g.seed), replay=starts[i]["tape"]) if act is not None
                            else arch.request(g.seed) for i, g in enumerate(games)})
    while replies:
        actions, live, normal, final, expert = {}, {}, {}, {}, {}
        for i, (o, error) in replies.items():
            game, row = games[i], rows[i]
            status, reason = arch.outcome(o, error, game.decisions, 6000)
            arch.set_frame(game, o)
            if status:
                if not row["matched"] and status != "engine_failed":
                    raise ValueError("Unexpected terminal reset")
                row["run"] = arch.episode(game, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            boss = is_boss(o)
            if boss and row["entries"][o.act] is None:
                row["entries"][o.act] = entry(o, game.decisions)
            if not row["matched"]:
                if act is not None and (o.act != act or not boss or row["entries"][act] != starts[i]["start"]):
                    raise ValueError(f"Boss entry mismatch {game.seed}")
                row["matched"] = True
            live[i] = o
            if o.num_actions == 1:
                actions[i] = 0
            elif boss and o.act == act:
                expert[i] = o
                row["teacher_steps"].append(game.decisions)
            elif boss and o.act == 2:
                final[i] = arch.public_position(o)
            else:
                normal[i] = arch.public_position(o)
        if expert:
            probs = teacher.probabilities(list(expert.values()))
            actions.update((i, int(p.argmax())) for i, p in zip(expert, probs, strict=True))
        for model, positions in ((g2, normal), (student, final)):
            if positions:
                actions.update(zip(positions, greedy(model, list(positions.values()), Counter()), strict=True))
        for i, o in live.items():
            a = actions[i]
            if not 0 <= a < o.num_actions:
                raise ValueError("Illegal action")
            rows[i]["tape"].append(a)
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return rows


def intervene(engines, parents, g2, student, teacher, act):
    # Shared losses before the fight count for both arms. A parent that failed
    # later still has a usable public prefix, but is excluded from paired wins.
    indices = [i for i, r in enumerate(parents) if r["entries"][act] is not None]
    starts = [branch_start(parents[i], act) for i in indices]
    rows = list(parents)
    if starts:
        children = play(engines, starts, g2, student, teacher, act)
        for i, child in zip(indices, children, strict=True):
            child["teacher_steps"] = parents[i]["teacher_steps"] + child["teacher_steps"]
            rows[i] = child
    return rows


def validate(batch, seeds):
    if set(batch) != set(ARMS):
        raise ValueError("Incomplete comparison")
    for arm, rows in batch.items():
        if [r["run"]["seed"] for r in rows] != seeds:
            raise ValueError("Unexpected seed order")
        for i, r in enumerate(rows):
            run = r["run"]
            if len(r["tape"]) != run["decisions"] or (run["outcome"] in arch.NORMAL and not r["matched"]):
                raise ValueError("Invalid run")
            if run["outcome"] == "won" and not all(r["entries"]):
                raise ValueError("Unobserved boss on winning trajectory")
            if arm == "Base":
                if r["teacher_steps"]:
                    raise ValueError("Teacher in baseline")
                continue
            parent_arm, act = PARENTS[arm]
            parent = batch[parent_arm][i]
            if parent["entries"][act] is None:
                if r != parent:
                    raise ValueError("Changed outcome before intervention")
                continue
            if not r["matched"]:
                continue
            offset = parent["entries"][act]["index"]
            if (r["entries"][:act+1] != parent["entries"][:act+1]
                    or r["tape"][:offset] != parent["tape"][:offset]
                    or [j for j in r["teacher_steps"] if j < offset] != parent["teacher_steps"]):
                raise ValueError("Changed prefix")
            if run["outcome"] in arch.NORMAL and parent["run"]["outcome"] in arch.NORMAL:
                diff = next((j for j, (a, b) in enumerate(zip(r["tape"], parent["tape"])) if a != b), None)
                if diff is None and (run != parent["run"] or r["entries"] != parent["entries"]):
                    raise ValueError("Changed outcome without intervention")
                if diff is not None and diff not in r["teacher_steps"]:
                    raise ValueError("First change outside teacher decisions")


def collect(part):
    args, g2, student, plan = prepare()
    args.out = ROOT / part
    seeds = PARTS[part]
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        teacher = arch.audited_teacher(args)
        hashes = {}
        arch.progress(args, "paired", 0, len(seeds))
        with arch.Engines(args, "paired", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j:j+WIDTH]
                path = args.out / f"{j:06d}.json"
                if path.exists():
                    batch = arch.read(path)
                else:
                    starts = [dict(seed=s, tape=[], entries=[]) for s in block]
                    batch = {"Base": play(engines, starts, g2, student)}
                    for arm, (parent, act) in PARENTS.items():
                        batch[arm] = intervene(engines, batch[parent], g2, student, teacher, act)
                    validate(batch, block)
                    arch.write_json(path, batch)
                validate(batch, block)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired", j+len(block), len(seeds))
                print(part, j+len(block), "/", len(seeds), flush=True)
        report = dict(status="complete", hashes=hashes, audit=arch.digest(args.out/"audit.json"))
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed archive")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS, required=True)
    collect(parser.parse_args().part)
