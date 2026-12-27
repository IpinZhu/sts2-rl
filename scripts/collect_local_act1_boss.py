"""Public Act 1 boss labels. Stop collection at the next act, never score it as a win."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch

from scripts import confirm_local_act2_boss as confirmed
from scripts.confirm_local_act2_boss import WIDTH, arch, assert_disjoint, base, combat, data, early, frozen, source, study
from scripts.stable_g2 import greedy


ROOT = base.local.RUNS / "local-g2-v115-act1-boss-distill-v1"
PRIOR = "1c5954629b11e27c11a09dc47f8d669c6360d00bac62e34b73a2ea144ea44a2c"
TRAIN = [f"LZFT{i:06X}" for i in range(2048)]
VALID = [f"LZFV{i:06X}" for i in range(256)]
TEST = [f"LZFE{i:06X}" for i in range(2048)]
PARTS = {"data0": TRAIN[:1024]+VALID[:128], "data1": TRAIN[1024:]+VALID[128:]}
EVAL = {"eval0": TEST[:1024], "eval1": TEST[1024:]}
BOSSES = {f"ENCOUNTER.{k}_BOSS" for k in ("LAGAVULIN_MATRIARCH", "VANTOM", "THE_KIN", "CEREMONIAL_BEAST",
                                          "SOUL_FYSH", "WATERFALL_GIANT")}
COMPLETE = {"advanced", "lost"}
CFG = dict(study.CFG, rng=20261231)


def check_split(checkpoints, original):
    combat.confirm.check_split(checkpoints, original, TRAIN+VALID+TEST)
    assert_disjoint(TRAIN, VALID, TEST, confirmed.SEEDS, study.TRAIN, study.VALID, study.TEST, early.SEEDS,
                    study.previous.TEST, frozen.SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS,
                    combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sorted(sum(PARTS.values(), [])) != sorted(TRAIN+VALID) or sum(EVAL.values(), []) != TEST:
        raise ValueError("Incorrect split")


def prepare():
    args, g2, second, final, prior = confirmed.prepare()
    path = confirmed.ROOT/"summary.json"
    if arch.digest(path) != PRIOR or arch.read(path)["plan"] != prior:
        raise ValueError("Changed Act 2 confirmation")
    files = {"G2": base.G2, "Act2Boss": confirmed.pilot.training.MODEL, "Boss": frozen.training.MODEL}
    check_split({k: torch.load(p, weights_only=True, map_location="cpu") for k, p in files.items()},
                arch.read(base.SOURCE/"dataset.json"))
    args.prefix = "LZF"
    plan = dict(schema="act1-boss-distill-v1", prior=PRIOR, init=base.G2_SHA, second=confirmed.MODEL_SHA,
                final=frozen.BOSS_SHA, vocab=arch.read(confirmed.ORIGINAL)["plan"]["vocab"], cfg=CFG,
                scope="act1_boss_only", teacher=arch.TEACHER_SHA, width=WIDTH, tolerance=prior["tolerance"],
                primary="paired_game_wins", bosses=sorted(BOSSES), driver=arch.digest(Path(__file__)),
                split={**PARTS, **EVAL})
    return args, g2, second, final, plan


def eligible(o):
    return o.act == 0 and early.is_boss(o) and o.num_actions > 1


def sample(seed, name, obs, p):
    if not eligible(obs) or data.handoff.vocab()[int(obs.header[16])] not in BOSSES:
        raise ValueError("Not a first-act boss decision")
    return (dict(seed=seed, source=name, boss=int(obs.header[16])),
            arch.public_position(obs), torch.tensor(p, dtype=torch.float32))


def rollout(engines, seeds, g2, teacher, parents=None):
    branch = parents is not None
    rows = [dict(seed=s, tape=[], entry=None, teacher_steps=[]) for s in seeds]
    commands, saved, samples = {}, [], []
    for i, r in enumerate(rows):
        commands[i] = arch.request(r["seed"])
        if branch:
            parent = parents[i]
            r["tape"] = parent["tape"][:parent["entry"]["index"]]
            commands[i]["replay"] = list(r["tape"])
    while commands:
        replies = engines.call(commands)
        live, actions, expert, normal = {}, {}, {}, {}
        for i, (o, error) in replies.items():
            row = rows[i]
            step = len(row["tape"])
            status, reason = arch.outcome(o, error, step, 6000)
            if not status and o.act == 1:
                status = "advanced"
            if status:
                if status == "won" or (status == "advanced" and not row["entry"]):
                    raise ValueError("Invalid first-act endpoint")
                row.update(status=status, reason=reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            live[i] = o
            if o.act != 0:
                raise ValueError("Out of Act 1")
            if early.is_boss(o) and not row["entry"]:
                row["entry"] = early.entry(o, step)
            if branch and row["entry"] != parents[i]["entry"]:
                raise ValueError("Act 1 boss handoff mismatch")
            if o.num_actions == 1:
                actions[i] = 0
            elif branch and eligible(o):
                expert[i] = o
                row["teacher_steps"].append(step)
            else:
                normal[i] = arch.public_position(o)
                if eligible(o):
                    saved.append((row["seed"], o))
        if expert:
            for i, p in zip(expert, teacher.probabilities(list(expert.values())), strict=True):
                samples.append(sample(seeds[i], "teacher", expert[i], p))
                actions[i] = int(p.argmax())
        if normal:
            actions.update(zip(normal, greedy(g2, list(normal.values()), Counter()), strict=True))
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Invalid action")
            rows[i]["tape"].append(actions[i])
        commands = {i: dict(op="step", action=actions[i]) for i in live}
    for i in range(0, len(saved), WIDTH):
        group = saved[i:i+WIDTH]
        probs = teacher.probabilities([o for _, o in group])
        samples.extend(sample(s, "G2", o, p) for (s, o), p in zip(group, probs, strict=True))
    return rows, samples


def collect_batch(engines, seeds, g2, teacher):
    rows, baseline = rollout(engines, seeds, g2, teacher)
    parents = [r for r in rows if r["status"] in COMPLETE and r["entry"]]
    branches, labels = rollout(engines, [r["seed"] for r in parents], g2, teacher, parents)
    valid = {r["seed"] for r in branches if r["status"] in COMPLETE}
    samples = [s for s in baseline+labels if s[0]["seed"] in valid]
    return dict(rows=rows, teacher=branches, corpus=arch.pack([], samples))


def validate(blob, seeds):
    rows = blob["rows"]
    if [r["seed"] for r in rows] != seeds or any(r["teacher_steps"] for r in rows):
        raise ValueError("Unexpected initial trajectory")
    parents = [r for r in rows if r["status"] in COMPLETE and r["entry"]]
    valid = set()
    counts = Counter((m["seed"], m["source"]) for m in blob["corpus"]["meta"])
    for r, t in zip(parents, blob["teacher"], strict=True):
        j = r["entry"]["index"]
        if r["seed"] != t["seed"] or r["entry"]["encounter"] not in BOSSES:
            raise ValueError("Invalid encounter")
        if t["status"] in COMPLETE:
            valid.add(t["seed"])
            if (t["entry"] != r["entry"] or t["tape"][:j] != r["tape"][:j]
                    or counts[t["seed"], "teacher"] != len(t["teacher_steps"])):
                raise ValueError("Invalid branch")
    if any(s not in valid or name not in ("teacher", "G2") for s, name in counts):
        raise ValueError("Invalid training samples")


def collect(part):
    args, g2, _, _, plan = prepare()
    seeds, args.out = PARTS[part], ROOT/part
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        if arch.digest(args.teacher) != plan["teacher"]:
            raise ValueError("Unexpected teacher")
        teacher = arch.audited_teacher(args)
        hashes, counts = {}, Counter()
        arch.progress(args, part, 0, len(seeds))
        with arch.Engines(args, part, WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                path, block = args.out/f"{j:06d}.pt", seeds[j:j+WIDTH]
                if not path.exists():
                    blob = collect_batch(engines, block, g2, teacher)
                    validate(blob, block)
                    combat.storage.save(path, blob)
                blob = torch.load(path, map_location="cpu", weights_only=True)
                validate(blob, block)
                counts.update(m["source"] for m in blob["corpus"]["meta"])
                hashes[path.name] = arch.digest(path)
                arch.progress(args, part, j+len(block), len(seeds))
                print(part, j+len(block), dict(counts), flush=True)
                del blob
        report = dict(status="complete", hashes=hashes, labels=dict(counts), audit=arch.digest(args.out/"audit.json"))
        dest = args.out/"summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed collection")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS, required=True)
    collect(parser.parse_args().part)
