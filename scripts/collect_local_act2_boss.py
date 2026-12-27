"""Collect public soft targets at Act 2 boss fights on baseline and teacher paths."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch

from scripts import local_early_boss as early
from scripts.local_early_boss import WIDTH, arch, assert_disjoint, base, combat, data, frozen, previous, source


ROOT = base.local.RUNS / "local-g2-v115-act2-boss-distill-v1"
PRIOR = "12dcfdd6bb08d646322d061143d3e484eae285b447ab49431252ca4a3acdf701"
TRAIN = [f"LZBT{i:06X}" for i in range(2048)]
VALID = [f"LZBV{i:06X}" for i in range(256)]
TEST = [f"LZBE{i:06X}" for i in range(2048)]
PARTS = {"data0": TRAIN[:1024]+VALID[:128], "data1": TRAIN[1024:]+VALID[128:]}
EVAL = {"eval0": TEST[:1024], "eval1": TEST[1024:]}
BOSSES = {"ENCOUNTER.KAISER_CRAB_BOSS", "ENCOUNTER.THE_INSATIABLE_BOSS", "ENCOUNTER.KNOWLEDGE_DEMON_BOSS"}
CFG = dict(data.CFG, rng=20261230)


def check_split(ck, original):
    seeds = TRAIN+VALID+TEST
    combat.confirm.check_split({"Boss": ck}, original, seeds)
    assert_disjoint(TRAIN, VALID, TEST, early.SEEDS, previous.TEST, frozen.SEEDS, data.TRAIN, data.VALID,
                    data.TEST, data.prior.SEEDS, combat.SEEDS, combat.TEST, combat.confirm.SEEDS,
                    combat.split.NEW, combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sorted(sum(PARTS.values(), [])) != sorted(TRAIN+VALID) or sum(EVAL.values(), []) != TEST:
        raise ValueError("Bad split")


def prepare():
    args, g2, final, ck, _, prior = previous.prepare()
    check_split(ck, arch.read(base.SOURCE/"dataset.json"))
    path = early.ROOT/"summary.json"
    if arch.digest(path) != PRIOR or arch.read(path)["plan"]["driver"] != arch.digest(Path(early.__file__)):
        raise ValueError("Changed early boss study")
    args.prefix = "LZB"
    plan = dict(schema="act2-boss-distill-v1", prior=PRIOR, init=base.G2_SHA, final=frozen.BOSS_SHA,
                vocab=prior["vocab"], cfg=CFG, scope="act2_boss_only", teacher=arch.TEACHER_SHA,
                width=WIDTH, tolerance=prior["tolerance"], primary="paired_game_wins", bosses=sorted(BOSSES),
                driver=arch.digest(Path(__file__)), split={k: v for k, v in {**PARTS, **EVAL}.items()})
    return args, g2, final, plan


def eligible(o):
    return o.act == 1 and early.is_boss(o) and o.num_actions > 1


def sample(seed, source_name, obs, p):
    if not eligible(obs) or data.handoff.vocab()[int(obs.header[16])] not in BOSSES:
        raise ValueError("Not an Act 2 boss decision")
    return (dict(seed=seed, source=source_name, boss=int(obs.header[16])),
            arch.public_position(obs), torch.tensor(p, dtype=torch.float32))


class Capture:
    """Keep teacher labels tied to the actual decisions, even for near-tied actions."""

    def __init__(self, engines, seeds, teacher):
        self.engines, self.seeds, self.teacher = engines, seeds, teacher
        self.frames, self.observations, self.samples = {}, [], []
        self.label_live = False

    def call(self, commands):
        replies = self.engines.call(commands)
        self.frames = {}
        for i, (o, error) in replies.items():
            if error or o is None or o.done or o.stuck or not eligible(o):
                continue
            arch.check_visible(o)
            if self.label_live:
                self.frames[id(o)] = self.seeds[i]
            else:
                self.observations.append((self.seeds[i], o))
        return replies

    def replace(self, i):
        self.engines.replace(i)

    def probabilities(self, observations):
        probs = self.teacher.probabilities(observations)
        for o, p in zip(observations, probs, strict=True):
            self.samples.append(sample(self.frames[id(o)], "teacher", o, p))
        return probs


def collect_batch(engines, seeds, g2, final, teacher):
    capture = Capture(engines, seeds, teacher)
    rows = early.play(capture, [dict(seed=s, entries=[], tape=[]) for s in seeds], g2, final)
    selected = [r for r in rows if r["entries"][1] and r["run"]["outcome"] in arch.NORMAL]
    capture.seeds = [r["run"]["seed"] for r in selected]
    valid = set(capture.seeds)
    obs = [(s, o) for s, o in capture.observations if s in valid]
    for i in range(0, len(obs), WIDTH):
        group = obs[i:i+WIDTH]
        probs = teacher.probabilities([o for _, o in group])
        capture.samples.extend(sample(s, "G2", o, p) for (s, o), p in zip(group, probs, strict=True))
    capture.observations.clear()
    capture.label_live = True
    branches = early.intervene(capture, selected, g2, final, capture, 1)
    complete = {r["run"]["seed"] for r in branches if r["run"]["outcome"] in arch.NORMAL and r["matched"]}
    samples = [s for s in capture.samples if s[0]["seed"] in complete]
    return dict(rows=rows, teacher=branches, corpus=arch.pack([], samples))


def validate(blob, seeds):
    rows = blob["rows"]
    if [r["run"]["seed"] for r in rows] != seeds or any(r["teacher_steps"] for r in rows):
        raise ValueError("Incorrect baseline")
    selected = [r for r in rows if r["entries"][1] and r["run"]["outcome"] in arch.NORMAL]
    counts = Counter((m["seed"], m["source"]) for m in blob["corpus"]["meta"])
    valid = set()
    for r, t in zip(selected, blob["teacher"], strict=True):
        seed, entry = r["run"]["seed"], r["entries"][1]
        if t["run"]["seed"] != seed or entry["encounter"] not in BOSSES:
            raise ValueError("Wrong intervention")
        if t["run"]["outcome"] in arch.NORMAL:
            valid.add(seed)
            j = entry["index"]
            if (not t["matched"] or t["entries"][:2] != r["entries"][:2] or t["tape"][:j] != r["tape"][:j]
                    or counts[seed, "teacher"] != len(t["teacher_steps"])):
                raise ValueError("Invalid teacher trajectory")
    if any(seed not in valid or name not in ("teacher", "G2") for seed, name in counts):
        raise ValueError("Invalid sample source")


def collect(part):
    args, g2, final, plan = prepare()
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
                    blob = collect_batch(engines, block, g2, final, teacher)
                    validate(blob, block)
                    combat.storage.save(path, blob)
                blob = data.read_batch(path, block, False)
                validate(blob, block)
                counts.update(m["source"] for m in blob["corpus"]["meta"])
                hashes[path.name] = arch.digest(path)
                arch.progress(args, part, j+len(block), len(seeds))
                print(part, j+len(block), dict(counts), flush=True)
                del blob
        report = dict(status="complete", hashes=hashes, labels=dict(counts), audit=arch.digest(args.out/"audit.json"))
        dest = args.out/"summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed labels")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS, required=True)
    collect(parser.parse_args().part)
