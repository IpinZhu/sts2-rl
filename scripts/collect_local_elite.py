"""Collect frozen and public-teacher elite trajectories, ending at entry to Act 3."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts import local_elite_cards as trial
from scripts.local_elite_cards import WIDTH, arch, assert_disjoint, base, combat, data, early, frozen, prior, source, study
from scripts.stable_g2 import greedy


ROOT = base.local.RUNS / "local-g2-v115-elite-distill-v1"
REFERENCE = "7b7a01d7bc7dc3c2640e2ef161143fda6fc93e1678d42ab88e1395cab16e36ee"
TRAIN = [f"LZJT{i:06X}" for i in range(1024)]
VALID = [f"LZJV{i:06X}" for i in range(128)]
TEST = [f"LZJE{i:06X}" for i in range(2048)]
CONFIRM = [f"LZJC{i:06X}" for i in range(4096)]
PARTS = {"data0": TRAIN[:512]+VALID[:64], "data1": TRAIN[512:]+VALID[64:]}
CFG = dict(study.CFG, rng=20270101, strata="source_and_act")
COMPLETE = {"lost", "advanced"}


def check_split(checkpoints, original):
    seeds = TRAIN+VALID+TEST+CONFIRM
    combat.confirm.check_split(checkpoints, original, seeds)
    assert_disjoint(TRAIN, VALID, TEST, CONFIRM, trial.SEEDS, prior.SEEDS, study.TRAIN, study.VALID, study.TEST,
                    study.confirmed.SEEDS, study.study.TRAIN, study.study.VALID, study.study.TEST, early.SEEDS,
                    study.study.previous.TEST, frozen.SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS,
                    combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sorted(sum(PARTS.values(), [])) != sorted(TRAIN+VALID) or any(len(x) % WIDTH for x in PARTS.values()):
        raise ValueError("Invalid elite split")


def prepare():
    args, models, previous = trial.prepare()
    path = trial.ROOT/"summary.json"
    if arch.digest(path) != REFERENCE or arch.read(path)["plan"] != previous:
        raise ValueError("Changed diagnostic")
    paths = dict(G2=base.G2, first=prior.pilot.training.MODEL,
                 second=study.confirmed.pilot.training.MODEL, final=frozen.training.MODEL)
    check_split({k: torch.load(p, map_location="cpu", weights_only=True) for k, p in paths.items()},
                arch.read(base.SOURCE/"dataset.json"))
    args.prefix = "LZJ"
    plan = dict(schema="elite-distill-v1", previous=REFERENCE, weights=previous["weights"], init=base.G2_SHA,
                vocab=arch.read(prior.ORIGINAL)["plan"]["vocab"], teacher=arch.TEACHER_SHA, width=WIDTH,
                scope="act1_act2_elite_only", tolerance=previous["tolerance"], cfg=CFG,
                split=PARTS, test=TEST, confirm=CONFIRM, driver=arch.digest(Path(__file__)),
                primary="paired_game_wins", confirm_if="positive pilot and exact two-sided p < 0.05")
    return args, models, plan


def eligible(o):
    return o.in_combat and o.act in (0, 1) and int(o.tok_feats[0, 14]) == 2 and o.num_actions > 1


def sample(seed, name, step, obs, p):
    if not eligible(obs) or name not in ("G2", "teacher"):
        raise ValueError("Label outside elite combat")
    meta = dict(seed=seed, source=name, act=int(obs.act)+1, step=step)
    return meta, arch.public_position(obs), torch.tensor(p, dtype=torch.float32)


def play(engines, seeds, models, *, student=None, teacher=None, expert=False):
    """In evaluation both arms run to the end with no teacher or action replay."""
    if (teacher is None and expert) or (teacher is not None and student is not None):
        raise ValueError("Mixed training and evaluation")
    collecting = teacher is not None
    games = [arch.Game(s) for s in seeds]
    rows = [dict(tape=[], elite=[], entries=[None]*3) for s in seeds]
    pending, samples = [], []
    commands = {i: arch.request(s) for i, s in enumerate(seeds)}
    while commands:
        live, actions, groups, teaching = {}, {}, defaultdict(dict), {}
        for i, (o, error) in engines.call(commands).items():
            g, row = games[i], rows[i]
            status, reason = arch.outcome(o, error, g.decisions, 6000)
            arch.set_frame(g, o)
            if collecting and not status and o.act == 2:
                status = "advanced"
            if status:
                row["run"] = arch.episode(g, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            live[i] = o
            boss = early.is_boss(o)
            if boss and not row["entries"][o.act]:
                row["entries"][o.act] = early.entry(o, g.decisions)
            if o.num_actions == 1:
                actions[i] = 0
                continue
            idx = o.act+1 if boss else 0
            if eligible(o):
                row["elite"].append(dict(step=g.decisions, act=int(o.act)+1, digest=data.handoff.digest_frame(o)))
                if expert:
                    teaching[i] = o
                    continue
                if collecting:
                    pending.append((g.seed, g.decisions, o))
                if student is not None:
                    idx = 4
            groups[idx][i] = arch.public_position(o)
        if teaching:
            for i, p in zip(teaching, teacher.probabilities(list(teaching.values())), strict=True):
                samples.append(sample(games[i].seed, "teacher", games[i].decisions, teaching[i], p))
                actions[i] = int(p.argmax())
        for idx, group in groups.items():
            model = student if idx == 4 else models[idx]
            actions.update(zip(group, greedy(model, list(group.values()), Counter()), strict=True))
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Invalid action")
            rows[i]["tape"].append(actions[i])
            games[i].decisions += 1
        commands = {i: dict(op="step", action=actions[i]) for i in live}
    for j in range(0, len(pending), WIDTH):
        group = pending[j:j+WIDTH]
        probs = teacher.probabilities([o for _, _, o in group])
        samples.extend(sample(s, "G2", step, o, p) for (s, step, o), p in zip(group, probs, strict=True))
    return rows, samples


def check_pair(a, b, seed, complete):
    for r in (a, b):
        run = r["run"]
        steps = [t["step"] for t in r["elite"]]
        if (run["seed"] != seed or len(r["tape"]) != run["decisions"] or steps != sorted(set(steps))
                or any(t["act"] not in (1, 2) or not 0 <= t["step"] < len(r["tape"]) for t in r["elite"])
                or run["outcome"] not in complete | {"truncated", "engine_failed"}
                or (run["outcome"] == "won" and not all(r["entries"]))):
            raise ValueError("Invalid run")
    if not all(r["run"]["outcome"] in complete for r in (a, b)):
        return False
    step = next((i for i, (x, y) in enumerate(zip(a["tape"], b["tape"])) if x != y), None)
    if step is None:
        if a != b:
            raise ValueError("Divergence without elite intervention")
    else:
        prefix = [[t for t in r["elite"] if t["step"] <= step] for r in (a, b)]
        if not prefix[0] or prefix[0] != prefix[1] or prefix[0][-1]["step"] != step:
            raise ValueError(f"Unmatched first change {seed} at {step}")
    return True


def collect_batch(engines, seeds, models, teacher):
    rows, baseline = play(engines, seeds, models, teacher=teacher)
    branches, labels = play(engines, seeds, models, teacher=teacher, expert=True)
    valid = {s for a, b, s in zip(rows, branches, seeds, strict=True) if check_pair(a, b, s, COMPLETE)}
    samples = [t for t in baseline+labels if t[0]["seed"] in valid]
    return dict(rows=rows, teacher=branches, corpus=arch.pack([], samples))


def validate(blob, seeds):
    expected = Counter()
    for a, b, seed in zip(blob["rows"], blob["teacher"], seeds, strict=True):
        if check_pair(a, b, seed, COMPLETE):
            for name, r in (("G2", a), ("teacher", b)):
                expected.update((seed, name, t["step"], t["act"]) for t in r["elite"])
    if expected != Counter((m["seed"], m["source"], m["step"], m["act"]) for m in blob["corpus"]["meta"]):
        raise ValueError("Mismatched elite labels")


def collect(part):
    args, models, plan = prepare()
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
                    blob = collect_batch(engines, block, models, teacher)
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
