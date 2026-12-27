"""Collect matched G2/teacher final-fight labels and independent G2 reference games."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from scripts import confirm_local_combat as prior
from scripts import eval_local_boss_handoff as handoff
from scripts import train_local_combat as combat
from scripts.stable_g2 import arch, base, source
from scripts import stable_g2 as stable
from scripts.study_entity_followup import assert_disjoint


ROOT = base.local.RUNS / "local-g2-v115-boss-distill-v1"
WIDTH = 32
PREFIX = "LZX"
TRAIN = [f"{PREFIX}T{i:06X}" for i in range(2048)]
VALID = [f"{PREFIX}V{i:06X}" for i in range(256)]
TEST = [f"{PREFIX}E{i:06X}" for i in range(2048)]
PARTS = {"data0": TRAIN[:1024] + VALID[:128], "data1": TRAIN[1024:] + VALID[128:], "reference": TEST}
CFG = dict(updates=2048, batch=128, lr=0.0001, rng=20261226, selection="last",
           source_mix="equal", objective="soft_cross_entropy", clip=1.0)


def prepare():
    args, g2, ck, info = combat.prepare()
    seeds = TRAIN + VALID + TEST
    combat.confirm.check_split({"G2": ck}, arch.read(base.SOURCE / "dataset.json"), seeds)
    assert_disjoint(seeds, prior.SEEDS, combat.SEEDS, combat.TEST, combat.confirm.SEEDS, combat.split.NEW,
                    combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sorted(sum(PARTS.values(), [])) != sorted(seeds):
        raise ValueError("Incorrect split")
    args.teacher = base.local.PAYLOAD / "ironclad_ema_v24782.pt"
    args.teacher_device, args.audit_count, args.prefix = args.student_device, 4, PREFIX
    plan = dict(schema="final-boss-distill-v1", g2=base.G2_SHA, teacher=arch.TEACHER_SHA,
                width=WIDTH, tolerance=stable.TOLERANCE, config=CFG, vocab=info["vocab_sha256"],
                runtime=info["source_manifest"], scope="act3_boss_only", primary="paired_full_run_wins",
                split={k: v for k, v in PARTS.items()}, code={m.__name__: arch.digest(Path(m.__file__))
                for m in (stable, arch, base, handoff, combat, combat.storage, source)},
                collector=arch.digest(Path(__file__)))
    return args, g2, ck, plan


def boss(o):
    return handoff.trigger("boss", o, None)


class Recorder(handoff.Prefix):
    def __init__(self, engines, n, collect):
        super().__init__(engines, "boss", n)
        self.collect = collect
        self.observations = []
        self.bosses = {}
        self.choices = [[] for _ in range(n)]

    def call(self, commands):
        for i, cmd in commands.items():
            if i in self.frames:
                o = self.frames[i][0]
                if boss(o):
                    self.bosses[i] = int(o.header[16])
                    self.choices[i].append(cmd["action"])
                    if self.collect and o.num_actions > 1:
                        self.observations.append((i, o))
        return super().call(commands)


def baseline(engines, seeds, g2, collect):
    recorder = Recorder(engines, len(seeds), collect)
    batch, _ = stable.play(recorder, seeds, g2)
    rows = []
    for i, (r, trace) in enumerate(zip(batch["runs"], batch["traces"], strict=True)):
        if r["outcome"] == "won" and i not in recorder.anchors:
            raise ValueError("No boss observed on winning path")
        rows.append(dict(run=r, trajectory=trace["trajectory"], anchor=recorder.anchors.get(i),
                         boss=recorder.bosses.get(i), choices=recorder.choices[i],
                         tape=recorder.tapes[i] if i in recorder.anchors else []))
    return rows, recorder.observations


def add_sample(samples, source_name, seed, o, probability):
    if not boss(o) or o.num_actions < 2:
        raise ValueError("Label outside final boss decisions")
    meta = dict(source=source_name, seed=seed, boss=int(o.header[16]))
    samples.append((meta, arch.public_position(o), torch.tensor(probability, dtype=torch.float32)))


@torch.inference_mode()
def branch(engines, rows, g2, specialist=None, teacher=None):
    """Replay a fixed public action tape. No policy sees the seed or future result."""
    if (specialist is None) == (teacher is None):
        raise ValueError("Exactly one final-fight controller required")
    games = [arch.Game(r["run"]["seed"], decisions=len(r["tape"])) for r in rows]
    results, samples = [None] * len(rows), []
    hashes = [sha256() for _ in rows]
    choices = [[] for _ in rows]
    matched = set()
    replies = engines.call({i: dict(arch.request(g.seed), replay=rows[i]["tape"]) for i, g in enumerate(games)})
    while replies:
        live, actions, active, frozen = {}, {}, {}, {}
        for i, (o, error) in replies.items():
            game = games[i]
            status, reason = arch.outcome(o, error, game.decisions, 6000)
            arch.set_frame(game, o)
            if status:
                if i not in matched and status != "engine_failed":
                    raise ValueError("Replay terminated before boss handoff")
                results[i] = dict(run=arch.episode(game, status, reason), matched=i in matched,
                                  choices=choices[i], suffix=hashes[i].hexdigest())
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            if i not in matched:
                if not boss(o) or handoff.digest_frame(o) != rows[i]["anchor"]:
                    raise ValueError(f"Boss handoff mismatch {game.seed}")
                matched.add(i)
            stable.hash_frame(hashes[i], o)
            live[i] = o
            if o.num_actions == 1:
                actions[i] = 0
            elif boss(o):
                active[i] = o
            else:
                frozen[i] = arch.public_position(o)
        if frozen:
            actions.update(zip(frozen, stable.greedy(g2, list(frozen.values()), Counter()), strict=True))
        if active and teacher is not None:
            for i, p in zip(active, teacher.probabilities(list(active.values())), strict=True):
                add_sample(samples, "teacher", games[i].seed, active[i], p)
                actions[i] = int(p.argmax())
        elif active:
            positions = [arch.public_position(o) for o in active.values()]
            actions.update(zip(active, stable.greedy(specialist, positions, Counter()), strict=True))
        for i, o in live.items():
            a = actions[i]
            if not 0 <= a < o.num_actions:
                raise ValueError("Illegal boss action")
            if boss(o):
                choices[i].append(a)
            hashes[i].update(a.to_bytes(4, "little"))
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    valid = {r["run"]["seed"] for r in results if r["run"]["outcome"] in arch.NORMAL}
    return results, [s for s in samples if s[0]["seed"] in valid]


def collect_batch(engines, seeds, g2, teacher):
    rows, obs = baseline(engines, seeds, g2, teacher is not None)
    if teacher is None:
        return dict(rows=rows)
    samples = []
    usable = [(i, o) for i, o in obs if rows[i]["run"]["outcome"] in arch.NORMAL]
    for j in range(0, len(usable), WIDTH):
        block = usable[j:j+WIDTH]
        for (i, o), p in zip(block, teacher.probabilities([o for _, o in block]), strict=True):
            add_sample(samples, "G2", seeds[i], o, p)
    selected = [r for r in rows if r["anchor"] and r["run"]["outcome"] in arch.NORMAL]
    other, extra = branch(engines, selected, g2, teacher=teacher) if selected else ([], [])
    return dict(rows=rows, teacher=other, corpus=arch.pack([], samples + extra))


def read_batch(path, seeds, reference):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if [r["run"]["seed"] for r in blob["rows"]] != seeds or reference != ("corpus" not in blob):
        raise ValueError("Unexpected archive split")
    return blob


def collect(part):
    args, g2, _, plan = prepare()
    args.out = ROOT / part
    seeds = PARTS[part]
    reference = part == "reference"
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        if not reference and arch.digest(args.teacher) != arch.TEACHER_SHA:
            raise ValueError("Unexpected teacher")
        teacher = None if reference else arch.audited_teacher(args)
        hashes, labels, done = {}, Counter(), 0
        arch.progress(args, part, 0, len(seeds))
        with arch.Engines(args, part, WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                block = seeds[j:j+WIDTH]
                path = args.out / f"{j:06d}.pt"
                if not path.exists():
                    combat.storage.save(path, collect_batch(engines, block, g2, teacher))
                blob = read_batch(path, block, reference)
                hashes[path.name] = arch.digest(path)
                if not reference:
                    labels.update(m["source"] for m in blob["corpus"]["meta"])
                done += len(block)
                arch.progress(args, part, done, len(seeds))
                print(part, done, "/", len(seeds), dict(labels), flush=True)
        report = dict(status="complete", hashes=hashes, labels=dict(labels))
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed archive")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=done, planned=done))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS, required=True)
    collect(parser.parse_args().part)
