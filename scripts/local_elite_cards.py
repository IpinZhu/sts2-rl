"""Independent whole-run diagnostics for elite combat and post-fight card selection."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts import confirm_local_act1_boss as prior
from scripts.confirm_local_act1_boss import WIDTH, arch, assert_disjoint, base, combat, data, early, frozen, source, study
from scripts.stable_g2 import greedy


ROOT = base.local.RUNS / "local-g2-v115-elite-cards-v1"
REFERENCE = "7cc01cad61fa7dff6e70b3d9b8bf4b7476ee82fc079fa79830c7de3540bf886d"
ARMS = ("Base", "Elite", "Cards")
SEEDS = [f"LZQE{i:06X}" for i in range(2048)]
PARTS = {"part0": SEEDS[:704], "part1": SEEDS[704:1376], "part2": SEEDS[1376:]}


def check_split(checkpoints, original):
    combat.confirm.check_split(checkpoints, original, SEEDS)
    assert_disjoint(SEEDS, prior.SEEDS, study.TRAIN, study.VALID, study.TEST, study.confirmed.SEEDS,
                    study.study.TRAIN, study.study.VALID, study.study.TEST, early.SEEDS, study.study.previous.TEST,
                    frozen.SEEDS, data.TRAIN, data.VALID, data.TEST, data.prior.SEEDS, combat.SEEDS, combat.TEST,
                    combat.confirm.SEEDS, combat.split.NEW, combat.split.pilot.TRAIN, combat.split.pilot.HOLDOUT)
    if sum(PARTS.values(), []) != SEEDS or len(SEEDS) != 2048 or any(len(s) % WIDTH for s in PARTS.values()):
        raise ValueError("Invalid trial schedule")


def prepare():
    args, g2, first, second, final, old = prior.prepare()
    report = prior.ROOT/"summary.json"
    if arch.digest(report) != REFERENCE or arch.read(report)["plan"] != old:
        raise ValueError("Unexpected frozen baseline")
    weights = dict(G2=base.G2, first=prior.pilot.training.MODEL,
                   second=study.confirmed.pilot.training.MODEL, final=frozen.training.MODEL)
    check_split({k: torch.load(p, map_location="cpu", weights_only=True) for k, p in weights.items()},
                arch.read(base.SOURCE/"dataset.json"))
    if arch.digest(args.teacher) != arch.TEACHER_SHA:
        raise ValueError("Unexpected teacher")
    args.prefix = "LZQ"
    plan = dict(schema="elite-cards-v1", prior=REFERENCE, weights={k: old[k] for k in weights},
                teacher=arch.TEACHER_SHA, teacher_rule="legal_argmax", game="v0.115.0", width=WIDTH,
                prefix="LZQE", count=len(SEEDS), arms=list(ARMS), tolerance=old["tolerance"],
                driver=arch.digest(Path(__file__)), observer=old["driver"], limit=6000,
                primary="paired whole-game wins vs Base on complete triples", correction="Holm two contrasts")
    return args, [g2, first, second, final], plan


def target(o, fights):
    if o.num_actions < 2:
        return None
    if o.in_combat:
        return "Elite" if o.act in (0, 1) and int(o.tok_feats[0, 14]) == 2 else None
    if (o.act == 0 and o.decision.name == "CARD_REWARD" and fights
            and fights[-1]["act"] == 1 and fights[-1]["floor"] == o.floor and "exit_hp" in fights[-1]):
        if not all(int(k) in (7, 8) for k in o.cand_ints[:, 0]):
            raise ValueError("Unexpected card reward action")
        return "Cards"
    return None


def play(engines, seeds, models, arm, teacher):
    if arm not in ARMS or (arm == "Base") != (teacher is None):
        raise ValueError("Wrong controller")
    env = prior.Observer(engines, len(seeds))
    games = [arch.Game(s) for s in seeds]
    rows = [dict(tape=[], targets=[], entries=[None]*3, teacher_steps=[]) for _ in seeds]
    replies = env.call({i: arch.request(s) for i, s in enumerate(seeds)})
    while replies:
        actions, live, groups, expert = {}, {}, defaultdict(dict), {}
        for i, (o, error) in replies.items():
            game, row = games[i], rows[i]
            status, reason = arch.outcome(o, error, game.decisions, 6000)
            arch.set_frame(game, o)
            if status:
                row["run"] = arch.episode(game, status, reason)
                if status == "engine_failed":
                    env.replace(i)
                continue
            arch.check_visible(o)
            live[i] = o
            boss = early.is_boss(o)
            if boss and row["entries"][o.act] is None:
                row["entries"][o.act] = early.entry(o, game.decisions)
            if o.num_actions == 1:
                actions[i] = 0
                continue
            which = target(o, env.fights[i])
            if which:
                row["targets"].append(dict(step=game.decisions, arm=which, act=int(o.act)+1,
                                           floor=int(o.floor), digest=data.handoff.digest_frame(o)))
            if which == arm:
                row["teacher_steps"].append(game.decisions)
                expert[i] = o
            else:
                groups[o.act+1 if boss else 0][i] = arch.public_position(o)
        if expert:
            probs = teacher.probabilities(list(expert.values()))
            actions.update((i, int(p.argmax())) for i, p in zip(expert, probs, strict=True))
        for idx, group in groups.items():
            choices = greedy(models[idx], list(group.values()), Counter())
            actions.update(zip(group, choices, strict=True))
        for i, o in live.items():
            a = actions[i]
            if not 0 <= a < o.num_actions:
                raise ValueError("Illegal action")
            row = rows[i]
            if row["targets"] and row["targets"][-1]["step"] == games[i].decisions:
                row["targets"][-1]["action_kind"] = int(o.cand_ints[a, 0])
            row["tape"].append(a)
            games[i].decisions += 1
        replies = env.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return env.attach(rows)


def validate(batch, seeds):
    if set(batch) != set(ARMS):
        raise ValueError("Incomplete arms")
    for arm, games in batch.items():
        if [g["run"]["seed"] for g in games] != seeds:
            raise ValueError("Unexpected opening")
        for parent, g in zip(batch["Base"], games, strict=True):
            run = g["run"]
            targets = {t["step"]: t for t in g["targets"]}
            if (len(g["tape"]) != run["decisions"] or len(targets) != len(g["targets"])
                    or any(t["arm"] not in ARMS[1:] or t["act"] not in (1, 2)
                           or not 0 <= t["step"] < run["decisions"]
                           or (t["arm"] == "Cards" and (t["act"] != 1 or t["action_kind"] not in (7, 8)))
                           for t in g["targets"])
                    or g["teacher_steps"] != [t["step"] for t in g["targets"] if t["arm"] == arm]
                    or (run["outcome"] == "won" and not all(g["entries"]))):
                raise ValueError("Malformed trajectory or intervention")
            if arm == "Base" or run["outcome"] not in arch.NORMAL or parent["run"]["outcome"] not in arch.NORMAL:
                continue
            step = next((j for j, (a, b) in enumerate(zip(parent["tape"], g["tape"])) if a != b), None)
            if step is None:
                if any(g[k] != parent[k] for k in parent if k != "teacher_steps"):
                    raise ValueError("Divergence without intervention")
            else:
                prev = next((t for t in parent["targets"] if t["step"] == step), None)
                if (step not in g["teacher_steps"] or not prev
                        or any(prev[k] != targets[step][k] for k in ("digest", "arm", "act", "floor"))):
                    raise ValueError(f"Unmatched first policy change {run['seed']} {arm} {step}")


def collect(args, models, plan, part):
    args.out, seeds = ROOT/part, PARTS[part]
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        teacher = arch.audited_teacher(args)
        hashes = {}
        arch.progress(args, "triples", 0, len(seeds))
        with arch.Engines(args, "direct", WIDTH) as engines:
            for i in range(0, len(seeds), WIDTH):
                path = args.out/f"{i:06d}.json"
                block = seeds[i:i+WIDTH]
                if path.exists():
                    batch = arch.read(path)
                else:
                    batch = {k: play(engines, block, models, k, None if k == "Base" else teacher) for k in ARMS}
                validate(batch, block)
                if not path.exists():
                    arch.write_json(path, batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "triples", i+WIDTH, len(seeds))
                print(part, i+WIDTH, "/", len(seeds), flush=True)
        dest = args.out/"summary.json"
        report = dict(status="complete", hashes=hashes, audit=arch.digest(args.out/"audit.json"))
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed archive")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, models, plan = prepare()
    for part in [opt.part] if opt.part else PARTS:
        collect(args, models, plan, part)
