"""Recompute all four policies directly from reset, without reading an action tape."""

from collections import Counter
from pathlib import Path

from scripts import local_early_boss as trial
from scripts.local_early_boss import ARMS, PARTS, ROOT, WIDTH, arch, base, data, greedy, source


TEACH = {"Base": (), "Act1": (0,), "Act2": (1,), "Both": (0, 1)}


def play(engines, seeds, g2, student, teacher):
    games = [arch.Game(seed) for seed in seeds for _ in ARMS]
    rows = [dict(tape=[], teacher_steps=[], entries=[None]*3) for _ in games]
    replies = engines.call({i: arch.request(g.seed) for i, g in enumerate(games)})
    while replies:
        live, actions, normal, final, expert = {}, {}, {}, {}, {}
        for i, (o, error) in replies.items():
            g, row = games[i], rows[i]
            status, reason = arch.outcome(o, error, g.decisions, 6000)
            arch.set_frame(g, o)
            if status:
                if status not in arch.NORMAL:
                    raise RuntimeError(f"Unfinished direct check {g.seed}: {reason}")
                row["run"] = arch.episode(g, status, reason)
                continue
            arch.check_visible(o)
            live[i] = o
            is_boss = bool(o.in_combat and int(o.tok_feats[0, 14]) == 3)
            if is_boss and not row["entries"][o.act]:
                row["entries"][o.act] = trial.entry(o, g.decisions)
            if o.num_actions == 1:
                actions[i] = 0
            elif is_boss and o.act in TEACH[ARMS[i % len(ARMS)]]:
                expert[i] = o
                row["teacher_steps"].append(g.decisions)
            elif data.boss(o):
                final[i] = arch.public_position(o)
            else:
                normal[i] = arch.public_position(o)
        for model, group in ((g2, normal), (student, final)):
            if group:
                actions.update(zip(group, greedy(model, list(group.values()), Counter()), strict=True))
        if expert:
            for i, p in zip(expert, teacher.probabilities(list(expert.values())), strict=True):
                actions[i] = int(p.argmax())
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Illegal action")
            games[i].decisions += 1
            rows[i]["tape"].append(actions[i])
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return {arm: rows[i::len(ARMS)] for i, arm in enumerate(ARMS)}


def compare(original, direct):
    differences = []
    for arm in ARMS:
        for a, b in zip(original[arm], direct[arm], strict=True):
            if a["run"]["seed"] != b["run"]["seed"]:
                raise ValueError("Direct check seed mismatch")
            changed = [key for key in ("tape", "teacher_steps", "entries", "run") if a[key] != b[key]]
            if changed:
                offset = next((i for i, (x, y) in enumerate(zip(a["tape"], b["tape"])) if x != y), None)
                differences.append(dict(seed=a["run"]["seed"], arm=arm, changed=changed, step=offset,
                                        teacher=offset in b["teacher_steps"],
                                        changed_outcome=a["run"]["outcome"] != b["run"]["outcome"]))
    return differences


def main():
    args, g2, student, plan = trial.prepare()
    args.out = ROOT / "direct"
    with source.running(args.out):
        refs = {}
        for part in PARTS:
            folder = ROOT / part
            if arch.read(folder/"manifest.json") != dict(plan, part=part):
                raise ValueError("Wrong study")
            refs[part] = arch.digest(folder/"000000.json")
        base.bind(args.out, dict(plan, direct=arch.digest(Path(__file__)), references=refs))
        teacher = arch.audited_teacher(args)
        differences = []
        n = WIDTH//len(ARMS)
        with arch.Engines(args, "direct", WIDTH) as engines:
            for j, (part, seeds) in enumerate(PARTS.items()):
                path = args.out / (part+".json")
                if not path.exists():
                    results = {k: [] for k in ARMS}
                    for i in range(0, WIDTH, n):
                        batch = play(engines, seeds[i:i+n], g2, student, teacher)
                        for k in ARMS:
                            results[k].extend(batch[k])
                        arch.progress(args, "direct", j*WIDTH+i+n, len(PARTS)*WIDTH)
                    arch.write_json(path, results)
                original = arch.read(ROOT/part/"000000.json")
                trial.validate(original, seeds[:WIDTH])
                differences.extend(compare(original, arch.read(path)))
                print(part, differences, flush=True)
        arch.write_json(args.out/"summary.json", dict(status="complete", differences=differences,
                        games=len(PARTS)*WIDTH*len(ARMS), hashes={k: arch.digest(args.out/(k+".json")) for k in PARTS}))
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(PARTS)*WIDTH,
                                                       planned=len(PARTS)*WIDTH))


if __name__ == "__main__":
    main()
