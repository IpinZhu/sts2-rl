"""Direct whole-game evaluation of the G2 and all three boss students without a teacher."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts import analyze_local_early_boss as stats
from scripts import reference_local_act1_boss as reference
from scripts import train_local_act1_boss as training
from scripts.collect_local_act1_boss import EVAL, ROOT, TEST, WIDTH, arch, base, early, eligible, frozen, confirmed, study, prepare, source
from scripts.stable_g2 import greedy
from scripts.train_alphadefect_ppo import atomic_write


def play(engines, seeds, g2, first, second, final):
    games = [arch.Game(s) for s in seeds]
    rows = [dict(tape=[], entries=[None]*3, specialist_steps=[]) for _ in seeds]
    replies = engines.call({i: arch.request(s) for i, s in enumerate(seeds)})
    while replies:
        actions, live, main, act1, act2, act3 = {}, {}, {}, {}, {}, {}
        for i, (obs, error) in replies.items():
            g, row = games[i], rows[i]
            status, reason = arch.outcome(obs, error, g.decisions, 6000)
            arch.set_frame(g, obs)
            if status:
                row["run"] = arch.episode(g, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            live[i] = obs
            boss = early.is_boss(obs)
            if boss and not row["entries"][obs.act]:
                row["entries"][obs.act] = early.entry(obs, g.decisions)
            if obs.num_actions == 1:
                actions[i] = 0
            elif eligible(obs):
                row["specialist_steps"].append(g.decisions)
                act1[i] = arch.public_position(obs)
            elif study.eligible(obs):
                act2[i] = arch.public_position(obs)
            elif boss and obs.act == 2:
                act3[i] = arch.public_position(obs)
            else:
                main[i] = arch.public_position(obs)
        for policy, group in ((g2, main), (first, act1), (second, act2), (final, act3)):
            if group:
                actions.update(zip(group, greedy(policy, list(group.values()), Counter()), strict=True))
        for i, obs in live.items():
            if not 0 <= actions[i] < obs.num_actions:
                raise ValueError("Illegal action")
            rows[i]["tape"].append(actions[i])
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return rows


def pair(a, b):
    seed = a["run"]["seed"]
    if seed != b["run"]["seed"] or len(b["tape"]) != b["run"]["decisions"]:
        raise ValueError("Unpaired game")
    valid = all(r["run"]["outcome"] in arch.NORMAL for r in (a, b))
    changed = a["tape"] != b["tape"]
    entry = a["entries"][0]
    if valid:
        if a["entries"][0] != b["entries"][0] or (not entry and b["specialist_steps"]):
            raise ValueError(f"Different opening or boss entry {seed}")
        if changed:
            first = next((j for j, (x, y) in enumerate(zip(a["tape"], b["tape"])) if x != y), None)
            if first is None or not entry or first < entry["index"] or first not in b["specialist_steps"]:
                raise ValueError(f"First change outside the first boss fight {seed}")
        elif a["run"] != b["run"] or a["entries"] != b["entries"]:
            raise ValueError(f"Divergence without a policy change {seed}")
        if b["run"]["outcome"] == "won" and not all(b["entries"]):
            raise ValueError("Invalid winning trajectory")
    row = dict(seed=seed, valid=valid, Base_boss1=entry["encounter"] if entry else "",
               Act1_changed=changed, specialist_steps=len(b["specialist_steps"]))
    for arm, r in (("Base", a), ("Act1", b)):
        run = r["run"]
        row[arm] = run["outcome"]
        row[arm+"_reason"] = run["reason"]
        row[arm+"_act"] = run["act"]+1
        row[arm+"_floor"] = run["floor"]
        row[arm+"_final"] = r["entries"][2]["encounter"] if r["entries"][2] else ""
    return row


def summarize(rows):
    common = [r for r in rows if r["valid"]]
    def reached(n):
        advanced = {k: sum(r[k+"_act"] >= n for r in common) for k in ("Base", "Act1")}
        values = [int(r["Act1_act"] >= n)-int(r["Base_act"] >= n) for r in common]
        return dict(**stats.effect(values, len(rows)), control=advanced["Base"], treatment=advanced["Act1"])

    return dict(full=stats.compare(rows, "Base", "Act1"),
                act2=reached(2), act3=reached(3),
                handoff=stats.handoff(rows, "Act1"),
                final={k: sum(bool(r[k+"_final"]) for r in common) for k in ("Base", "Act1")},
                outcomes={k: dict(Counter(r[k] for r in rows)) for k in ("Base", "Act1")},
                excluded=[r for r in rows if not r["valid"]])


def manifest(part, plan, fit):
    return dict(plan, part=part, model=fit["checkpoint_sha256"], runtime_teacher=False,
                runner=arch.digest(Path(__file__)),
                stats=arch.digest(Path(stats.__file__)), reader=arch.digest(Path(reference.__file__)))


def evaluate(args, g2, first, second, final, plan, fit, part):
    args.out = ROOT/part
    seeds = EVAL[part]
    with source.running(args.out):
        base.bind(args.out, manifest(part, plan, fit))
        hashes = {}
        arch.progress(args, "direct", 0, len(seeds))
        with arch.Engines(args, "student", WIDTH) as engines:
            for j in range(0, len(seeds), WIDTH):
                path = args.out/f"{j:06d}.json"
                block = seeds[j:j+WIDTH]
                batch = arch.read(path) if path.exists() else play(engines, block, g2, first, second, final)
                if [r["run"]["seed"] for r in batch] != block:
                    raise ValueError("Changed batch seeds")
                if not path.exists():
                    arch.write_json(path, batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "direct", j+len(block), len(seeds))
                print(part, j+len(block), flush=True)
        report = dict(status="complete", hashes=hashes)
        dest = args.out/"summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed evaluation")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


def finalize(plan, fit):
    rows, hashes = [], {}
    for part in EVAL:
        path = ROOT/part
        if arch.read(path/"manifest.json") != manifest(part, plan, fit):
            raise ValueError("Different evaluation weights")
        refs, batch, files = reference.read(part, plan), [], {}
        for i in range(0, len(refs), WIDTH):
            f = path/f"{i:06d}.json"
            files[f.name] = arch.digest(f)
            batch.extend(pair(a, b) for a, b in zip(refs[i:i+WIDTH], arch.read(f), strict=True))
        if arch.read(path/"summary.json") != dict(status="complete", hashes=files):
            raise ValueError("Changed evaluation archive")
        rows.extend(batch)
        hashes[part] = arch.digest(path/"summary.json")
        hashes[reference.folder(part).name] = arch.digest(reference.folder(part)/"summary.json")
    if ([r["seed"] for r in rows] != TEST or arch.digest(base.G2) != plan["init"]
            or arch.digest(frozen.training.MODEL) != plan["final"]
            or arch.digest(confirmed.pilot.training.MODEL) != plan["second"]
            or arch.digest(training.MODEL) != fit["checkpoint_sha256"]):
        raise ValueError("Changed weights or test split")
    csv, dest = ROOT/"pairs.csv", ROOT/"summary.json"
    atomic_write(csv, lambda p: frozen.pilot.write_pairs(p, rows))
    report = dict(status="complete", plan=plan, training=fit, hashes=hashes, pairs=arch.digest(csv),
                  quarters=[stats.compare(rows[i:i+512], "Base", "Act1") for i in range(0, len(rows), 512)],
                  **summarize(rows))
    if dest.exists() and arch.read(dest) != report:
        raise ValueError("Changed results")
    arch.write_json(dest, report)
    print(report["full"], report["act3"])


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--part", choices=EVAL)
    mode.add_argument("--summarize", action="store_true", help="Verify and pair the two completed cohorts")
    mode.add_argument("--seed", help="Play one game directly with the four frozen networks")
    opt = parser.parse_args()
    args, g2, second, final, plan = prepare()
    first, fit = training.load(plan)
    first.to(args.student_device)
    if opt.seed:
        args.out = ROOT/("single-"+sha256(opt.seed.encode()).hexdigest()[:16])
        with source.running(args.out), arch.Engines(args, "student", 1) as engines:
            row, = play(engines, [opt.seed], g2, first, second, final)
            arch.write_json(args.out/"result.json", row)
            print(row["run"])
        return
    if not opt.summarize:
        for part in [opt.part] if opt.part else EVAL:
            evaluate(args, g2, first, second, final, plan, fit, part)
    if opt.summarize or all((folder/"summary.json").exists() for k in EVAL for folder in (ROOT/k, reference.folder(k))):
        with arch.run_lock(ROOT):
            finalize(plan, fit)


if __name__ == "__main__":
    main()
