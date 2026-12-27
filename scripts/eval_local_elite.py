"""Paired, teacher-free full games for the elite student and frozen three-boss baseline."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts import collect_local_elite as corpus
from scripts import train_local_elite as training
from scripts.analyze_local_elite_cards import first_elite
from scripts.collect_local_elite import ROOT, WIDTH, arch, base, frozen, prior, source
from scripts.train_alphadefect_ppo import atomic_write


SCHEDULE = {"pilot": corpus.TEST, "confirm": corpus.CONFIRM}
ARMS = ("Base", "Elite")


def partitions(phase):
    seeds = SCHEDULE[phase]
    n = 22*WIDTH if phase == "pilot" else 43*WIDTH
    return {f"part{i}": seeds[i*n:(i+1)*n] for i in range(3)}


def prepare(phase):
    args, models, plan = corpus.prepare()
    student, fit = training.load(plan)
    protocol = dict(schema="elite-eval-v1", model=fit["checkpoint_sha256"],
                    training=arch.digest(training.OUT/"summary.json"), weights=plan["weights"],
                    scope=plan["scope"], width=WIDTH, teacher=False, primary=plan["primary"],
                    tolerance=plan["tolerance"], driver=arch.digest(Path(__file__)),
                    controller=plan["driver"], phase=phase, count=len(SCHEDULE[phase]))
    if phase == "confirm":
        path = ROOT/"pilot"/"summary.json"
        pilot = arch.read(path)
        if (pilot["status"] != "complete" or pilot["plan"] != dict(protocol, phase="pilot", count=len(corpus.TEST))
                or not qualifies(pilot["full"]) or pilot["pairs"] != arch.digest(path.parent/"pairs.csv")):
            raise ValueError("Pilot result does not support frozen confirmation")
        protocol.update(pilot=arch.digest(path))
    return args, models, student.to(args.student_device), protocol


def qualifies(effect):
    return effect["complete_pairs"] > 0 and effect["delta_pp"] > 0 and effect["exact_p_two_sided"] < 0.05


def run_batch(engines, seeds, models, student):
    result = {}
    for arm in ARMS:
        observer = prior.Observer(engines, len(seeds))
        rows, samples = corpus.play(observer, seeds, models, student=student if arm == "Elite" else None)
        if samples:
            raise ValueError("Unexpected teacher labels")
        result[arm] = observer.attach(rows)
    return result


def pairs(batch, seeds):
    rows = []
    for a, b, seed in zip(batch["Base"], batch["Elite"], seeds, strict=True):
        valid = corpus.check_pair(a, b, seed, arch.NORMAL)
        row = dict(seed=seed, valid=valid, changed=a["tape"] != b["tape"], specialist_steps=len(b["elite"]))
        if valid:
            row.update(first_elite(a, b))
        else:
            row.update(first_elite_act=None, Base_first_loss=None, Elite_first_loss=None)
        for k, g in zip(ARMS, (a, b)):
            run = g["run"]
            row[k] = run["outcome"]
            row[k+"_act"] = run["act"]+1
            row[k+"_floor"] = run["floor"]
            row[k+"_reason"] = run["reason"]
            row[k+"_room"] = g["last_room"]
            row[k+"_final"] = bool(g["entries"][2])
            for act in (1, 2):
                elites = [f for f in g["fights"] if f["act"] == act and f["room"] == 2]
                row[f"{k}_elite{act}"] = len(elites)
                row[f"{k}_loss{act}"] = sum(f["hp"]-f["exit_hp"] for f in elites) if valid else None
        rows.append(row)
    return rows


def compare(rows, act=None):
    common = [r for r in rows if r["valid"]]
    def values(k):
        return [int(r[k+"_act"] >= act if act else r[k] == "won") for r in common]
    a, b = map(values, ARMS)
    return dict(prior.pilot.stats.effect([y-x for x, y in zip(a, b)], len(rows)), control=sum(a), treatment=sum(b))


def summarize(rows):
    valid = [r for r in rows if r["valid"]]
    first = [r for r in valid if r["first_elite_act"]]
    def arm(k):
        def fight(act):
            count = sum(r[f"{k}_elite{act}"] for r in valid)
            loss = sum(r[f"{k}_loss{act}"] for r in valid)
            deaths = sum(r[k] == "lost" and r[k+"_act"] == act and r[k+"_room"] == 2 for r in valid)
            return dict(fights=count, deaths=deaths, net_loss=loss, per_fight=loss/count if count else None)
        return dict(elite1=fight(1), elite2=fight(2), final=sum(r[k+"_final"] for r in valid),
                    first_loss=mean(r[k+"_first_loss"] for r in first) if first else None)
    width = max(1, len(rows)//4)
    return dict(full=compare(rows), act2=compare(rows, 2), act3=compare(rows, 3),
                quarters=[compare(rows[i:i+width]) for i in range(0, len(rows), width)],
                excluded=[r for r in rows if not r["valid"]],
                outcomes={k: dict(Counter(r[k] for r in rows)) for k in ARMS},
                reached=len(first), changed=sum(r["changed"] for r in valid),
                steps=sum(r["specialist_steps"] for r in valid), metrics={k: arm(k) for k in ARMS})


def collect(args, models, student, plan, part):
    phase = plan["phase"]
    seeds, args.out = partitions(phase)[part], ROOT/phase/part
    with source.running(args.out):
        base.bind(args.out, dict(plan, part=part))
        hashes = {}
        arch.progress(args, "paired", 0, len(seeds))
        with arch.Engines(args, "games", WIDTH) as engines:
            for i in range(0, len(seeds), WIDTH):
                path, block = args.out/f"{i:06d}.json", seeds[i:i+WIDTH]
                batch = arch.read(path) if path.exists() else run_batch(engines, block, models, student)
                pairs(batch, block)
                if not path.exists():
                    arch.write_json(path, batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired", i+WIDTH, len(seeds))
                print(phase, part, i+WIDTH, "/", len(seeds), flush=True)
        report = dict(status="complete", hashes=hashes)
        dest = args.out/"summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed archive")
        arch.write_json(dest, report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


def finalize(plan):
    phase = plan["phase"]
    out = ROOT/phase
    rows, archives = [], {}
    for part, seeds in partitions(phase).items():
        folder = out/part
        if arch.read(folder/"manifest.json") != dict(plan, part=part):
            raise ValueError("Different evaluation protocol")
        hashes = {}
        for i in range(0, len(seeds), WIDTH):
            path = folder/f"{i:06d}.json"
            hashes[path.name] = arch.digest(path)
            rows.extend(pairs(arch.read(path), seeds[i:i+WIDTH]))
        if arch.read(folder/"summary.json") != dict(status="complete", hashes=hashes):
            raise ValueError("Changed evaluation input")
        archives[part] = arch.digest(folder/"summary.json")
    if ([r["seed"] for r in rows] != SCHEDULE[phase] or arch.digest(training.MODEL) != plan["model"]
            or arch.digest(training.OUT/"summary.json") != plan["training"]):
        raise ValueError("Changed seeds or weights")
    csv, dest = out/"pairs.csv", out/"summary.json"
    atomic_write(csv, lambda p: frozen.pilot.write_pairs(p, rows))
    report = dict(status="complete", plan=plan, archives=archives, pairs=arch.digest(csv), **summarize(rows))
    if dest.exists() and arch.read(dest) != report:
        raise ValueError("Different final report")
    arch.write_json(dest, report)
    print(report["full"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SCHEDULE, default="pilot")
    parser.add_argument("--part", choices=partitions("pilot"))
    parser.add_argument("--summarize", action="store_true")
    opt = parser.parse_args()
    args, models, student, plan = prepare(opt.phase)
    parts = partitions(opt.phase)
    if not opt.summarize:
        for part in [opt.part] if opt.part else parts:
            collect(args, models, student, plan, part)
    if opt.summarize or all((ROOT/opt.phase/k/"summary.json").exists() for k in parts):
        with arch.run_lock(ROOT/opt.phase):
            finalize(plan)
