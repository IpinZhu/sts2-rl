"""Paired evaluation of distilled vs PPO Boss controllers, with identical G2 approach."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from scripts import train_local_boss_ppo as trainer
from scripts.local_boss_ppo_data import ROOT, PARTS, TEST, WIDTH, arch, base, data, frozen, source
from scripts.train_alphadefect_ppo import atomic_write


NAMES = ("Distilled", "PPO")


def directory(part):
    return ROOT / part.replace("ref", "eval")


def evaluate_batch(engines, cases, g2, initial, model):
    # Repeat G2 as a control for replay and numerical stability. Its wins do
    # not enter the primary contrast between the two final-fight policies.
    control, _ = data.branch(engines, cases, g2, specialist=g2)
    distill, _ = data.branch(engines, cases, g2, specialist=initial)
    candidate, _ = data.branch(engines, cases, g2, specialist=model)
    return [dict(anchor=ref["anchor"], control=a, Distilled=b, PPO=c)
            for ref, a, b, c in zip(cases, control, distill, candidate, strict=True)]


def eligible(ref):
    return bool(ref["anchor"]) and ref["run"]["outcome"] in arch.NORMAL


def paired_row(ref, pair):
    seed = ref["run"]["seed"]
    if not eligible(ref) or pair["anchor"] != ref["anchor"]:
        raise ValueError("Wrong boss entry")
    control = pair["control"]
    if not control["matched"] or control["run"] != ref["run"] or control["choices"] != ref["choices"]:
        raise ValueError(f"G2 control mismatch {seed}")
    a, b = (pair[k] for k in NAMES)
    for r in (a, b):
        if r["run"]["seed"] != seed or (r["run"]["outcome"] in arch.NORMAL and not r["matched"]):
            raise ValueError(f"Unverified treatment {seed}")
    outcomes = {k: pair[k]["run"]["outcome"] for k in NAMES}
    valid = all(v in arch.NORMAL for v in outcomes.values())
    changed = a["choices"] != b["choices"]
    if valid and not changed and (a["run"] != b["run"] or a["suffix"] != b["suffix"]):
        raise ValueError("Divergent result without a change of boss actions")
    return dict(seed=seed, boss=data.handoff.vocab()[ref["boss"]], G2=ref["run"]["outcome"], **outcomes,
                changed=changed, delta=int(outcomes["PPO"] == "won")-int(outcomes["Distilled"] == "won") if valid else None)


def merge(refs, pairs):
    expected = [r for r in refs if eligible(r)]
    decisions = [paired_row(r, p) for r, p in zip(expected, pairs, strict=True)]
    index = {r["seed"]: r for r in decisions}
    if len(index) != len(expected) or len({r["run"]["seed"] for r in refs}) != len(refs):
        raise ValueError("Duplicate seed")
    result = []
    for r in refs:
        seed, status = r["run"]["seed"], r["run"]["outcome"]
        if seed in index:
            result.append(index[seed])
        else:
            if status == "won":
                raise ValueError("Missing winning boss game")
            # A death before the handoff cannot depend on which specialist is used.
            shared = status if not r["anchor"] else "not_evaluated"
            result.append(dict(seed=seed, boss=data.handoff.vocab()[r["boss"]] if r["anchor"] else "",
                               G2=status, Distilled=shared, PPO=shared, changed=False,
                               delta=0 if shared == "lost" else None))
    return result


def effect(rows):
    complete = [r for r in rows if r["delta"] is not None]
    return dict(**data.prior.pilot.paired.effect([r["delta"] for r in complete], len(rows)),
                **{k: sum(r[k] == "won" for r in complete) for k in ("G2", *NAMES)},
                changed=sum(r["changed"] for r in complete))


def summarize(rows):
    fights = [r for r in rows if r["boss"]]
    groups = defaultdict(list)
    for r in fights:
        groups[r["boss"]].append(r)
    return dict(full=effect(rows), final_fights=effect(fights), by_boss={k: effect(g) for k, g in groups.items()},
                quarters=[effect(rows[i:i+1024]) for i in range(0, len(rows), 1024)],
                outcomes={k: dict(Counter(r[k] for r in rows)) for k in ("G2", *NAMES)},
                excluded=[r for r in rows if r["delta"] is None])


def check_direct(refs, pairs, runs):
    index = {p["control"]["run"]["seed"]: p for p in pairs}
    for ref, row in zip(refs, runs, strict=True):
        seed = ref["run"]["seed"]
        target = index[seed]["PPO"] if eligible(ref) else ref
        if (ref["anchor"] != row["anchor"] or target["run"] != row["run"]
                or target["choices"] != row["choices"]
                or (not ref["anchor"] and row["trajectory"] != ref["trajectory"])):
            raise ValueError(f"Direct controller mismatch {seed}")


def manifest(plan, part, fit):
    return dict(plan, part=part, model=fit["checkpoint_sha256"], reference=arch.digest(ROOT/part/"summary.json"),
                protocol=arch.digest(Path(__file__)), direct=arch.digest(Path(frozen.direct.__file__)),
                statistics=arch.digest(Path(data.prior.pilot.paired.__file__)))


def evaluate(args, g2, initial, model, plan, fit, part):
    args.out = directory(part)
    refs = trainer.study.read_references(part, plan)
    cases = [r for r in refs if eligible(r)]
    with source.running(args.out):
        base.bind(args.out, manifest(plan, part, fit))
        pairs, hashes = [], {}
        arch.progress(args, "paired-boss", 0, len(cases))
        with arch.Engines(args, "paired", WIDTH) as engines:
            for j in range(0, len(cases), WIDTH):
                block = cases[j:j+WIDTH]
                path = args.out / f"{j:06d}.json"
                batch = arch.read(path) if path.exists() else evaluate_batch(engines, block, g2, initial, model)
                for r, p in zip(block, batch, strict=True):
                    paired_row(r, p)
                if not path.exists():
                    arch.write_json(path, batch)
                pairs.extend(batch)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, "paired-boss", len(pairs), len(cases))
                print(part, len(pairs), "/", len(cases), flush=True)
            path = args.out / "direct.json"
            if not path.exists():
                runs = frozen.direct.play(engines, PARTS[part][:WIDTH], g2, model)
                check_direct(refs[:WIDTH], pairs, runs)
                arch.write_json(path, runs)
            check_direct(refs[:WIDTH], pairs, arch.read(path))
            hashes[path.name] = arch.digest(path)
        report = dict(status="complete", hashes=hashes, **summarize(merge(refs, pairs)))
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed comparison")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(cases), planned=len(cases)))


def finalize(plan, fit):
    rows, archives = [], {}
    for part in PARTS:
        folder = directory(part)
        if arch.read(folder / "manifest.json") != manifest(plan, part, fit):
            raise ValueError("Evaluation plan changed")
        refs = trainer.study.read_references(part, plan)
        hashes, pairs = {}, []
        for j in range(0, sum(map(eligible, refs)), WIDTH):
            path = folder / f"{j:06d}.json"
            hashes[path.name] = arch.digest(path)
            pairs.extend(arch.read(path))
        hashes["direct.json"] = arch.digest(folder / "direct.json")
        check_direct(refs[:WIDTH], pairs, arch.read(folder / "direct.json"))
        group = merge(refs, pairs)
        if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes, **summarize(group)):
            raise ValueError("Changed evaluation batch")
        rows.extend(group)
        archives[part] = arch.digest(folder / "summary.json")
    if ([r["seed"] for r in rows] != TEST or arch.digest(trainer.MODEL) != fit["checkpoint_sha256"]
            or arch.digest(frozen.training.MODEL) != frozen.BOSS_SHA or arch.digest(base.G2) != base.G2_SHA):
        raise ValueError("Invalid final weights or seed list")
    csv = ROOT / "pairs.csv"
    atomic_write(csv, lambda path: frozen.pilot.write_pairs(path, rows))
    result = dict(status="complete", plan=plan, training=fit, archives=archives,
                  pairs=arch.digest(csv), **summarize(rows))
    dest = ROOT / "summary.json"
    if dest.exists() and arch.read(dest) != result:
        raise ValueError("Changed final results")
    arch.write_json(dest, result)
    print(result["full"], result["final_fights"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    opt = parser.parse_args()
    args, g2, initial, _, _, plan = trainer.study.prepare()
    model, fit = trainer.load(plan)
    model.to(args.student_device)
    for part in [opt.part] if opt.part else PARTS:
        evaluate(args, g2, initial, model, plan, fit, part)
    if all((directory(part) / "summary.json").exists() for part in PARTS):
        with arch.run_lock(ROOT):
            finalize(plan, fit)
