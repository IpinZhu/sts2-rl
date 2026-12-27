"""Run the G2 + Boss pair from reset with no teacher, stored actions or search."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256

from scripts import train_local_boss_distill as training
from scripts.collect_local_boss_distill import ROOT, WIDTH, TEST, arch, base, boss, handoff, source, stable


def play(engines, seeds, g2, student):
    games = [arch.Game(s) for s in seeds]
    hashes = [sha256() for _ in seeds]
    results = [dict(anchor=None, choices=[]) for _ in seeds]
    replies = engines.call({i: arch.request(s) for i, s in enumerate(seeds)})
    while replies:
        live, actions, normal, final = {}, {}, {}, {}
        for i, (o, error) in replies.items():
            g = games[i]
            status, reason = arch.outcome(o, error, g.decisions, 6000)
            arch.set_frame(g, o)
            if status:
                results[i].update(run=arch.episode(g, status, reason), trajectory=hashes[i].hexdigest())
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            live[i] = o
            stable.hash_frame(hashes[i], o)
            if boss(o) and results[i]["anchor"] is None:
                results[i]["anchor"] = handoff.digest_frame(o)
            if o.num_actions == 1:
                actions[i] = 0
            elif boss(o):
                final[i] = arch.public_position(o)
            else:
                normal[i] = arch.public_position(o)
        for model, positions in ((g2, normal), (student, final)):
            if positions:
                actions.update(zip(positions, stable.greedy(model, list(positions.values()), Counter()), strict=True))
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Illegal action")
            if boss(o):
                results[i]["choices"].append(actions[i])
            hashes[i].update(actions[i].to_bytes(4, "little"))
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return results


def check(rows, plan):
    # Read the reference only after play. Never expose its actions to either model.
    summary = arch.read(ROOT / "summary.json")
    refs = {r["run"]["seed"]: r for batch in training.verified_batches("reference", plan) for r in batch["rows"]}
    variants = {}
    for key, digest in summary["hashes"].items():
        path = ROOT / "evaluation" / key
        if arch.digest(path) != digest:
            raise ValueError("Changed paired archive")
        variants.update({r["seed"]: r["candidate"] for r in arch.read(path)})
    for row in rows:
        seed = row["run"]["seed"]
        ref = refs[seed]
        expected = variants.get(seed, ref)
        if (row["anchor"] != ref["anchor"] or row["run"] != expected["run"]
                or row["choices"] != expected["choices"]
                or (not ref["anchor"] and row["trajectory"] != ref["trajectory"])):
            raise ValueError(f"End-to-end disagreement {seed}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", help="Play one seed instead of verifying the first 64 test games")
    opt = parser.parse_args()
    args, g2, _, plan = training.data.prepare()
    student, fit = training.load(plan)
    student = student.to(args.student_device)
    seeds = [opt.seed] if opt.seed else TEST[:64]
    name = "single-" + sha256(opt.seed.encode()).hexdigest()[:16] if opt.seed else "direct"
    args.out = ROOT / name
    with source.running(args.out):
        base.bind(args.out, dict(seeds=seeds, g2=base.G2_SHA, boss=fit["checkpoint_sha256"]))
        rows = []
        with arch.Engines(args, "direct", min(len(seeds), WIDTH)) as engines:
            for j in range(0, len(seeds), WIDTH):
                arch.progress(args, "direct", j, len(seeds))
                rows.extend(play(engines, seeds[j:j+WIDTH], g2, student))
        if not opt.seed:
            check(rows, plan)
        summary = dict(status="complete", verified=not opt.seed, runs=len(rows),
                       outcomes=dict(Counter(r["run"]["outcome"] for r in rows)),
                       bosses=sum(r["anchor"] is not None for r in rows))
        arch.write_json(args.out / "summary.json", dict(summary, rows=rows))
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))
        print(summary, flush=True)


if __name__ == "__main__":
    main()
