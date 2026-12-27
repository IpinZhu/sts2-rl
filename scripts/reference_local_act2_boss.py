"""Independent test openings, with only frozen G2 and the final Boss student."""

from scripts.collect_local_act2_boss import EVAL, ROOT, WIDTH, arch, base, early, prepare, source


def folder(part):
    return ROOT / part.replace("eval", "ref")


def validate(rows, seeds):
    if ([r["run"]["seed"] for r in rows] != seeds or any(r["teacher_steps"] for r in rows)
            or any(len(r["tape"]) != r["run"]["decisions"] for r in rows)
            or any(r["run"]["outcome"] == "won" and not all(r["entries"]) for r in rows)):
        raise ValueError("Invalid baseline")


def read(part, plan):
    path = folder(part)
    if arch.read(path/"manifest.json") != dict(plan, reference=part):
        raise ValueError("Unexpected reference plan")
    rows, hashes = [], {}
    for i in range(0, len(EVAL[part]), WIDTH):
        f = path/f"{i:06d}.json"
        hashes[f.name] = arch.digest(f)
        rows.extend(arch.read(f))
    validate(rows, EVAL[part])
    if arch.read(path/"summary.json") != dict(status="complete", hashes=hashes):
        raise ValueError("Changed reference")
    return rows


def main():
    args, g2, final, plan = prepare()
    for part, seeds in EVAL.items():
        args.out = folder(part)
        with source.running(args.out):
            base.bind(args.out, dict(plan, reference=part))
            hashes = {}
            arch.progress(args, "baseline", 0, len(seeds))
            with arch.Engines(args, "base", WIDTH) as engines:
                for i in range(0, len(seeds), WIDTH):
                    block = seeds[i:i+WIDTH]
                    path = args.out/f"{i:06d}.json"
                    if not path.exists():
                        starts = [dict(seed=s, entries=[], tape=[]) for s in block]
                        rows = early.play(engines, starts, g2, final)
                        validate(rows, block)
                        arch.write_json(path, rows)
                    validate(arch.read(path), block)
                    hashes[path.name] = arch.digest(path)
                    arch.progress(args, "baseline", i+len(block), len(seeds))
                    print(part, i+len(block), flush=True)
            report = dict(status="complete", hashes=hashes)
            dest = args.out/"summary.json"
            if dest.exists() and arch.read(dest) != report:
                raise ValueError("Changed reference")
            arch.write_json(dest, report)
            arch.write_json(args.out/"progress.json", dict(status="complete", completed=len(seeds), planned=len(seeds)))


if __name__ == "__main__":
    main()
