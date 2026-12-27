"""Classify losses before Act 3 boss handoff by the final public decision of an exact rerun."""

from collections import Counter
from pathlib import Path

from scripts import local_boss_ppo_data as study
from scripts.local_boss_ppo_data import ROOT, WIDTH, arch, base, data, source


class LastDecision:
    def __init__(self, engines):
        self.engines = engines
        self.frames = {}
        self.last = {}

    def replace(self, i):
        self.engines.replace(i)

    def call(self, commands):
        for i in commands:
            if i in self.frames:
                obs = self.frames[i][0]
                room = int(obs.tok_feats[0, 14])
                self.last[i] = dict(act=int(obs.act)+1, floor=int(obs.floor), room=room,
                                    combat=bool(obs.in_combat), encounter=int(obs.header[16]))
        self.frames = self.engines.call(commands)
        return self.frames


def replay(engines, group, g2):
    observer = LastDecision(engines)
    batch, _ = data.stable.play(observer, [r["run"]["seed"] for r in group], g2)
    result = []
    for i, (r, run, trace) in enumerate(zip(group, batch["runs"], batch["traces"], strict=True)):
        if run != r["run"] or trace["trajectory"] != r["trajectory"]:
            raise ValueError(f"Loss rerun mismatch {run['seed']}")
        last = observer.last[i]
        boss = last["combat"] and last["room"] == 3
        result.append(dict(seed=run["seed"], trajectory=r["trajectory"], **last,
                           boss=data.handoff.vocab()[last["encounter"]] if boss else ""))
    return result


def main():
    args, g2, _, _, _, plan = study.prepare()
    args.out = ROOT / "loss-audit"
    losses = [r for part in study.PARTS for r in study.read_references(part, plan)
              if not r["anchor"] and r["run"]["outcome"] == "lost"]
    with source.running(args.out):
        base.bind(args.out, dict(plan, audit=arch.digest(Path(__file__)),
                                references={k: arch.digest(ROOT/k/"summary.json") for k in study.PARTS}))
        rows = []
        with arch.Engines(args, "losses", WIDTH) as engines:
            for i in range(0, len(losses), WIDTH):
                group = losses[i:i+WIDTH]
                path = args.out / f"{i:06d}.json"
                if not path.exists():
                    arch.write_json(path, replay(engines, group, g2))
                batch = arch.read(path)
                if [(r["seed"], r["trajectory"]) for r in batch] != [
                        (r["run"]["seed"], r["trajectory"]) for r in group]:
                    raise ValueError("Unexpected loss audit batch")
                rows.extend(batch)
                arch.progress(args, "losses", len(rows), len(losses))
                print(len(rows), "/", len(losses), flush=True)
        result = dict(status="complete", total=len(rows),
                      by_act={str(a): dict(Counter(r["boss"] or "other" for r in rows if r["act"] == a))
                              for a in (1, 2, 3)})
        arch.write_json(args.out / "summary.json", result)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(rows), planned=len(rows)))
        print(result)


if __name__ == "__main__":
    main()
