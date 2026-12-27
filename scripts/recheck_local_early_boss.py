"""Recompute student actions from reset with only the original teacher decisions fixed."""

from collections import Counter
from pathlib import Path

import numpy as np

from scripts import check_local_early_boss as direct
from scripts import local_early_boss as trial
from scripts.local_early_boss import ARMS, PARTS, ROOT, WIDTH, arch, base, source


def first_change(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def candidate(obs, choice):
    kind, a, b, token, reserved = map(int, obs.cand_ints[choice])
    def features(j):
        return None if j < 0 else (obs.tok_ints[j].tolist(), obs.tok_feats[j].tolist())
    return (kind, features(a), features(b), token, reserved, obs.cand_feats[choice].tolist())


class FixedActions:
    """Adapter for the independent runner. Only recorded early boss decisions are supplied."""

    def __init__(self, engines, records, alternate, teacher):
        self.engines, self.teacher = engines, teacher
        self.expected = [{i: row["tape"][i] for i in row["teacher_steps"]} for row in records]
        self.changes = {}
        self.probes = []
        self.step = -1
        for lane, (a, b) in enumerate(zip(records, alternate, strict=True)):
            j = first_change(a["tape"], b["tape"])
            if j is not None:
                if j not in self.expected[lane] or j not in b["teacher_steps"]:
                    raise ValueError("Mismatch outside teacher control")
                self.changes[lane, j] = b["tape"][j]

    def call(self, commands):
        self.step += 1
        replies = self.engines.call(commands)
        self.indices = {id(o): i for i, (o, _) in replies.items()}
        return replies

    def probabilities(self, observations):
        result = []
        for obs in observations:
            i = self.indices[id(obs)]
            action = self.expected[i].pop(self.step)
            if not 0 <= action < obs.num_actions:
                raise ValueError("Invalid recorded action")
            other = self.changes.pop((i, self.step), None)
            if other is not None:
                # At the first disagreement the two histories are still identical.
                p, = self.teacher.probabilities([obs])
                self.probes.append(dict(lane=i, step=self.step, original=action, alternate=other,
                    kind=int(obs.cand_ints[action, 0]), same_features=candidate(obs, action)==candidate(obs, other),
                    gap=float(abs(p[action]-p[other])), top_gap=float(p.max()-min(p[action], p[other]))))
            fixed = np.zeros(obs.num_actions)
            fixed[action] = 1
            result.append(fixed)
        return result


def verify(engines, seeds, g2, student, teacher, primary, alternate):
    n = WIDTH//len(ARMS)
    probes = []
    for j in range(0, WIDTH, n):
        def lanes(batch):
            return [batch[k][i] for i in range(j, j+n) for k in ARMS]
        fixed = FixedActions(engines, lanes(primary), lanes(alternate), teacher)
        rows = direct.play(fixed, seeds[j:j+n], g2, student, fixed)
        expected = {k: primary[k][j:j+n] for k in ARMS}
        differences = direct.compare(expected, rows)
        if any(fixed.expected) or fixed.changes or differences:
            raise ValueError(f"Recorded teacher replay mismatch {differences[:2]}")
        for item in fixed.probes:
            lane = item["lane"]
            probes.append(dict(seed=seeds[j+lane//len(ARMS)], arm=ARMS[lane%len(ARMS)], **item))
        print(seeds[j], len(probes), flush=True)
    return probes


def main():
    args, g2, student, plan = trial.prepare()
    args.out = ROOT/"fixed"
    d = ROOT/"direct"
    main_report, checks = (arch.read(p/"summary.json") for p in (ROOT, d))
    if main_report["plan"] != plan or checks["status"] != "complete":
        raise ValueError("Unverified references")
    with source.running(args.out):
        base.bind(args.out, dict(plan, recheck=arch.digest(Path(__file__)), direct=arch.digest(Path(direct.__file__)),
                                results=arch.digest(ROOT/"summary.json"), check=arch.digest(d/"summary.json")))
        teacher = arch.audited_teacher(args)
        all_probes = []
        with arch.Engines(args, "fixed", WIDTH) as engines:
            for part, seeds in PARTS.items():
                p = ROOT/part
                if (arch.digest(p/"summary.json") != main_report["archives"][part]
                        or arch.digest(p/"000000.json") != arch.read(p/"summary.json")["hashes"]["000000.json"]
                        or arch.digest(d/(part+".json")) != checks["hashes"][part]):
                    raise ValueError("Changed verification sample")
                primary, alternate = arch.read(p/"000000.json"), arch.read(d/(part+".json"))
                trial.validate(primary, seeds[:WIDTH])
                probes = verify(engines, seeds, g2, student, teacher, primary, alternate)
                all_probes.extend(probes)
                arch.write_json(args.out/(part+".json"), probes)
        if len(all_probes) != len(checks["differences"]):
            raise ValueError("Incomplete diagnostics")
        report = dict(status="complete", games=checks["games"], first_changes=len(all_probes),
                      same_features=sum(r["same_features"] for r in all_probes),
                      kinds=dict(Counter(str(r["kind"]) for r in all_probes)),
                      max_top_gap=max((r["top_gap"] for r in all_probes), default=None))
        arch.write_json(args.out/"summary.json", report)
        arch.write_json(args.out/"progress.json", dict(status="complete", completed=report["games"], planned=report["games"]))
        print(report)


if __name__ == "__main__":
    main()
