"""Isolate the first turn of the previously measured public teacher handoff."""

from collections import Counter
from pathlib import Path

import numpy as np

from scripts import eval_local_boss_handoff as study
from scripts.eval_local_boss_handoff import arch, audit, base, confirm, source, stable


LEGACY = "6aa4b246f9a6229eb9cbec8b373ce9978635598eaa52eaa76c56e0e40e119ccc"
OUT = audit.ROOT / "opening-verified"


class FirstTurnTape:
    """Capture the teacher's actual legal index in the original full-fight batch."""

    def __init__(self, teacher):
        self.teacher = teacher
        self.tape = {}
        self.read_only = False

    def probabilities(self, observations):
        if self.read_only:
            result = []
            for o in observations:
                a = self.tape[study.digest_frame(o)]
                p = np.zeros(o.num_actions)
                p[a] = 1
                result.append(p)
            return result
        probs = self.teacher.probabilities(observations)
        for o, p in zip(observations, probs, strict=True):
            if int(o.tok_feats[0, 9]) == 1:
                a = int(np.argmax(p))
                if self.tape.setdefault(study.digest_frame(o), a) != a:
                    raise ValueError("Inconsistent choices on the same public frame")
        return probs


class Opening:
    def __init__(self, teacher, g2):
        self.teacher, self.g2 = teacher, g2

    def probabilities(self, observations):
        # The handoff driver queries only multi-action decisions in the final fight.
        opening = [i for i, o in enumerate(observations) if int(o.tok_feats[0, 9]) == 1]
        later = [i for i in range(len(observations)) if i not in opening]
        out = [None] * len(observations)
        if opening:
            probs = self.teacher.probabilities([observations[i] for i in opening])
            for i, p in zip(opening, probs, strict=True):
                out[i] = p
        if later:
            choices = stable.greedy(self.g2, [arch.public_position(observations[i]) for i in later], Counter())
            for i, a in zip(later, choices, strict=True):
                out[i] = np.zeros(observations[i].num_actions)
                out[i][a] = 1
        return out


def first_turn(row):
    return [a for a in row["actions"] if a["turn"] == 1]


def matched(batch, reference):
    return len(batch) == len(reference) and all(
        x["reference"] == y["reference"] and x["anchor"] == y["anchor"]
        and first_turn(x) and first_turn(x) == first_turn(y) for x, y in zip(batch, reference))


def run():
    args, g2, _, plan = confirm.prepare()
    teacher_dir = audit.ROOT / "boss"
    args.out = OUT
    args.teacher = base.local.PAYLOAD / "ironclad_ema_v24782.pt"
    args.teacher_device = args.student_device
    selected = study.subset(study.verified("G2", plan), "boss")
    report = arch.read(teacher_dir / "summary.json")
    original = arch.read(teacher_dir / "manifest.json")
    if (arch.digest(args.teacher) != arch.TEACHER_SHA or original["teacher"] != arch.TEACHER_SHA
            or original["script"] != arch.digest(Path(study.__file__))
            or original["seeds"] != [r["run"]["seed"] for r in selected]
            or arch.read(teacher_dir / "audit.json")["status"] != "passed"):
        raise ValueError("Unexpected teacher handoff")
    with source.running(args.out):
        base.bind(args.out, dict(original, trial="opening", driver=arch.digest(Path(__file__)),
                                 comparison=arch.digest(teacher_dir / "summary.json")))
        teacher = arch.Teacher(args)
        previous = audit.ROOT / "opening"
        cached = (previous / "manifest.json").exists() and arch.read(previous / "manifest.json") == dict(
            original, trial="opening", driver=LEGACY, comparison=arch.digest(teacher_dir / "summary.json"))
        rows, hashes = [], {}
        arch.progress(args, "opening", 0, len(selected))
        with arch.Engines(args, "opening", confirm.WIDTH) as engines:
            for offset in range(0, len(selected), confirm.WIDTH):
                key = f"{offset:06d}.json"
                block = selected[offset:offset+confirm.WIDTH]
                path = args.out / key
                if arch.digest(teacher_dir / key) != report["hashes"][key]:
                    raise ValueError("Changed comparison")
                reference = arch.read(teacher_dir / key)
                if not path.exists():
                    batch = arch.read(previous / key) if cached and (previous / key).exists() else []
                    if not matched(batch, reference):
                        tape = FirstTurnTape(teacher)
                        control = study.play(engines, g2, tape, "boss", block)
                        if not matched(control, reference):
                            raise ValueError("Full teacher opening did not reproduce")
                        tape.read_only = True
                        batch = study.play(engines, g2, Opening(tape, g2), "boss", block)
                        if not matched(batch, reference):
                            raise ValueError("Changed first turn during replay")
                        arch.write_json(args.out / ("tape-" + key), tape.tape)
                    arch.write_json(path, batch)
                batch = arch.read(path)
                for row, other in zip(batch, arch.read(teacher_dir / key), strict=True):
                    if (row["anchor"] != other["anchor"] or row["reference"] != other["reference"]
                            or not first_turn(row) or first_turn(row) != first_turn(other)):
                        raise ValueError(f"Opening mismatch {row['reference']['seed']}")
                hashes[key] = arch.digest(path)
                rows.extend(batch)
                arch.progress(args, "opening", len(rows), len(selected))
                print("opening", len(rows), "/", len(selected), flush=True)
        result = dict(status="complete", hashes=hashes, total=study.effect(rows),
                      bosses={b: study.effect([r for r in rows if r["boss"] == b]) for b in sorted({r["boss"] for r in rows})})
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != result:
            raise ValueError("Changed opening results")
        arch.write_json(dest, result)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(rows), planned=len(selected)))
        print(result["total"])


if __name__ == "__main__":
    run()
