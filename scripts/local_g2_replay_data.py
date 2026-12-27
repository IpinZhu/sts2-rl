"""Collect public G2 replay and evaluate the frozen control on a new local holdout."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from scripts import eval_local_g2 as base
from scripts import study_entity_architecture as arch
from scripts.study_entity_followup import assert_disjoint, evaluation_seeds, summarize


ROOT = base.local.RUNS / "local-g2-v115-replay-v1"
DATA = ROOT / "source"
PREFIX = "LGR"
COLLECT, ONLINE, EVAL = 128, 384, 512
ENVS = 32
DATA_ENVS = 16


def seeds(group, count):
    return [f"{PREFIX}{group}{i:06X}" for i in range(count)]


def check_splits(ck, original):
    history = set(ck["train_seeds"] + ck["validation_seeds"]
                  + original["train_seeds"] + original["validation_seeds"])
    history.update(f"ARLTE{i:06X}" for i in range(256))
    history.update(f"LGPT{i:06X}" for i in range(64))
    assert_disjoint(history, seeds("A", 4), seeds("C", COLLECT), seeds("T", ONLINE), seeds("E", EVAL))


@contextmanager
def running(out):
    out.mkdir(parents=True, exist_ok=True)
    with arch.run_lock(out):
        try:
            yield
        except BaseException as exc:
            path = out / "progress.json"
            if path.exists() and not (out / "summary.json").exists():
                paused = isinstance(exc, (KeyboardInterrupt, arch.BudgetElapsed))
                arch.write_json(path, dict(arch.read(path), status="paused" if paused else "failed"))
            raise


def setup(out):
    args, policy, ck, info = base.prepare(out, PREFIX, EVAL)
    args.teacher = base.local.PAYLOAD / "ironclad_ema_v24782.pt"
    args.teacher_device = args.student_device
    args.audit_count = 4
    args.envs = ENVS
    original = base.SOURCE / "dataset.json"
    if (arch.digest(args.teacher) != arch.TEACHER_SHA
            or arch.read(base.SOURCE / "audit.json")["status"] != "passed"
            or arch.read(base.SOURCE / "summary.json")["status"] != "complete"
            or arch.digest(original) != "a5527cf1f49511444eb12e8f507cdf4e120069292759af6d75743c87db50d233"):
        raise ValueError("Teacher or local replay source changed")
    dataset = arch.read(original)
    check_splits(ck, dataset)
    plan = dict(info, schema="g2-replay-source-v1", envs=ENVS, collect_envs=DATA_ENVS,
                collect_count=COLLECT, collect_prefix=PREFIX+"C", audit_count=args.audit_count,
                teacher_sha256=arch.TEACHER_SHA, original_dataset=arch.digest(original),
                combat_stride=args.combat_stride, collector=arch.digest(Path(__file__)))
    return args, policy, ck, dataset, plan


def collect(args, policy):
    args.envs = DATA_ENVS
    teacher = arch.audited_teacher(args)
    paths = arch.collect_cohort(args, "train-g2", PREFIX+"C", COLLECT, teacher, policy)
    rows, labels, hashes = [], Counter(), {}
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        valid = {r["seed"] for r in shard["runs"] if r["outcome"] in arch.NORMAL}
        rows.extend(shard["runs"])
        for m in shard["meta"]:
            if m["seed"] not in valid:
                raise ValueError("Label outside completed G2 episodes")
            labels[f"g2/act{m['act']+1}-{'combat' if m['combat'] else 'strategy'}"] += 1
        hashes[f"train-g2/{path.name}"] = arch.digest(path)
    if [r["seed"] for r in rows] != seeds("C", COLLECT) or not labels:
        raise ValueError("Incomplete G2 collection")
    dataset = dict(hashes=hashes, labels=dict(labels), seeds=seeds("C", COLLECT),
                   outcomes=dict(Counter(r["outcome"] for r in rows)), audit_sha256=arch.digest(args.out/"audit.json"))
    dest = args.out / "dataset.json"
    if dest.exists() and arch.read(dest) != dataset:
        raise ValueError("G2 replay changed")
    arch.write_json(dest, dataset)
    print(f"Collected {sum(labels.values())} G2 labels, {dataset['outcomes']}", flush=True)


def main():
    with running(DATA):
        args, policy, _, _, plan = setup(DATA)
        base.bind(DATA, plan)
        if (DATA / "summary.json").exists():
            print(arch.read(DATA / "summary.json"))
            return
        policy.to(args.student_device).eval().requires_grad_(False)
        collect(args, policy)
        args.envs = ENVS
        rows = arch.evaluate_cohort(args, "G2", None, policy)
        stats, _ = summarize({"G2": rows}, evaluation_seeds(args), [])
        summary = dict(status="complete", dataset=arch.digest(DATA/"dataset.json"), evaluation=stats)
        arch.write_json(DATA / "summary.json", summary)
        arch.write_json(DATA / "progress.json", dict(status="complete"))
        print(summary)


if __name__ == "__main__":
    main()
