"""Local v0.115.0 pilot. Start a new PPO optimizer from the frozen G2 policy."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import eval_local_g2 as base
from scripts import study_entity_ar7 as ar7
from scripts import study_entity_ar9 as ar9
from scripts import study_entity_ar11 as ar11
from scripts import study_entity_ar13 as ar13
from scripts import study_entity_architecture as arch
from scripts.study_entity_followup import evaluation_seeds, load_entity, summarize
from scripts.study_teacher_guidance import BudgetElapsed, check_budget
from scripts.train_alphadefect_ppo import Engines, atomic_write
from sts2_rl import online_ppo
from sts2_rl.entity_student import RAW_SCHEMA
from sts2_rl.student import vocabulary_power_ids


OUT = base.local.RUNS / "local-g2-v115-ppo-pilot"
ARM = "G2Local"
SEED = 20261225
CFG = dict(ar11.CFG, updates=4, critic_warmup_updates=1, runs_per_update=16,
           minimum_complete_runs=14, samples_per_update=4096, homogeneous_outcome_rule="stop_before_actor_update")


def online_seeds(n, cfg):
    size = cfg["runs_per_update"]
    return [f"LGPT{i:06X}" for i in range(n * size, (n + 1) * size)]


def check_splits(ck, dataset, holdout, cfg):
    online = [s for n in range(cfg["updates"]) for s in online_seeds(n, cfg)]
    train = set(ck["train_seeds"]) | set(dataset["train_seeds"])
    valid = set(ck["validation_seeds"]) | set(dataset["validation_seeds"])
    if (len(set(online)) != len(online) or len(set(holdout)) != len(holdout)
            or train & valid or set(online) & (train | valid)
            or set(holdout) & (train | valid | set(online))):
        raise ValueError("Training/validation/evaluation seeds overlap")
    return sorted(train | set(online)), sorted(valid)


class LocalReplay:
    """Use only training labels from the two independently collected local sources."""

    def __init__(self, data):
        self.groups = [[s for s in data if s.source == key] for key in ("teacher", "student")]
        if not all(self.groups):
            raise ValueError("Both local replay sources are required")

    def batch(self, step):
        rng = np.random.default_rng(SEED + step)
        return [pool[i] for pool in self.groups for i in rng.integers(len(pool), size=ar11.REPLAY_BATCH // 2)]


def load_replay(args, dataset):
    paths = {key: sorted((base.SOURCE / f"train-{key}").glob("*.pt")) for key in ("teacher", "student")}
    powers = vocabulary_power_ids(args.upstream / "engine/catalog/vocab.txt")
    data, hashes, counts, seeds = arch.load_corpus(paths, powers)
    if (hashes != dataset["train_hashes"] or sorted(seeds) != dataset["train_seeds"]
            or dict(counts) != dataset["train_labels"]):
        raise ValueError("Local replay corpus differs from the audited A3 dataset")
    return LocalReplay(data)


def update(args, model, reference, opt, engines, replay, n, cfg):
    seeds = online_seeds(n, cfg)
    torch.manual_seed(SEED + n)
    rows, samples = [], []
    for start in range(0, len(seeds), args.envs):
        runs, batch = ar7.collect_episodes(engines, seeds[start:start + args.envs], model, args, cfg)
        rows.extend(runs)
        samples.extend(batch)
    outcomes = Counter(r["outcome"] for r in rows)
    if ([r["seed"] for r in rows] != seeds
            or outcomes["won"] + outcomes["lost"] < cfg["minimum_complete_runs"]):
        raise RuntimeError(f"Insufficient verified episodes: {outcomes}")
    kind = ar9.update_kind(n, outcomes, cfg)
    if kind == "skipped-homogeneous":
        raise RuntimeError("Actor update requires both wins and losses")
    selected, unique = ar9.sample_budget(samples, cfg["samples_per_update"], n)
    torch.manual_seed(SEED + 400 + n)
    metrics, gradients = ar13.joint_update(
        ar7, ar11, arch, model, reference, opt, selected, cfg, n, replay, project=True,
        warmup=kind == "critic-only", budget=lambda: check_budget(args))
    return dict(update=n + 1, kind=kind, outcomes=dict(outcomes), runs=rows,
                available=len(samples), unique_samples=unique, metrics=metrics, gradient_steps=gradients)


def save(path, state):
    atomic_write(path, lambda p: torch.save(state, p))


def fit(args, initial, plan, dataset, train, valid):
    cfg = plan["config"]
    torch.manual_seed(SEED)
    reference = initial.to(args.student_device).eval().requires_grad_(False)
    model = ar7.EntityActorCritic(deepcopy(reference).requires_grad_(True)).to(args.student_device)
    opt = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=cfg["learning_rate"]),
                             dict(params=model.value.parameters(), lr=cfg["value_learning_rate"])])
    latest = args.out / "latest.pt"
    history = []
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        history = state["history"]
        if (state["plan"] != plan or not 0 <= len(history) <= cfg["updates"]
                or any(r["update"] != n + 1 or [x["seed"] for x in r["runs"]] != online_seeds(n, cfg)
                       for n, r in enumerate(history))):
            raise ValueError("G2 continuation checkpoint differs")
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
    if len(history) < cfg["updates"]:
        arch.progress(args, "load-replay", 0, 1)
        replay = load_replay(args, dataset)
        with Engines(args, "ppo", args.envs) as engines:
            for n in range(len(history), cfg["updates"]):
                check_budget(args)
                arch.progress(args, "ppo", n, cfg["updates"])
                row = update(args, model, reference, opt, engines, replay, n, cfg)
                history.append(row)
                save(latest, dict(plan=plan, model=model.state_dict(), optimizer=opt.state_dict(), history=history))
                arch.write_json(args.out / "history.json", {"updates": history})
                arch.progress(args, "ppo", n + 1, cfg["updates"])
                print(f"{row['kind']} {n+1}/{cfg['updates']} {row['outcomes']}", flush=True)
    path = args.out / f"{ARM}.pt"
    receipt = args.out / "fit.json"
    if not receipt.exists():
        if not any(not torch.equal(a, b) for a, b in zip(reference.parameters(), model.policy.parameters(), strict=True)):
            raise RuntimeError("Actor did not change")
        save(path, dict(schema=RAW_SCHEMA, arm=ARM, vocab_sha256=plan["vocab_sha256"],
                        architecture="attention", width=64, layers=2, init_sha256=base.G2_SHA,
                        state={k: v.cpu() for k, v in model.policy.state_dict().items()},
                        updates=len(history), train_seeds=train, validation_seeds=valid))
        arch.write_json(receipt, dict(checkpoint_sha256=arch.digest(path), init_sha256=base.G2_SHA,
                                     actor_steps=sum(len(r["gradient_steps"]) for r in history),
                                     outcomes=dict(sum((Counter(r["outcomes"]) for r in history), Counter()))))
    report = arch.read(receipt)
    policy, ck = load_entity(path, ARM, plan["vocab_sha256"], report["checkpoint_sha256"])
    if (ck["init_sha256"] != base.G2_SHA or ck["updates"] != len(history)
            or any(not torch.equal(v.cpu(), ck["state"][k]) for k, v in model.policy.state_dict().items())):
        raise ValueError("Published policy differs from latest PPO checkpoint")
    return policy, report


def compare(args, plan, policy, report):
    rows = arch.evaluate_cohort(args, ARM, None, policy.to(args.student_device).eval())
    frozen = arch.read(base.OUT / "summary.json")
    if frozen["status"] != "complete" or any(frozen["plan"][k] != v for k, v in plan["baseline"].items()):
        raise ValueError("Frozen G2 holdout uses a different setup")
    paired = [r for i in range(0, args.eval_count, args.envs)
              for r in arch.read(base.OUT / "eval-G2" / f"{i:06d}.json")["runs"]]
    stats, contrasts = summarize({"G2": paired, ARM: rows}, evaluation_seeds(args), [("G2", ARM)])
    if stats["G2"] != frozen["evaluation"]["G2"]:
        raise ValueError("Inconsistent G2 holdout")
    result = dict(status="complete", training=report, evaluation=stats, comparisons=contrasts,
                  primary_metric="whole_run_wins", eval_prefix=args.prefix + "E", game="v0.115.0")
    arch.write_json(args.out / "summary.json", result)
    arch.write_json(args.out / "progress.json", {"status": "complete"})
    print(json.dumps(result, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--max-hours", type=float, default=1)
    parser.add_argument("--train-only", action="store_true")
    options = parser.parse_args()
    if not math.isfinite(options.max_hours) or options.max_hours <= 0:
        parser.error("Use a finite positive time budget")
    OUT.mkdir(parents=True, exist_ok=True)
    with arch.run_lock(OUT):
        args, initial, ck, baseline = base.prepare(OUT, "ARLT", 256)
        args.deadline = monotonic() + options.max_hours * 3600
        dataset = arch.read(base.SOURCE / "dataset.json")
        if (arch.read(base.SOURCE / "audit.json")["status"] != "passed"
                or arch.read(base.SOURCE / "summary.json")["status"] != "complete"):
            raise ValueError("Unverified local replay source")
        train, valid = check_splits(ck, dataset, evaluation_seeds(args), CFG)
        plan = dict(baseline=baseline, config=CFG, seed=SEED, train_prefix="LGPT", vocab_sha256=baseline["vocab_sha256"],
                    source_dataset=arch.digest(base.SOURCE / "dataset.json"), replay=["teacher", "student"],
                    teacher_weight=ar11.TEACHER_WEIGHT, project=True, driver=arch.digest(Path(__file__)),
                    code={m.__name__: arch.digest(Path(m.__file__)) for m in (ar7, ar9, ar11, ar13, online_ppo)})
        base.bind(OUT, plan)
        if (OUT / "summary.json").exists():
            print(json.dumps(arch.read(OUT / "summary.json"), indent=2))
            return
        try:
            policy, receipt = fit(args, initial, plan, dataset, train, valid)
            if options.train_only:
                arch.write_json(OUT / "progress.json", {"status": "trained", "phase": "awaiting-evaluation"})
            else:
                compare(args, plan, policy, receipt)
        except BaseException as exc:
            path = OUT / "progress.json"
            state = arch.read(path) if path.exists() else {}
            paused = isinstance(exc, (BudgetElapsed, KeyboardInterrupt))
            arch.write_json(path, dict(state, status="paused" if paused else "failed"))
            if not paused:
                raise


if __name__ == "__main__":
    main()
