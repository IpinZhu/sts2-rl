"""G2-initialized PPO for Act 2 combat only, with an independent stable holdout."""

from collections import Counter
from copy import deepcopy
from math import ceil, isfinite
from pathlib import Path

import torch

from scripts import confirm_local_g2 as confirm
from scripts import eval_local_act2_split as split
from scripts import stable_g2 as stable
from scripts import train_local_g2 as storage
from scripts.stable_g2 import ROOT, arch, ar7, base, source
from scripts.study_entity_followup import assert_disjoint, canonical_hash, load_entity
from sts2_rl import online_ppo


TRAIN, EVAL = ROOT / "training", ROOT / "evaluation"
ARM, PREFIX, RNG = "Combat", "LGB", 20261228
TRAIN_SIZE, TEST_SIZE, WIDTH = 2048, 2048, 64
SEEDS = [f"{PREFIX}T{n:06X}" for n in range(TRAIN_SIZE)]
TEST = [f"{PREFIX}E{n:06X}" for n in range(TEST_SIZE)]
CFG = dict(ar7.PPO, updates=TRAIN_SIZE//WIDTH, runs_per_update=WIDTH, minimum_complete_runs=56,
           epochs=1, temperature=stable.TEMPERATURE, learning_rate=1e-5, clip=0.1,
           entropy_weight=0.001, anchor_kl_weight=0.5)


def prepare():
    args, g2, ck, info = base.prepare(ROOT, PREFIX, TEST_SIZE)
    check = stable.CHECK / "summary.json"
    if arch.read(stable.CHECK / "manifest.json") != stable.audit_plan(info):
        raise ValueError("Repeatability check used a different runtime")
    stable.verify(arch.read(check))
    confirm.check_split({"G2": ck}, arch.read(base.SOURCE / "dataset.json"), SEEDS + TEST)
    assert_disjoint(SEEDS, TEST, confirm.SEEDS, split.NEW, split.pilot.TRAIN, split.pilot.HOLDOUT)
    plan = dict(info, schema="g2-combat-only-v1", config=CFG, rng=RNG, train_prefix=PREFIX+"T",
                envs=32, selection="last", scope="act2_combat_only", fallback="G2",
                teacher=False, policy="stable_greedy", tolerance=stable.TOLERANCE,
                stability=arch.digest(check), code={m.__name__: arch.digest(Path(m.__file__))
                for m in (ar7, stable, storage, online_ppo)}, trainer=arch.digest(Path(__file__)))
    return args, g2.requires_grad_(False).eval().to(args.student_device), ck, plan


def seeds(n):
    return SEEDS[n*WIDTH:(n+1)*WIDTH]


def validate_round(batch, samples, n):
    runs = batch["runs"]
    eligible = sum(t["combat"] for t, r in zip(batch["traces"], runs, strict=True)
                   if r["outcome"] in arch.NORMAL)
    warmup = n < CFG["critic_warmup_updates"]
    values = {s.target for s in samples}
    if ([r["seed"] for r in runs] != seeds(n) or not samples or eligible != len(samples)
            or sum(r["outcome"] in arch.NORMAL for r in runs) < CFG["minimum_complete_runs"]
            or not values <= {0., 1.} or (not warmup and len(values) < 2)
            or any(int(s.position.header[6]) != 1 or not int(s.position.header[11])
                   or len(s.position.cand_ints) < 2 for s in samples)):
        raise ValueError("Invalid combat samples, returns or seed schedule")
    return warmup


def verify_history(history):
    if len(history) > CFG["updates"]:
        raise ValueError("Excess rounds")
    for n, u in enumerate(history):
        if (u["update"] != n+1 or u["critic_only"] != (n < CFG["critic_warmup_updates"])
                or [r["seed"] for r in u["runs"]] != seeds(n) or u["samples"] <= 0
                or not all(isfinite(v) for v in u["metrics"].values())):
            raise ValueError("Invalid combat training history")


def load_policy(plan):
    report = arch.read(TRAIN / "fit.json")
    model, export = load_entity(TRAIN / "Combat.pt", ARM, plan["vocab_sha256"], report["checkpoint_sha256"])
    if (export["init_sha256"] != base.G2_SHA or export["scope"] != plan["scope"]
            or export["updates"] != CFG["updates"] or export["plan_sha256"] != canonical_hash(plan)
            or not set(SEEDS) <= set(export["train_seeds"])
            or set(TEST) & set(export["train_seeds"] + export["validation_seeds"])
            or not all(torch.isfinite(v).all() for v in export["state"].values())):
        raise ValueError("Unverified combat specialist")
    return model.eval().requires_grad_(False), report


def fit(args, g2, ck, plan):
    torch.manual_seed(RNG)
    model = ar7.EntityActorCritic(deepcopy(g2).requires_grad_(True)).to(args.student_device)
    opt = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=CFG["learning_rate"]),
                             dict(params=model.value.parameters(), lr=CFG["value_learning_rate"])])
    latest, history = args.out / "latest.pt", []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["plan"] != plan:
            raise ValueError("Checkpoint does not match the experiment")
        history = state["history"]
        verify_history(history)
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
    if len(history) < CFG["updates"]:
        arch.progress(args, "combat-ppo", len(history)*WIDTH, TRAIN_SIZE)
        with arch.Engines(args, "ppo", WIDTH) as engines:
            for n in range(len(history), CFG["updates"]):
                torch.manual_seed(RNG+n)
                batch, samples = stable.play(engines, seeds(n), g2, model, training=True)
                warmup = validate_round(batch, samples, n)
                torch.manual_seed(RNG+400+n)
                metrics = ar7.ppo_update(model, g2, opt, samples, CFG, warmup=warmup)
                history.append(dict(update=n+1, critic_only=warmup, runs=batch["runs"],
                                    counters=batch["counters"], samples=len(samples),
                                    positive=sum(s.target == 1 for s in samples), metrics=metrics))
                verify_history(history)
                storage.save(latest, dict(plan=plan, model=model.state_dict(), optimizer=opt.state_dict(),
                                          history=history))
                arch.write_json(args.out / "history.json", dict(updates=history))
                arch.progress(args, "combat-ppo", (n+1)*WIDTH, TRAIN_SIZE)
                print(f"Combat {(n+1)*WIDTH}/{TRAIN_SIZE}: {len(samples)} decisions, "
                      f"KL={metrics['anchor_kl']:.6f}", flush=True)
                del samples
    if (not all(torch.isfinite(p).all() for p in model.parameters())
            or all(torch.equal(p, q) for p, q in zip(model.policy.parameters(), g2.parameters(), strict=True))):
        raise ValueError("Invalid trained model")
    path = args.out / "Combat.pt"
    if not (args.out / "fit.json").exists():
        storage.save(path, dict(schema=arch.RAW_SCHEMA, architecture="attention", width=64, layers=2,
                                 arm=ARM, vocab_sha256=plan["vocab_sha256"], init_sha256=base.G2_SHA,
                                 scope=plan["scope"], plan_sha256=canonical_hash(plan), updates=len(history),
                                 train_seeds=sorted(set(ck["train_seeds"] + SEEDS)),
                                 validation_seeds=ck["validation_seeds"],
                                 state={k: v.cpu() for k, v in model.policy.state_dict().items()}))
        arch.write_json(args.out / "fit.json", dict(
            checkpoint_sha256=arch.digest(path), outcomes=dict(Counter(
                r["outcome"] for u in history for r in u["runs"])),
            decisions=sum(r["decisions"] for u in history for r in u["runs"]),
            samples=sum(u["samples"] for u in history),
            actor_samples=sum(u["samples"] for u in history if not u["critic_only"]),
            actor_steps=sum(ceil(u["samples"]/CFG["minibatch"])*CFG["epochs"]
                            for u in history if not u["critic_only"])))
    policy, report = load_policy(plan)
    if any(not torch.equal(v.cpu(), policy.state_dict()[k]) for k, v in model.policy.state_dict().items()):
        raise ValueError("Final policy differs from export")
    return report


def main():
    args, g2, ck, plan = prepare()
    args.out = TRAIN
    with source.running(TRAIN):
        base.bind(TRAIN, plan)
        report = fit(args, g2, ck, plan)
        arch.write_json(TRAIN / "progress.json", dict(status="trained", completed=TRAIN_SIZE, planned=TRAIN_SIZE))
        print(report, flush=True)


if __name__ == "__main__":
    main()
