"""Train a second-act policy from G2 using only public decisions and full-run returns."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from math import ceil
from pathlib import Path

import torch

from scripts import confirm_local_g2 as confirm
from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_ar7 as ar7
from scripts import study_entity_architecture as arch
from scripts import train_local_g2 as pilot
from scripts.study_entity_followup import assert_disjoint, canonical_hash, load_entity, summarize
from sts2_rl import online_ppo


ROOT = base.local.RUNS / "local-g2-v115-act2-ppo-v1"
RNG, PREFIX, ENVS, COUNT = 20261227, "LGS", 32, 512
TRAIN_ENVS = 16
CFG = dict(ar7.PPO, updates=8, runs_per_update=ENVS, minimum_complete_runs=28, epochs=1,
           temperature=0.2, learning_rate=1e-5, clip=0.1, entropy_weight=0.001, anchor_kl_weight=0.5)
TRAIN = [f"{PREFIX}T{i:06X}" for i in range(CFG["updates"] * ENVS)]
HOLDOUT = [f"{PREFIX}E{i:06X}" for i in range(COUNT)]
ARMS = ("G2", "Act2")


class SecondActPolicy(arch.EntityStudent):
    """Keep G2's full inference batch. Format-28 header[6] is the public zero-based act."""

    def __init__(self, g2, specialist, *, sampling=False):
        super().__init__("attention", width=g2.width, layers=g2.layers)
        self.load_state_dict(g2.state_dict(), strict=True)
        self.requires_grad_(False)
        self.specialist = specialist
        self.sampling = sampling

    def forward(self, header, *inputs):
        g2 = super().forward(header, *inputs)
        second = (header[:, 6] == 1).unsqueeze(1)
        if self.sampling:
            # The common collector samples every multi-action decision. A point
            # mass outside Act 2 keeps G2 greedy there even at positive temperature.
            fixed = torch.full_like(g2, -torch.inf).scatter_(1, g2.argmax(1, keepdim=True), 0.)
            logits, values = self.specialist(header, *inputs)
            return torch.where(second, logits, fixed), values
        return torch.where(second, self.specialist(header, *inputs), g2)


def prepare():
    args, g2, ck, info = base.prepare(ROOT, PREFIX, COUNT)
    args.envs = info["envs"] = ENVS
    confirm.check_split({"G2": ck}, arch.read(base.SOURCE / "dataset.json"), TRAIN + HOLDOUT)
    assert_disjoint(TRAIN, HOLDOUT, confirm.SEEDS)
    plan = dict(info, schema="local-g2-act2-ppo-v1", config=CFG, rng=RNG, selection="last",
                train_prefix=PREFIX+"T", train_envs=TRAIN_ENVS, training_scope="act2_only", other_acts="greedy_G2",
                teacher=False, primary="Act2_minus_G2.wins", study=arch.digest(Path(__file__)),
                code={m.__name__: arch.digest(Path(m.__file__)) for m in
                      (ar7, pilot, confirm, confirm.paired_stats, online_ppo)})
    return args, g2.eval().requires_grad_(False), ck, plan


def round_seeds(n):
    return TRAIN[n*ENVS:(n+1)*ENVS]


def eligible(samples, warmup):
    selected = [s for s in samples if int(s.position.header[6]) == 1]
    targets = {s.target for s in selected}
    if not selected or not targets <= {0., 1.} or (not warmup and len(targets) != 2):
        raise ValueError("Missing or homogeneous second-act returns")
    return selected


def verify_history(history):
    if len(history) > CFG["updates"]:
        raise ValueError("Too many updates")
    for n, record in enumerate(history):
        rows = record["runs"]
        completed = sum(r["outcome"] in arch.NORMAL for r in rows)
        if ([r["seed"] for r in rows] != round_seeds(n) or completed < CFG["minimum_complete_runs"]
                or record["critic_only"] != (n < CFG["critic_warmup_updates"])
                or record["eligible"] < 1 or record["update"] != n+1):
            raise ValueError("Invalid second-act PPO history")


def fit(args, g2, ck, plan):
    torch.manual_seed(RNG)
    device = args.student_device
    model = ar7.EntityActorCritic(deepcopy(g2).requires_grad_(True)).to(device)
    reference = g2.to(device).eval()
    opt = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=CFG["learning_rate"]),
                             dict(params=model.value.parameters(), lr=CFG["value_learning_rate"])])
    latest, history = args.out / "latest.pt", []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["plan"] != plan:
            raise ValueError("Training plan changed")
        history = state["history"]
        verify_history(history)
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
    if len(history) < CFG["updates"]:
        sampler = SecondActPolicy(reference, model, sampling=True).to(device).eval()
        arch.progress(args, "ppo-act2", len(history), CFG["updates"])
        with arch.Engines(args, "ppo", TRAIN_ENVS) as engines:
            for n in range(len(history), CFG["updates"]):
                torch.manual_seed(RNG+n)
                rows, all_samples = [], []
                seeds = round_seeds(n)
                for offset in range(0, len(seeds), TRAIN_ENVS):
                    batch = seeds[offset:offset+TRAIN_ENVS]
                    episodes, decisions = ar7.collect_episodes(engines, batch, sampler, args, CFG)
                    rows.extend(episodes)
                    all_samples.extend(decisions)
                    del decisions
                warmup = n < CFG["critic_warmup_updates"]
                samples = eligible(all_samples, warmup)
                record = dict(update=n+1, runs=rows, critic_only=warmup, eligible=len(samples),
                              positive=sum(s.target == 1. for s in samples))
                verify_history(history + [record])
                torch.manual_seed(RNG+400+n)
                record["metrics"] = ar7.ppo_update(model, reference, opt, samples, CFG, warmup=warmup)
                history.append(record)
                pilot.save(latest, dict(plan=plan, model=model.state_dict(), optimizer=opt.state_dict(),
                                        history=history))
                arch.write_json(args.out / "history.json", {"updates": history})
                arch.progress(args, "ppo-act2", n+1, CFG["updates"])
                print(f"Act2 PPO {n+1}/{CFG['updates']}, {len(samples)} eligible decisions", flush=True)
                del all_samples, samples
    if (not all(torch.isfinite(p).all() for p in model.parameters())
            or all(torch.equal(p, q) for p, q in zip(model.policy.parameters(), g2.parameters(), strict=True))):
        raise ValueError("Invalid specialist")
    path, receipt = args.out / "Act2.pt", args.out / "fit.json"
    training = dict(outcomes=dict(Counter(r["outcome"] for x in history for r in x["runs"])),
                    eligible=sum(x["eligible"] for x in history),
                    actor_steps=sum(ceil(x["eligible"]/CFG["minibatch"]) * CFG["epochs"]
                                    for x in history if not x["critic_only"]))
    if not receipt.exists():
        pilot.save(path, dict(schema=arch.RAW_SCHEMA, architecture="attention", width=64, layers=2,
                              arm="Act2", vocab_sha256=plan["vocab_sha256"], init_sha256=base.G2_SHA,
                              scope="only_act2", plan_sha256=canonical_hash(plan), updates=len(history),
                              train_seeds=sorted(set(ck["train_seeds"] + TRAIN)),
                              validation_seeds=ck["validation_seeds"],
                              state={k: v.cpu() for k, v in model.policy.state_dict().items()}))
        arch.write_json(receipt, dict(training, checkpoint_sha256=arch.digest(path)))
    report = arch.read(receipt)
    policy, export = load_entity(path, "Act2", plan["vocab_sha256"], report["checkpoint_sha256"])
    if (export["plan_sha256"] != canonical_hash(plan) or export["scope"] != "only_act2"
            or any(report[k] != v for k, v in training.items())
            or any(not torch.equal(v.cpu(), export["state"][k]) for k, v in model.policy.state_dict().items())):
        raise ValueError("Specialist differs from the final checkpoint")
    return SecondActPolicy(g2, policy).eval(), report


def report_for(arm, rows, training):
    stats, _ = summarize({arm: rows}, HOLDOUT, [])
    return dict(status="complete", training=training, evaluation=stats, rows_sha256=canonical_hash(rows))


def compare(plan):
    rows = {}
    training = arch.read(ROOT / "Act2/fit.json")
    if arch.digest(ROOT / "Act2/Act2.pt") != training["checkpoint_sha256"]:
        raise ValueError("Changed specialist")
    for arm in ARMS:
        out = ROOT / arm
        rows[arm] = [r for i in range(0, COUNT, ENVS)
                     for r in arch.read(out / f"eval-{arm}/{i:06d}.json")["runs"]]
        expected = report_for(arm, rows[arm], training if arm == "Act2" else None)
        if (arch.read(out / "manifest.json") != dict(plan, arm=arm)
                or arch.read(out / "summary.json") != expected):
            raise ValueError("Inconsistent second-act evaluation")
    stats, comparisons = summarize(rows, HOLDOUT, [ARMS])
    for test in comparisons["Act2_minus_G2"].values():
        test["approx_ci95_pp"] = confirm.interval(test)
    # A mismatch is diagnostic. Never silently discard a seed based on its result.
    early = [a["seed"] for a, b in zip(rows["G2"], rows["Act2"], strict=True)
             if a["outcome"] in arch.NORMAL and b["outcome"] in arch.NORMAL
             and min(a["act"], b["act"]) < 1 and a != b]
    return dict(status="complete", plan=plan, training=training, evaluation=stats,
                comparisons=comparisons, pre_act2_result_mismatches=early)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--train-only", action="store_true")
    opt = parser.parse_args()
    if opt.train_only and opt.arm == "G2":
        parser.error("G2 is frozen")
    args, g2, ck, plan = prepare()
    arms = ["Act2"] if opt.train_only else [opt.arm] if opt.arm else ARMS
    for arm in arms:
        args.out = ROOT / arm
        with source.running(args.out):
            branch = dict(plan, arm=arm)
            base.bind(args.out, branch)
            if (args.out / "summary.json").exists():
                continue
            policy, training = (g2, None) if arm == "G2" else fit(args, g2, ck, branch)
            if opt.train_only:
                arch.write_json(args.out / "progress.json", dict(status="trained"))
                return
            arch.progress(args, "eval-" + arm, 0, COUNT)
            rows = arch.evaluate_cohort(args, arm, None, policy.to(args.student_device).eval())
            result = report_for(arm, rows, training)
            arch.write_json(args.out / "summary.json", result)
            arch.write_json(args.out / "progress.json", dict(status="complete"))
            print(result["evaluation"], flush=True)
    if all((ROOT / arm / "summary.json").exists() for arm in ARMS):
        with arch.run_lock(ROOT):
            result = compare(plan)
            arch.write_json(ROOT / "summary.json", result)
            print(result["comparisons"])


if __name__ == "__main__":
    main()
