"""AR7: matched third-round distillation and a separate terminal-reward PPO pilot."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy, copy
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import torch
from torch import nn
from torch.distributions import Categorical


AR6_SHA = "4876252743a2e2ff07bc2ce747c50e6779ff231d211b35c43db47c5da46e10f4"
AR5_SUMMARY = "26cf29aef0d9980387a6d9fca8771d31ec8469e3e97fcf709b3563120efca1c3"
AR5_MANIFEST = "f742b00664c5cac476c5f0eaac9559c44ef672b38f190560a164be850dd7ed89"
FROZEN = {
    "B1": "c059020d11032ee3e929c11c2c7a22513ef675495feb6a86e55ae4da9ebc2514",
    "C0": "4f7eec3ab5483258db15ec2ffd6c7f3bc0b531733ed6e0ae2bd971781ee9943f",
    "C1": "e0bb57106090af2b1bbd15fef7d84151ec35de79f05c3cd947435061a0379775",
}
COLLECTORS = {"D0": "B1", "D1": "C1"}
COLLECT, VALIDATE, FIT, BATCH, EVAL = 128, 32, 4096, 64, 512
PPO = dict(updates=16, runs_per_update=16, critic_warmup_updates=2, epochs=2,
           minibatch=64, learning_rate=3e-5, value_learning_rate=3e-4,
           clip=0.15, entropy_weight=0.002, anchor_kl_weight=0.15,
           temperature=0.7, advantage_min_std=0.1, max_gradient_norm=0.5,
           gamma=1.0, target="complete_episode_win", minimum_complete_runs=12,
           max_decisions=6000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_module(path, expected, name):
    if digest(path) != expected:
        raise ValueError(f"Frozen driver mismatch: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_ar6(plan, report, provenance):
    expected = dict(schema="ar6-frozen-dagger-confirm-v1", driver_sha256=AR6_SHA,
                    checkpoints=FROZEN, engine_sha256="09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5",
                    vocabulary_sha256="f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a",
                    ar5_summary_sha256=AR5_SUMMARY, ar5_manifest_sha256=AR5_MANIFEST,
                    evaluation="greedy", eval_prefix="AR6E", planned_seeds=2048,
                    envs=4, student_device="cuda", engine_timeout=45,
                    primary_comparison="C1_minus_C0", primary_metric="whole_run_wins")
    if (report["status"] != "complete" or report["audit"] != "source_qualified_not_new_mutation_test"
            or report["plan"] != plan or plan["source_provenance"] != provenance
            or any(plan.get(k) != v for k, v in expected.items())):
        raise ValueError("AR6 source does not match the confirmed result")
    for arm, wins, complete, unknown in (("B1", 670, 2047, 1), ("C0", 746, 2048, 0), ("C1", 813, 2048, 0)):
        row = report["evaluation"][arm]
        if (row["outcomes"]["won"], row["complete"], row["unknown"]) != (wins, complete, unknown):
            raise ValueError(f"AR6 outcome differs: {arm}")
    for contrast, complete, unknown, gained, lost in (
            ("C1_minus_C0", 2048, 0, 343, 276), ("C1_minus_B1", 2047, 1, 410, 268),
            ("C0_minus_B1", 2047, 1, 366, 290)):
        row = report["comparisons"][contrast]["wins"]
        if tuple(row[k] for k in ("complete_pairs", "unknown_pairs", "gained", "lost")) != (complete, unknown, gained, lost):
            raise ValueError(f"AR6 paired result differs: {contrast}")


def seed_group(prefix, n):
    return {f"{prefix}{i:06X}" for i in range(n)}


def verify_seed_groups(original, ar3, ar6):
    ar6.check_seeds(original, ar3)
    groups = [original["train_seeds"], original["validation_seeds"], ar3["new_train_seeds"]]
    groups += [seed_group(prefix, n) for prefix, n in (
        ("AR1E", 256), ("AR2E", 2048), ("AR3E", 512), ("AR3Q", 8), ("AR3A", 4),
        ("AR3VS", 32), ("AR4E", 2048), ("AR5S", 128), ("AR5VS", 32), ("AR5E", 512),
        ("AR6E", 2048), ("AR7S", COLLECT), ("AR7VS", VALIDATE), ("AR7E", EVAL),
        ("AR7PT", PPO["updates"] * PPO["runs_per_update"]), ("AR7PE", EVAL), ("AR7PQ", 1))]
    seen = set()
    for group in groups:
        if len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("AR7 train/validation/evaluation seed collision")
        seen.update(group)


def load_sources(args, vocab):
    ar6 = frozen_module(args.ar6_source.parent / f"driver-{AR6_SHA}.py", AR6_SHA, "_frozen_ar6")
    ar4 = ar6.frozen_module(args.replication_source.parent / f"driver-{ar6.AR4_SHA}.py", ar6.AR4_SHA, "_frozen_ar4")
    driver = ar4.frozen_driver(args.dagger_source)
    policies, provenance = ar4.load_sources(args, vocab, driver)
    if (vocab != ar6.VOCAB or digest(args.replication_source / "summary.json") != ar6.AR4_SUMMARY_SHA
            or digest(args.ar5_source / "summary.json") != AR5_SUMMARY
            or digest(args.ar5_source.parent / f"driver-{ar6.AR5_SHA}.py") != ar6.AR5_SHA):
        raise ValueError("AR7 prior source hashes differ")
    ar5_plan = read(args.ar5_source / "manifest.json")
    ar6.verify_ar5(ar5_plan, read(args.ar5_source / "summary.json"), provenance)
    if canonical(ar5_plan) != AR5_MANIFEST:
        raise ValueError("AR5 manifest digest differs")
    ar6_plan = read(args.ar6_source / "manifest.json")
    verify_ar6(ar6_plan, read(args.ar6_source / "summary.json"), provenance)
    if ar6_plan["ar5_sources"] != ar6.SOURCES or ar6_plan["ar5_driver_sha256"] != ar6.AR5_SHA:
        raise ValueError("AR6 source checkpoint provenance differs")
    original, ar3 = read(args.source / "dataset.json"), read(args.dagger_source / "dataset.json")
    old_train, old_val = set(original["train_seeds"]), set(original["validation_seeds"])
    new_train, new_val = ar6.check_seeds(original, ar3)
    verify_seed_groups(original, ar3, ar6)
    for arm, source in ar6.SOURCES.items():
        branch = args.ar5_source / arm
        ar6.check_dataset(read(branch / "dataset.json"), arm, old_train, old_val, new_train, new_val)
        if digest(branch / "B1.pt") != source["internal_checkpoint_sha256"]:
            raise ValueError(f"AR5 internal checkpoint differs: {arm}")
        receipt = dict(checkpoint_sha256=FROZEN[arm], internal_checkpoint_sha256=source["internal_checkpoint_sha256"])
        if read(branch / "export.json") != receipt:
            raise ValueError(f"AR5 export receipt differs: {arm}")
        model, ck = driver.load_entity(args.ar5_source / f"{arm}.pt", arm, vocab, FROZEN[arm])
        ar6.verify_export(ck, arm, old_train, old_val, new_train, new_val)
        policies[arm] = model
    return driver, policies, original, dict(provenance, ar5_manifest_sha256=AR5_MANIFEST,
        ar5_summary_sha256=AR5_SUMMARY, ar6_driver_sha256=AR6_SHA,
        ar6_summary_sha256=digest(args.ar6_source / "summary.json"),
        ar6_manifest_sha256=canonical(ar6_plan))


def checked_write(path, value, write_json):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Manifest changed on resume: {path}")
    else:
        write_json(path, value)


def fit_arm(args, driver, arm, initial, collector, original, vocab, teacher):
    """Same AR5 minibatch recipe and budget; only the matched collector differs."""
    from scripts.study_teacher_guidance import check_budget
    from scripts.train_alphadefect_ppo import write_json

    a = copy(args)
    a.out = args.out / arm
    a.out.mkdir(exist_ok=True)
    train_paths = driver.source_paths(a, original, "train")
    val_paths = driver.source_paths(a, original, "val")
    powers = driver.load_policy(a.init, vocab).power_ids
    collector.to(a.student_device).eval()
    try:
        train_paths["a3"] = driver.collect_cohort(a, "train-a3", "AR7S", COLLECT, teacher, collector)
        val_paths["a3"] = driver.collect_cohort(a, "validate-a3", "AR7VS", VALIDATE, teacher, collector)
    finally:
        collector.cpu()
    check_budget(a)
    training, th, tg, ts = driver.load_corpus(train_paths, powers)
    validation, vh, vg, vs = driver.load_corpus(val_paths, powers)
    old_train, old_val = set(original["train_seeds"]), set(original["validation_seeds"])
    new_train, new_val = seed_group("AR7S", COLLECT), seed_group("AR7VS", VALIDATE)
    if ts != old_train | new_train or vs != old_val | new_val:
        raise ValueError("AR7 corpus seed coverage differs")
    dataset = dict(train_hashes=th, val_hashes=vh, train_labels=dict(tg), validation_labels=dict(vg),
                   old_train_seeds=sorted(old_train), new_train_seeds=sorted(new_train),
                   validation_seeds=sorted(vs), collector=COLLECTORS[arm],
                   collector_sha256=FROZEN[COLLECTORS[arm]], init_sha256=FROZEN["C1"])
    checked_write(a.out / "dataset.json", dataset, write_json)
    prior = driver.FROZEN.copy()
    try:
        driver.FROZEN["A3"] = FROZEN["C1"]
        model, result = driver.fit_continuation(a, "B1", deepcopy(initial).cpu(),
                                               training, validation, vocab, dataset)
    finally:
        driver.FROZEN.clear()
        driver.FROZEN.update(prior)
    del training, validation, model
    path = a.out / "B1.pt"
    if (digest(path) != result["checkpoint_sha256"] or result["updates"] != FIT
            or result["parameters"] != 387521):
        raise ValueError(f"Incorrect {arm} training output")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["init_sha256"] != FROZEN["C1"] or ck["data_sha256"] != canonical(dataset)
            or set(ck["train_seeds"]) != old_train | new_train or set(ck["validation_seeds"]) != old_val | new_val):
        raise ValueError(f"Incorrect {arm} export metadata")
    ck.update(arm=arm, collector_sha256=FROZEN[COLLECTORS[arm]],
              internal_checkpoint_sha256=result["checkpoint_sha256"])
    export, receipt = args.out / f"{arm}.pt", a.out / "export.json"
    if receipt.exists():
        r = read(receipt)
        if digest(export) != r["checkpoint_sha256"] or r["internal_checkpoint_sha256"] != result["checkpoint_sha256"]:
            raise ValueError(f"{arm} export changed")
    else:
        driver.save_pt(export, ck)
        r = dict(checkpoint_sha256=digest(export), internal_checkpoint_sha256=result["checkpoint_sha256"])
        write_json(receipt, r)
    exported, _ = driver.load_entity(export, arm, vocab, r["checkpoint_sha256"])
    return exported, dict(result, **r, collector=COLLECTORS[arm], dataset_sha256=canonical(dataset),
                          train_labels=dict(tg), validation_labels=dict(vg))


class EntityActorCritic(nn.Module):
    """Leave original actor architecture/state_dict intact. The critic has independent parameters.

    The original pool output is the public global state embedding. Detach it
    so value fitting alone cannot modify the previously learned policy.
    """
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.value = nn.Sequential(nn.Linear(policy.width, policy.width), nn.Tanh(), nn.Linear(policy.width, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.constant_(self.value[-1].bias, math.log(0.4 / 0.6))

    def forward(self, *batch):
        state = []
        handle = self.policy.pool.register_forward_hook(lambda module, inputs, output: state.append(output))
        try:
            logits = self.policy(*batch)
        finally:
            handle.remove()
        if len(state) != 1:
            raise RuntimeError("Unexpected original entity pool call count")
        return logits, self.value(state[0].detach()).squeeze(-1).sigmoid()


@dataclass
class Sample:
    position: object
    action: int
    logp: float
    value: float
    target: float = 0.0


def batch_positions(samples, device):
    from sts2_rl.entity_student import collate_public
    return tuple(t.to(device) for t in collate_public([s.position for s in samples]))


def micro_indices(samples, indices, max_items=16, max_cells=2_000_000):
    group, longest = [], 0
    for index in indices:
        length = len(samples[index].position.tok_ints)
        proposal = max(longest, length)
        if group and (len(group) >= max_items or (len(group) + 1) * proposal ** 2 > max_cells):
            yield group
            group, longest = [], 0
        group.append(index)
        longest = max(longest, length)
    if group:
        yield group


def finish_episode(samples, status):
    """Only a completed run determines a return; unknowns are never losses."""
    if status not in ("won", "lost"):
        return []
    for sample in samples:
        sample.target = float(status == "won")
    return samples


@torch.inference_mode()
def collect_episodes(engines, seeds, model, args, cfg):
    from scripts.train_alphadefect_ppo import Game, episode, outcome, request, set_frame
    from scripts.study_teacher_guidance import check_budget, check_visible
    from sts2_rl.entity_student import public_position
    games, parts, rows, samples = [Game(s) for s in seeds], [[] for _ in seeds], [None] * len(seeds), []
    replies = engines.call({i: request(seed) for i, seed in enumerate(seeds)})
    model.eval()
    device = next(model.parameters()).device
    while replies:
        check_budget(args)
        actions, positions, ids = {}, [], []
        for i, (obs, error) in replies.items():
            game = games[i]
            status, reason = outcome(obs, error, game.decisions, cfg["max_decisions"])
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            set_frame(game, obs)
            if status is not None:
                rows[i] = episode(game, status, reason)
                samples.extend(finish_episode(parts[i], status))
                parts[i] = []
                if status == "engine_failed":
                    engines.replace(i)
            else:
                check_visible(obs)
                if obs.num_actions == 1:
                    actions[i] = 0
                else:
                    ids.append(i)
                    positions.append(Sample(public_position(obs), 0, 0.0, 0.0))
        if positions:
            logits, values = model(*batch_positions(positions, device))
            dist = Categorical(logits=logits / cfg["temperature"])
            choice = dist.sample()
            for i, sample, action, logp, value in zip(ids, positions, choice.tolist(),
                    dist.log_prob(choice).tolist(), values.tolist(), strict=True):
                sample.action, sample.logp, sample.value = action, logp, value
                parts[i].append(sample)
                actions[i] = action
        for i in actions:
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=a) for i, a in actions.items()}) if actions else {}
    return rows, samples


def ppo_update(model, reference, optimizer, samples, cfg, warmup=False, budget=None):
    from sts2_rl.online_ppo import reference_kl
    device = next(model.parameters()).device
    if not samples:
        raise ValueError("No completed-run decisions")
    actions = torch.tensor([s.action for s in samples], device=device)
    old_logp = torch.tensor([s.logp for s in samples], device=device)
    target = torch.tensor([s.target for s in samples], device=device)
    advantage = target - torch.tensor([s.value for s in samples], device=device)
    std = advantage.std(unbiased=False).clamp_min(cfg["advantage_min_std"])
    advantage = (advantage - advantage.mean()) / std
    totals = torch.zeros(6, device=device)
    count = 0
    model.train()
    reference.eval()
    for _ in range(cfg["epochs"]):
        for inds in torch.randperm(len(samples)).split(cfg["minibatch"]):
            if budget is not None:
                budget()
            optimizer.zero_grad(set_to_none=True)
            for group in micro_indices(samples, inds.tolist()):
                idx = torch.tensor(group, device=device)
                batch = batch_positions([samples[i] for i in group], device)
                logits, values = model(*batch)
                dist = Categorical(logits=logits / cfg["temperature"])
                log_ratio = dist.log_prob(actions[idx]) - old_logp[idx]
                ratio = log_ratio.exp()
                actor = -torch.minimum(ratio * advantage[idx],
                    ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * advantage[idx]).mean()
                critic = (values - target[idx]).square().mean()
                entropy = dist.entropy().mean()
                with torch.no_grad():
                    anchor_logits = reference(*batch)
                anchor = reference_kl(anchor_logits, logits, batch[-1]).mean()
                loss = 0.5 * critic if warmup else actor + 0.5 * critic - cfg["entropy_weight"] * entropy + cfg["anchor_kl_weight"] * anchor
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite entity PPO loss")
                (loss * len(group) / len(inds)).backward()
                with torch.no_grad():
                    approx_kl = (ratio - 1 - log_ratio).mean()
                    clipped = ((ratio - 1).abs() > cfg["clip"]).float().mean()
                    totals += len(group) * torch.stack((actor, critic, entropy, anchor, approx_kl, clipped))
                count += len(group)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_gradient_norm"], error_if_nonfinite=True)
            optimizer.step()
    if warmup and any(not torch.equal(p, q) for p, q in zip(model.policy.parameters(), reference.parameters(), strict=True)):
        raise RuntimeError("Actor changed during critic-only warmup")
    return dict(zip(("policy_loss", "value_loss", "entropy", "anchor_kl", "approx_kl", "clip_fraction"),
                    (totals / count).tolist(), strict=True))


def run_ppo(args, driver, initial, vocab, plan, cfg=PPO):
    from scripts.study_teacher_guidance import check_budget, progress
    from scripts.train_alphadefect_ppo import Engines, write_json
    from sts2_rl.entity_student import RAW_SCHEMA
    device = torch.device(args.student_device)
    reference = deepcopy(initial).to(device).eval().requires_grad_(False)
    torch.manual_seed(20261209)
    model = EntityActorCritic(deepcopy(initial)).to(device)
    optimizer = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=cfg["learning_rate"]),
                                  dict(params=model.value.parameters(), lr=cfg["value_learning_rate"])])
    latest, history = args.out / "latest.pt", []
    n = 0
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=True)
        if ck["plan"] != plan or not 0 <= ck["updates"] <= cfg["updates"]:
            raise ValueError("PPO resume provenance differs")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        n, history = ck["updates"], ck["history"]
        if len(history) != n:
            raise ValueError("PPO checkpoint history mismatch")
    with Engines(args, "ppo-training", args.envs) as engines:
        while n < cfg["updates"]:
            check_budget(args)
            progress(args, "ppo-fit", n, cfg["updates"])
            torch.manual_seed(20261209 + n)
            rows, samples = [], []
            start = n * cfg["runs_per_update"]
            seeds = [f"AR7PT{i:06X}" for i in range(start, start + cfg["runs_per_update"])]
            for offset in range(0, len(seeds), args.envs):
                part, batch = collect_episodes(engines, seeds[offset:offset + args.envs], model, args, cfg)
                rows.extend(part)
                samples.extend(batch)
            if [r["seed"] for r in rows] != seeds:
                raise ValueError("PPO seed sequence differs")
            outcomes = Counter(r["outcome"] for r in rows)
            if outcomes["won"] + outcomes["lost"] < cfg["minimum_complete_runs"]:
                raise RuntimeError("Too many unknown run outcomes; no PPO update")
            metrics = ppo_update(model, reference, optimizer, samples, cfg,
                                 warmup=n < cfg["critic_warmup_updates"], budget=lambda: check_budget(args))
            n += 1
            row = dict(update=n, outcomes=dict(outcomes), decisions=sum(r["decisions"] for r in rows),
                       trained_decisions=len(samples), critic_only=n <= cfg["critic_warmup_updates"],
                       metrics=metrics, runs=rows)
            history.append(row)
            driver.save_pt(latest, dict(plan=plan, updates=n, model=model.state_dict(),
                                        optimizer=optimizer.state_dict(), history=history))
            write_json(args.out / "training-history.json", dict(updates=history))
            progress(args, "ppo-fit", n, cfg["updates"])
            print(f"PPO {n}/{cfg['updates']}: wins={outcomes['won']}/{len(rows)}, "
                  f"anchor_kl={metrics['anchor_kl']:.5f}, decisions={len(samples)}, critic_only={row['critic_only']}", flush=True)
            del samples
    # Export the final actor only; always evaluate the predeclared update count.
    output, receipt = args.out / "P1.pt", args.out / "P1-fit.json"
    if receipt.exists():
        result = read(receipt)
        if digest(output) != result["checkpoint_sha256"] or result["updates"] != n:
            raise ValueError("PPO final export differs")
    else:
        driver.save_pt(output, dict(schema=RAW_SCHEMA, arm="P1", vocab_sha256=vocab,
            architecture="attention", width=64, layers=2, updates=n, init_sha256=FROZEN["C1"],
            state={k: v.detach().cpu() for k, v in model.policy.state_dict().items()},
            train_seeds=sorted(seed_group("AR7PT", cfg["updates"] * cfg["runs_per_update"])),
            validation_seeds=[], training_plan_sha256=canonical(plan)))
        result = dict(checkpoint_sha256=digest(output), updates=n, actor_updates=n-cfg["critic_warmup_updates"],
                      parameters=sum(p.numel() for p in model.policy.parameters()),
                      interactions=sum(r["decisions"] for r in history),
                      trained_decisions=sum(r["trained_decisions"] for r in history),
                      training_outcomes=dict(sum((Counter(r["outcomes"]) for r in history), Counter())))
        write_json(receipt, result)
    del model, reference, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    policy, _ = driver.load_entity(output, "P1", vocab, result["checkpoint_sha256"])
    return policy, result


def ppo_preflight(args, initial):
    """Exercise the real engine, legal mask and a throwaway actor-critic update."""
    from scripts.study_teacher_guidance import check_visible
    from scripts.train_alphadefect_ppo import Engines, request, outcome
    from sts2_rl.entity_student import public_position
    a = copy(args)
    a.out = args.out / "preflight"
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.student_device)
    actor = deepcopy(initial).to(device).eval()
    model = EntityActorCritic(deepcopy(initial)).to(device).eval()
    found = None
    with Engines(a, "ppo-smoke", 1) as engines:
        obs, error = engines.call({0: request("AR7PQ000000")})[0]
        for step in range(32):
            status, reason = outcome(obs, error, step, 6000)
            if status is not None:
                raise RuntimeError(f"PPO smoke ended before a decision: {status}, {reason}")
            check_visible(obs)
            if obs.num_actions > 1:
                position = public_position(obs)
                sample = Sample(position, 0, 0.0, 0.0)
                batch = batch_positions([sample], device)
                with torch.no_grad():
                    logits, value = model(*batch)
                    torch.testing.assert_close(logits, actor(*batch), atol=1e-5, rtol=1e-5)
                    dist = Categorical(logits=logits / PPO["temperature"])
                    action = dist.sample()
                    sample.action = action.item()
                    sample.logp = dist.log_prob(action).item()
                    sample.value = value.item()
                found = sample
                obs, error = engines.call({0: dict(op="step", action=sample.action)})[0]
                if error is not None or obs.stuck:
                    raise RuntimeError("PPO smoke selected an invalid engine transition")
                if not obs.done:
                    check_visible(obs)
                break
            obs, error = engines.call({0: dict(op="step", action=0)})[0]
    if found is None:
        raise RuntimeError("No multi-action smoke observation")
    # Synthetic targets ONLY for a discarded model to test forward/backward on
    # the actual format-28 frame. Never enter training or evaluation data.
    other = copy(found)
    other.target = 1.0
    cfg = dict(PPO, epochs=1, minibatch=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ppo_update(model, actor, optimizer, [found, other], cfg, warmup=True)
    ppo_update(model, actor, optimizer, [found, other], cfg)
    print("PPO engine, legal action, actor identity and discarded backward smoke passed.", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dagger", "ppo"), required=True)
    for name in ("source", "dagger-source", "replication-source", "ar5-source", "ar6-source",
                 "payload", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours < 0:
        parser.error("Invalid time budget")
    for name in ("source", "dagger_source", "replication_source", "ar5_source", "ar6_source",
                 "payload", "upstream", "game_bin", "dotnet"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    if any(args.out == p.parent or p.parent in args.out.parents for p in
           (args.source, args.dagger_source, args.replication_source, args.ar5_source, args.ar6_source)):
        parser.error("AR7 output cannot modify prior experiments")
    args.prefix, args.eval_count = "AR4", 2048  # source verification must use original AR4 configuration
    args.student_device = args.teacher_device = "cuda"
    args.envs, args.engine_timeout, args.combat_stride = 4, 45, 3
    args.fit_updates, args.batch_size = FIT, BATCH
    args.collect_count, args.validation_count = COLLECT, VALIDATE
    args.teacher = args.payload / "ironclad_ema_v24782.pt"
    args.init = args.payload / "student-00000016.pt"
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools"), str(args.payload)]
    from scripts.train_alphadefect_ppo import run_lock, write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    from sts2_rl.student import vocabulary_hash
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    driver, policies, original, provenance = load_sources(args, vocab)
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    if args.mode == "dagger":
        if driver.CONTINUATION["B1"] != (2, 1, 1) or driver.LR != 1e-4:
            raise ValueError("Unexpected AR3 sampler or learning rate")
        for kind in ("train", "val"):
            driver.source_paths(args, original, kind)
    else:
        ppo_preflight(args, policies["C1"])
    print(f"AR7 {args.mode}: source checkpoints and CUDA verified", flush=True)
    if args.preflight:
        return
    args.prefix, args.eval_count = ("AR7" if args.mode == "dagger" else "AR7P"), EVAL
    args.deadline = monotonic() + args.max_hours * 3600 if args.max_hours else None
    primary = "D1_minus_D0" if args.mode == "dagger" else "P1_minus_C1"
    protocol = dict(collectors=COLLECTORS, collect_count=COLLECT, validation_count=VALIDATE,
                    collect_prefix="AR7S", validation_prefix="AR7VS", fit_updates=FIT,
                    batch_size=BATCH, lr=1e-4, sample_quarters=[2, 1, 1]) if args.mode == "dagger" else PPO
    plan = dict(schema="entity-ar7-v1", mode=args.mode, driver_sha256=digest(Path(__file__)),
                provenance=provenance, vocabulary_sha256=vocab, frozen=FROZEN, init=FROZEN["C1"],
                audit="source_qualified_not_new_mutation_test", protocol=protocol,
                eval_prefix=args.prefix + "E", planned_seeds=EVAL, evaluation="greedy",
                envs=args.envs, engine_timeout=args.engine_timeout, primary_comparison=primary,
                primary_metric="whole_run_wins")
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        checked_write(args.out / "manifest.json", plan, write_json)
        progress = args.out / "progress.json"
        try:
            models, training = {"C1": policies["C1"]}, {}
            if args.mode == "dagger":
                teacher = driver.Teacher(args)
                for arm, collector in COLLECTORS.items():
                    write_json(progress, dict(status="running", phase="train-" + arm))
                    models[arm], training[arm] = fit_arm(args, driver, arm, policies["C1"],
                        deepcopy(policies[collector]), original, vocab, teacher)
                del teacher
                torch.cuda.empty_cache()
                contrasts = (("D0", "D1"), ("C1", "D1"), ("C1", "D0"))
            else:
                models["P1"], training["P1"] = run_ppo(args, driver, policies["C1"], vocab, plan)
                contrasts = (("C1", "P1"),)
            evaluation, comparisons = driver.evaluate(args, models, contrasts)
            summary = dict(status="complete", audit=plan["audit"], plan=plan, training=training,
                           evaluation=evaluation, comparisons=comparisons, primary_comparison=primary,
                           primary_metric=plan["primary_metric"], eval_prefix=plan["eval_prefix"], planned_seeds=EVAL)
            write_json(args.out / "summary.json", summary)
            write_json(progress, dict(status="complete"))
            print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
        except BudgetElapsed:
            write_json(progress, dict(read(progress) if progress.exists() else {}, status="paused"))
            print("Budget reached. Resume the same manifest; any incomplete PPO update is discarded.", flush=True)
        except BaseException:
            write_json(progress, dict(read(progress) if progress.exists() else {}, status="failed"))
            raise


if __name__ == "__main__":
    main()
