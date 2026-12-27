"""On-policy final-fight PPO with the frozen Boss student as initialization and KL reference."""

from collections import Counter
from copy import deepcopy
from math import isfinite
from pathlib import Path
from random import Random

import torch
from torch.distributions import Categorical

from scripts import local_boss_ppo_data as study
from scripts.local_boss_ppo_data import CFG, RNG, ROOT, WIDTH, arch, base, combat, data, source, training
from scripts.stable_g2 import ar7, greedy
from scripts.study_entity_followup import canonical_hash, load_entity


OUT = ROOT / "training"
MODEL = OUT / "BossPPO.pt"


def training_entries(recipe):
    train_ids = set(data.TRAIN)
    rows = [r for name in ("data0", "data1") for batch in training.verified_batches(name, recipe)
            for r in batch["rows"] if r["run"]["seed"] in train_ids and r["anchor"]
            and r["run"]["outcome"] in arch.NORMAL]
    if len(rows) != 1356 or len({r["run"]["seed"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate training prefixes")
    # Do not pass any archived suffix actions, teacher probabilities or outcomes to the rollout.
    return [dict(seed=r["run"]["seed"], anchor=r["anchor"], boss=r["boss"], tape=r["tape"]) for r in rows]


def schedule(rows):
    rng = Random(RNG)
    order = []
    size = CFG["runs_per_update"]
    if len(rows) < size:
        raise ValueError("Not enough distinct entries")
    while len(order) < CFG["updates"]*size:
        pool = list(rows)
        rng.shuffle(pool)
        tail = len(order) % size
        if tail:
            recent = {r["seed"] for r in order[-tail:]}
            pool.sort(key=lambda r: r["seed"] in recent)
        order.extend(pool)
    return [order[i*size:(i+1)*size] for i in range(CFG["updates"])]


@torch.inference_mode()
def rollout(engines, entries, g2, model):
    games = [arch.Game(r["seed"], decisions=len(r["tape"])) for r in entries]
    parts, samples, runs = [[] for _ in entries], [], [None]*len(entries)
    replies = engines.call({i: dict(arch.request(r["seed"]), replay=r["tape"]) for i, r in enumerate(entries)})
    model.eval()
    device = next(model.parameters()).device
    while replies:
        live, actions, active, fallback = {}, {}, {}, {}
        for i, (o, error) in replies.items():
            game, entry = games[i], entries[i]
            first = game.decisions == len(entry["tape"])
            status, reason = arch.outcome(o, error, game.decisions, CFG["max_decisions"])
            arch.set_frame(game, o)
            if status:
                if first and status != "engine_failed":
                    raise ValueError("Replay stopped before boss entry")
                runs[i] = dict(arch.episode(game, status, reason), boss=entry["boss"], sampled=len(parts[i]))
                samples.extend(ar7.finish_episode(parts[i], status))
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            if first and (not data.boss(o) or data.handoff.digest_frame(o) != entry["anchor"]):
                raise ValueError(f"Boss entry changed for {game.seed}")
            live[i] = o
            if o.num_actions == 1:
                actions[i] = 0
            elif data.boss(o):
                active[i] = arch.public_position(o)
            else:
                fallback[i] = arch.public_position(o)
        if active:
            logits, values = model(*arch.to_batch(list(active.values()), model.policy, device))
            dist = Categorical(logits=logits/CFG["temperature"])
            choices = dist.sample()
            for i, a, p, v in zip(active, choices.tolist(), dist.log_prob(choices).tolist(),
                                  values.tolist(), strict=True):
                actions[i] = a
                parts[i].append(ar7.Sample(active[i], a, p, v))
        if fallback:
            actions.update(zip(fallback, greedy(g2, list(fallback.values()), Counter()), strict=True))
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Illegal action")
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    return runs, samples


def validate(runs, samples, entries):
    complete = [r for r in runs if r["outcome"] in arch.NORMAL]
    if ([r["seed"] for r in runs] != [e["seed"] for e in entries]
            or len(complete) < CFG["minimum_complete_runs"] or not samples
            or len(samples) != sum(r["sampled"] for r in complete)
            or any(int(s.position.header[6]) != 2 or not int(s.position.header[11])
                   or int(s.position.tok_feats[0, 14]) != 3 or len(s.position.cand_ints) < 2
                   or s.target not in (0, 1) for s in samples)):
        raise ValueError("Invalid final-boss samples")


def training_plan(plan):
    return dict(plan, trainer=arch.digest(Path(__file__)), ppo=arch.digest(Path(ar7.__file__)),
                inputs={k: arch.digest(data.ROOT / k / "summary.json") for k in ("data0", "data1")})


def load(plan):
    summary = arch.read(OUT / "summary.json")
    recipe = training_plan(plan)
    if arch.read(OUT / "manifest.json") != recipe or summary["status"] != "complete":
        raise ValueError("Unexpected training plan")
    model, ck = load_entity(MODEL, "BossPPO", plan["vocab"], summary["checkpoint_sha256"])
    if (ck["init_sha256"] != study.frozen.BOSS_SHA or ck["plan_sha256"] != canonical_hash(recipe)
            or ck["scope"] != plan["scope"] or ck["updates"] != CFG["updates"]
            or not set(data.TRAIN) <= set(ck["train_seeds"])
            or set(study.TEST).intersection(ck["train_seeds"] + ck["validation_seeds"])
            or not all(torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Invalid Boss PPO export")
    return model.eval().requires_grad_(False), summary


def fit(args, g2, initial, ck, recipe, plan):
    batches = schedule(training_entries(recipe))
    torch.manual_seed(RNG)
    model = ar7.EntityActorCritic(deepcopy(initial).requires_grad_(True)).to(args.student_device)
    opt = torch.optim.AdamW([dict(params=model.policy.parameters(), lr=CFG["learning_rate"]),
                             dict(params=model.value.parameters(), lr=CFG["value_learning_rate"])])
    latest, history = OUT / "latest.pt", []
    if latest.exists():
        old = torch.load(latest, weights_only=True, map_location="cpu")
        if old["plan"] != plan:
            raise ValueError("Changed checkpoint recipe")
        history = old["history"]
        for i, h in enumerate(history):
            if [r["seed"] for r in h["runs"]] != [e["seed"] for e in batches[i]]:
                raise ValueError("Changed training order")
        model.load_state_dict(old["state"])
        opt.load_state_dict(old["optimizer"])
    size, total = CFG["runs_per_update"], CFG["updates"]*CFG["runs_per_update"]
    arch.progress(args, "boss-ppo", len(history)*size, total)
    with arch.Engines(args, "ppo", WIDTH) as engines:
        for n in range(len(history), len(batches)):
            torch.manual_seed(RNG+n)
            entries, runs, samples = batches[n], [], []
            for i in range(0, size, WIDTH):
                r, s = rollout(engines, entries[i:i+WIDTH], g2, model)
                runs.extend(r)
                samples.extend(s)
            validate(runs, samples, entries)
            warm = n < CFG["critic_warmup_updates"]
            kind = "critic" if warm else "ppo" if len({s.target for s in samples}) == 2 else "skip"
            torch.manual_seed(RNG+1000+n)
            metrics = {} if kind == "skip" else ar7.ppo_update(model, initial, opt, samples, CFG, warmup=warm)
            if not all(isfinite(v) for v in metrics.values()):
                raise ValueError("Nonfinite PPO metrics")
            history.append(dict(update=n+1, kind=kind, runs=runs, samples=len(samples), metrics=metrics))
            combat.storage.save(latest, dict(plan=plan, history=history, state=model.state_dict(), optimizer=opt.state_dict()))
            arch.progress(args, "boss-ppo", (n+1)*size, total)
            print(kind, n+1, Counter(r["outcome"] for r in runs), "KL", metrics.get("anchor_kl"), flush=True)
            del samples
    if (not all(torch.isfinite(p).all() for p in model.parameters())
            or all(torch.equal(p, q) for p, q in zip(model.policy.parameters(), initial.parameters(), strict=True))):
        raise ValueError("Invalid trained policy")
    combat.storage.save(MODEL, dict(schema=arch.RAW_SCHEMA, architecture="attention", width=64, layers=2,
                        arm="BossPPO", vocab_sha256=plan["vocab"], init_sha256=study.frozen.BOSS_SHA,
                        scope=plan["scope"], plan_sha256=canonical_hash(plan), updates=len(history),
                        train_seeds=ck["train_seeds"], validation_seeds=ck["validation_seeds"],
                        state={k: v.cpu() for k, v in model.policy.state_dict().items()}))
    arch.write_json(OUT / "history.json", dict(updates=history))
    arch.write_json(OUT / "summary.json", dict(status="complete", checkpoint_sha256=arch.digest(MODEL),
                    history=arch.digest(OUT / "history.json"), updates=dict(Counter(h["kind"] for h in history)),
                    samples=sum(h["samples"] for h in history), actor_samples=sum(h["samples"] for h in history if h["kind"] == "ppo"),
                    unique=len({r["seed"] for h in history for r in h["runs"]}),
                    outcomes=dict(Counter(r["outcome"] for h in history for r in h["runs"]))))


def main():
    args, g2, initial, ck, recipe, plan = study.prepare()
    args.out = OUT
    with source.running(OUT):
        manifest = training_plan(plan)
        base.bind(OUT, manifest)
        if not (OUT / "summary.json").exists():
            fit(args, g2, initial, ck, recipe, manifest)
        _, summary = load(plan)
        total = CFG["updates"]*CFG["runs_per_update"]
        arch.write_json(OUT / "progress.json", dict(status="complete", completed=total, planned=total))
        print(summary)


if __name__ == "__main__":
    main()
