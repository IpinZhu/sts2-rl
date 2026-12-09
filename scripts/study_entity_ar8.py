"""AR8: frozen common-seed comparison and temperature/behavior diagnostics."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import torch


AR7_SHA = "963fdc6a228a135e4ca47bcf6ebe474626624dd012575f3e1d8425fca801d5c9"
FROZEN = {
    "C1": "e0bb57106090af2b1bbd15fef7d84151ec35de79f05c3cd947435061a0379775",
    "D0": "214e3e5212ad21cc031434cf902f23993dc2e2bc189d1f96db5dd1b121c72fe4",
    "D1": "6b2f583d5fac85447c8ca7911070d55871ca9c7d954786d210a3cca7d1a3b02d",
    "P1": "f060ea490ee9382b5a41ebe8f9a8eb56d03abe5b749eb86f06392fe2a97fbe87",
}
DAGGER = {
    "D0": dict(collector="B1", dataset_sha256="ac8a135d12e1d8244c3cb0ebc827ee0b0d0b86245bebe01f27ba6dcd4eafa7a4",
               internal_checkpoint_sha256="75338a4af811ae93c9ad6c671dee4cfcc17ac17b2be40f0ee01642324c0e65e5"),
    "D1": dict(collector="C1", dataset_sha256="218d979eef1e575ff9101a1212bcf7927bb380a84634fcd90b3e459abe0316f9",
               internal_checkpoint_sha256="d1eaf507a78563f151905e76c4757253366f62297130ec68a025e30b49b034a6"),
}
TEMPERATURES = {
    "C1_greedy": ("C1", 0.0), "C1_T020": ("C1", 0.2), "C1_T035": ("C1", 0.35),
    "C1_T050": ("C1", 0.5), "C1_T070": ("C1", 0.7),
    "P1_greedy": ("P1", 0.0), "P1_T070": ("P1", 0.7),
}
CONFIRM_SEEDS, DIAGNOSTIC_SEEDS = 2048, 256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_module(path):
    if digest(path) != AR7_SHA:
        raise ValueError("AR7 driver digest differs")
    spec = importlib.util.spec_from_file_location("_frozen_ar7", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def seed_group(prefix, n):
    return {f"{prefix}{i:06X}" for i in range(n)}


def verify_new_seeds(original, ar3):
    groups = [original["train_seeds"], original["validation_seeds"], ar3["new_train_seeds"]]
    groups += [seed_group(prefix, n) for prefix, n in (
        ("AR1E", 256), ("AR2E", 2048), ("AR3E", 512), ("AR3Q", 8), ("AR3A", 4),
        ("AR3VS", 32), ("AR4E", 2048), ("AR5S", 128), ("AR5VS", 32), ("AR5E", 512),
        ("AR6E", 2048), ("AR7S", 128), ("AR7VS", 32), ("AR7E", 512),
        ("AR7PT", 256), ("AR7PE", 512), ("AR7PQ", 1),
        ("AR8E", CONFIRM_SEEDS), ("AR8TE", DIAGNOSTIC_SEEDS))]
    seen = set()
    for group in groups:
        if len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("AR8 seed collision")
        seen.update(group)


def verify_ar7(ar7, mode, plan, report, provenance, vocab):
    protocol = dict(collectors=ar7.COLLECTORS, collect_count=128, validation_count=32,
                    collect_prefix="AR7S", validation_prefix="AR7VS", fit_updates=4096,
                    batch_size=64, lr=1e-4, sample_quarters=[2, 1, 1]) if mode == "dagger" else ar7.PPO
    prefix, primary = ("AR7E", "D1_minus_D0") if mode == "dagger" else ("AR7PE", "P1_minus_C1")
    expected = dict(schema="entity-ar7-v1", mode=mode, driver_sha256=AR7_SHA,
                    provenance=provenance, vocabulary_sha256=vocab, frozen=ar7.FROZEN,
                    init=FROZEN["C1"], audit="source_qualified_not_new_mutation_test", protocol=protocol,
                    eval_prefix=prefix, planned_seeds=512, evaluation="greedy", envs=4,
                    engine_timeout=45, primary_comparison=primary, primary_metric="whole_run_wins")
    if (plan != expected or report["plan"] != plan or report["status"] != "complete"
            or report["audit"] != expected["audit"] or report["primary_comparison"] != primary
            or report["eval_prefix"] != prefix or report["planned_seeds"] != 512):
        raise ValueError(f"AR7 {mode} plan differs")
    counts = (("C1", 223, 512, 0), ("D0", 245, 512, 0), ("D1", 246, 511, 1)) if mode == "dagger" else (
        ("C1", 218, 512, 0), ("P1", 187, 512, 0))
    for arm, wins, complete, unknown in counts:
        row = report["evaluation"][arm]
        if (row["outcomes"]["won"], row["complete"], row["unknown"]) != (wins, complete, unknown):
            raise ValueError(f"AR7 {mode} result differs: {arm}")
    contrasts = (("D1_minus_D0", 511, 1, 86, 84), ("D1_minus_C1", 511, 1, 95, 72),
                 ("D0_minus_C1", 512, 0, 101, 79)) if mode == "dagger" else (("P1_minus_C1", 512, 0, 75, 106),)
    for contrast, complete, unknown, gained, lost in contrasts:
        r = report["comparisons"][contrast]["wins"]
        if tuple(r[k] for k in ("complete_pairs", "unknown_pairs", "gained", "lost")) != (complete, unknown, gained, lost):
            raise ValueError(f"AR7 paired result differs: {contrast}")
    if mode == "dagger":
        for arm, spec in DAGGER.items():
            t = report["training"][arm]
            if (t["updates"] != 4096 or t["parameters"] != 387521 or t["checkpoint_sha256"] != FROZEN[arm]
                    or any(t[k] != v for k, v in spec.items())):
                raise ValueError(f"AR7 training report differs: {arm}")
    else:
        expected_training = dict(checkpoint_sha256=FROZEN["P1"], updates=16, actor_updates=14,
            parameters=387521, interactions=99921, trained_decisions=88587, training_outcomes={"lost":227,"won":29})
        if report["training"]["P1"] != expected_training:
            raise ValueError("AR7 PPO training report differs")


def verify_history(history, result):
    if len(history) != 16:
        raise ValueError("Expected 16 finished PPO updates")
    totals = Counter()
    decisions = trained = 0
    compact = []
    for i, row in enumerate(history):
        seeds = [f"AR7PT{j:06X}" for j in range(16*i, 16*(i+1))]
        runs = row["runs"]
        outcomes = Counter(r["outcome"] for r in runs)
        if (row["update"] != i+1 or row["critic_only"] != (i < 2)
                or [r["seed"] for r in runs] != seeds or row["outcomes"] != dict(outcomes)
                or row["decisions"] != sum(r["decisions"] for r in runs)
                or not 0 <= row["trained_decisions"] <= row["decisions"]):
            raise ValueError(f"AR7 history inconsistent at update {i+1}")
        metrics = row["metrics"]
        fields = ("policy_loss", "value_loss", "entropy", "anchor_kl", "approx_kl", "clip_fraction")
        if any(not math.isfinite(metrics[k]) for k in fields):
            raise ValueError("Invalid AR7 training metric")
        totals.update(outcomes)
        decisions += row["decisions"]
        trained += row["trained_decisions"]
        compact.append(dict(update=i+1, critic_only=row["critic_only"], won=outcomes["won"],
            lost=outcomes["lost"], unknown=16-outcomes["won"]-outcomes["lost"],
            decisions=row["decisions"], trained_decisions=row["trained_decisions"], **metrics))
    if dict(totals) != result["training_outcomes"] or (decisions, trained) != (result["interactions"], result["trained_decisions"]):
        raise ValueError("AR7 history totals differ")
    return dict(updates=compact, winless_updates=sum(r["won"] == 0 for r in compact),
                warmup_wins=sum(r["won"] for r in compact[:2]), actor_phase_wins=sum(r["won"] for r in compact[2:]),
                max_anchor_kl=max(r["anchor_kl"] for r in compact), final_anchor_kl=compact[-1]["anchor_kl"])


def load_sources(args, vocab):
    ar7 = frozen_module(args.ar7_dagger.parent / f"driver-{AR7_SHA}.py")
    if digest(args.ar7_ppo.parent / f"driver-{AR7_SHA}.py") != AR7_SHA:
        raise ValueError("AR7 PPO driver differs")
    driver, policies, original, provenance = ar7.load_sources(args, vocab)
    verify_new_seeds(original, read(args.dagger_source / "dataset.json"))
    old_train, old_val = set(original["train_seeds"]), set(original["validation_seeds"])
    train, val = seed_group("AR7S", 128), seed_group("AR7VS", 32)
    sources = {}
    for mode, root in (("dagger", args.ar7_dagger), ("ppo", args.ar7_ppo)):
        plan, report = read(root/"manifest.json"), read(root/"summary.json")
        verify_ar7(ar7, mode, plan, report, provenance, vocab)
        sources[mode] = dict(manifest_sha256=canonical(plan), summary_sha256=digest(root/"summary.json"))
    for arm, spec in DAGGER.items():
        branch = args.ar7_dagger/arm
        dataset = read(branch/"dataset.json")
        if (canonical(dataset) != spec["dataset_sha256"] or dataset["collector"] != spec["collector"]
                or dataset["collector_sha256"] != ar7.FROZEN[spec["collector"]]
                or dataset["init_sha256"] != FROZEN["C1"] or set(dataset["old_train_seeds"]) != old_train
                or set(dataset["new_train_seeds"]) != train or set(dataset["validation_seeds"]) != old_val | val):
            raise ValueError(f"AR7 dataset differs: {arm}")
        receipt = dict(checkpoint_sha256=FROZEN[arm], internal_checkpoint_sha256=spec["internal_checkpoint_sha256"])
        if read(branch/"export.json") != receipt or digest(branch/"B1.pt") != spec["internal_checkpoint_sha256"]:
            raise ValueError(f"AR7 export source differs: {arm}")
        model, ck = driver.load_entity(args.ar7_dagger/f"{arm}.pt", arm, vocab, FROZEN[arm])
        if (ck["updates"] != 4096 or ck["data_sha256"] != spec["dataset_sha256"]
                or ck["init_sha256"] != FROZEN["C1"] or ck["collector_sha256"] != ar7.FROZEN[spec["collector"]]
                or ck["internal_checkpoint_sha256"] != spec["internal_checkpoint_sha256"]
                or set(ck["train_seeds"]) != old_train | train or set(ck["validation_seeds"]) != old_val | val):
            raise ValueError(f"AR7 checkpoint metadata differs: {arm}")
        policies[arm] = model
    root = args.ar7_ppo
    plan, report = read(root/"manifest.json"), read(root/"summary.json")
    model, ck = driver.load_entity(root/"P1.pt", "P1", vocab, FROZEN["P1"])
    if (ck["updates"] != 16 or ck["init_sha256"] != FROZEN["C1"]
            or ck["training_plan_sha256"] != canonical(plan) or set(ck["train_seeds"]) != seed_group("AR7PT", 256)
            or ck["validation_seeds"] or read(root/"P1-fit.json") != report["training"]["P1"]):
        raise ValueError("AR7 P1 export metadata differs")
    history = read(root/"training-history.json")["updates"]
    latest = torch.load(root/"latest.pt", map_location="cpu", weights_only=True)
    if latest["plan"] != plan or latest["updates"] != 16 or latest["history"] != history:
        raise ValueError("AR7 PPO history differs from final checkpoint")
    for k, value in ck["state"].items():
        if not torch.equal(value, latest["model"]["policy."+k]):
            raise ValueError("P1 exported actor differs from final PPO state")
    diagnostic = verify_history(history, report["training"]["P1"])
    policies["P1"] = model
    return driver, {arm: policies[arm] for arm in FROZEN}, dict(provenance, ar7=sources), diagnostic


def rng_key(seed):
    # Separate deterministic stream for each game; independent of lane order
    # and reused across temperature arms on the same diagnostic game seed.
    return int.from_bytes(sha256(("AR8-action-rng:"+seed).encode()).digest()[:8], "big") & ((1<<63)-1)


def choose_action(logits, temperature, generator):
    if temperature == 0:
        return int(logits.argmax())
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("Invalid temperature")
    probabilities = (logits / temperature).softmax(-1)
    return int(torch.multinomial(probabilities, 1, generator=generator))


@torch.inference_mode()
def diagnostic_rollout(engines, seeds, model, temperature, args):
    from scripts.train_alphadefect_ppo import Game, episode, outcome, request, set_frame
    from scripts.study_teacher_guidance import check_visible, check_budget
    from sts2_rl.entity_student import collate_public, public_position
    device = next(model.parameters()).device
    games = [Game(seed) for seed in seeds]
    generators = [torch.Generator(device=device).manual_seed(rng_key(seed)) for seed in seeds]
    stats = [Counter() for _ in seeds]
    rows = [None] * len(seeds)
    replies = engines.call({i: request(seed) for i, seed in enumerate(seeds)})
    while replies:
        check_budget(args)
        actions, live = {}, {}
        for i, (obs, error) in replies.items():
            game = games[i]
            status, reason = outcome(obs, error, game.decisions, 6000)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            set_frame(game, obs)
            if status is not None:
                row = episode(game, status, reason)
                row["sampling"] = dict(stats[i])
                rows[i] = row
                if status == "engine_failed":
                    engines.replace(i)
            else:
                check_visible(obs)
                # Keep the exact original greedy forward batch (incl. forced
                # choices); stochastic arms skip only trivial single choices.
                if temperature > 0 and obs.num_actions == 1:
                    actions[i] = 0
                else:
                    live[i] = obs
        if live:
            ids = list(live)
            positions = [public_position(live[i]) for i in ids]
            batch = tuple(t.to(device) for t in collate_public(positions))
            logits = model(*batch)
            for i, row in zip(ids, logits, strict=True):
                obs = live[i]
                legal = row[:obs.num_actions]
                action = choose_action(legal, temperature, generators[i])
                actions[i] = action
                if obs.num_actions > 1:
                    category = "combat" if obs.in_combat else "strategy"
                    stats[i][category+"_choices"] += 1
                    stats[i][category+"_non_greedy"] += int(action != int(legal.argmax()))
        for i in actions:
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=a) for i,a in actions.items()}) if actions else {}
    return rows


def diagnose(args, driver, models):
    from scripts.train_alphadefect_ppo import Engines, write_json
    from scripts.study_teacher_guidance import check_budget, progress
    seeds = [f"AR8TE{i:06X}" for i in range(DIAGNOSTIC_SEEDS)]
    evaluated, diagnostics = {}, {}
    for name, (arm, temperature) in TEMPERATURES.items():
        folder = args.out/("eval-"+name)
        folder.mkdir(exist_ok=True)
        model = models[arm].to(args.student_device).eval()
        rows = []
        with Engines(args, "eval-"+name, args.envs) as engines:
            for offset in range(0, len(seeds), args.envs):
                batch = seeds[offset:offset+args.envs]
                path = folder/f"{offset:06d}.json"
                if path.exists():
                    result = read(path)["runs"]
                else:
                    check_budget(args)
                    result = diagnostic_rollout(engines, batch, model, temperature, args)
                    write_json(path, dict(runs=result))
                if [r["seed"] for r in result] != batch:
                    raise ValueError("AR8 temperature seed mismatch")
                rows.extend(result)
                progress(args, "eval-"+name, len(rows), len(seeds))
                if len(rows) % 16 == 0 or len(rows) == len(seeds):
                    print(f"{name}: {len(rows)}/{len(seeds)}", flush=True)
        model.cpu()
        evaluated[name] = rows
        counts = sum((Counter(r["sampling"]) for r in rows), Counter())
        diagnostics[name] = dict(counts)
        for category in ("combat","strategy"):
            n = counts[category+"_choices"]
            diagnostics[name][category+"_non_greedy_rate"] = counts[category+"_non_greedy"]/n if n else None
    contrasts = tuple(("C1_greedy", name) for name in TEMPERATURES if name.startswith("C1_T")) + (
        ("C1_T070","P1_T070"), ("C1_greedy","P1_greedy"), ("P1_greedy","P1_T070"))
    evaluation, comparisons = driver.summarize(evaluated, seeds, contrasts)
    return evaluation, comparisons, diagnostics


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("confirm","diagnose"), required=True)
    for k in ("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger","ar7-ppo",
              "payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args = p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours < 0:
        p.error("Invalid time budget")
    for k in ("source","dagger_source","replication_source","ar5_source","ar6_source","ar7_dagger","ar7_ppo",
              "payload","upstream","game_bin","dotnet"):
        setattr(args,k,getattr(args,k).resolve(strict=True))
    args.out = args.out.resolve()
    if any(args.out == root.parent or root.parent in args.out.parents for root in
           (args.source,args.dagger_source,args.replication_source,args.ar5_source,args.ar6_source,args.ar7_dagger,args.ar7_ppo)):
        p.error("AR8 output must not modify prior experiments")
    args.prefix,args.eval_count="AR4",2048
    args.student_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    from sts2_rl.student import vocabulary_hash
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    driver,models,provenance,history=load_sources(args,vocab)
    torch.zeros(1,device="cuda"); torch.cuda.synchronize()
    print("AR8 source verification passed. AR7 PPO training history:", flush=True)
    print(json.dumps(history,indent=2,allow_nan=False),flush=True)
    if args.preflight: return
    confirm=args.mode=="confirm"
    args.prefix,args.eval_count=("AR8",CONFIRM_SEEDS) if confirm else ("AR8T",DIAGNOSTIC_SEEDS)
    args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
    primary="D1_minus_D0" if confirm else "C1_T070_minus_C1_greedy"
    plan=dict(schema="entity-ar8-v1",mode=args.mode,driver_sha256=digest(Path(__file__)),
              source_provenance=provenance,checkpoints=FROZEN,vocabulary_sha256=vocab,
              audit="source_qualified_not_new_mutation_test",eval_prefix=args.prefix+"E",planned_seeds=args.eval_count,
              primary_comparison=primary,primary_metric="whole_run_wins",envs=args.envs,engine_timeout=args.engine_timeout,
              evaluation="greedy" if confirm else "frozen-per-seed-temperature",
              temperatures=None if confirm else {k:list(v) for k,v in TEMPERATURES.items()},
              action_rng=None if confirm else "sha256(AR8-action-rng:seed), torch.Generator per episode")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        manifest=args.out/"manifest.json"
        if manifest.exists() and read(manifest)!=plan:
            raise ValueError("AR8 manifest changed; cannot resume")
        if not manifest.exists(): write_json(manifest,plan)
        write_json(args.out/"ar7-ppo-history.json",history)
        progress=args.out/"progress.json"
        try:
            if confirm:
                evaluation,comparisons=driver.evaluate(args,models,(("D0","D1"),("C1","D1"),("C1","D0"),("C1","P1")))
                extra={}
            else:
                evaluation,comparisons,sampling=diagnose(args,driver,models)
                extra=dict(sampling=sampling,ar7_ppo_history=history)
            result=dict(status="complete",plan=plan,primary_comparison=primary,primary_metric="whole_run_wins",
                        planned_seeds=args.eval_count,eval_prefix=args.prefix+"E",evaluation=evaluation,
                        comparisons=comparisons,**extra)
            write_json(args.out/"summary.json",result)
            write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; resume same manifest.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
