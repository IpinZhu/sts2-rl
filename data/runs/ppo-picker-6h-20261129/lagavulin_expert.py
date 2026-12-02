"""Train a frozen-backbone PPO expert for the visible Act 1 Lagavulin encounter."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np
import torch
from torch.distributions import Categorical

from picker import CHECKPOINTS, Engines, NORMAL, checksum, compare_pairs, load_policy, paired, public_hash, rollout
from preference_picker import check_hash, prepare_engine, read
from scripts.train_alphadefect_ppo import atomic_write, write_json
from sts2_rl.online_ppo import ActorCritic, Decision, policy_batch, update


BOSS = "MONSTER.LAGAVULIN_MATRIARCH"
TRAIN_PREFIX = "M17T"
EVAL_PREFIX = "M17E"
REPLICATION_PREFIX = "M18E"
REPLICATION_COUNT = 2048
REPLICATION_HEAD = "3905d6ab3f3c160cf4f108b97e89af1b607692a978539e3b3b11afea96272df0"
TEMPERATURE = 0.7
LR = 2e-5
FOCUS_FLOORS = range(21, 26)
ENTOMANCER = "MONSTER.ENTOMANCER"
ENTOMANCER_REVIEW_SEED = "M18E000757"
HUNTER_REVIEW_SEED = "M18E0003A8"
FOUL_POTION_ACTION = "USE_POTION POTION.FOUL_POTION"


def make_expert(frozen):
    frozen.requires_grad_(False)
    policy = deepcopy(frozen)
    for name in ("context", "entity", "action"):
        setattr(policy, name, getattr(frozen, name))
    policy.score.requires_grad_(True)
    return ActorCritic(policy).to(frozen.entity.weight.device)


class Encounter:
    def __init__(self, model, labels, *, training=False):
        from sts2env.protocol import TokenKind, Zone

        self.model = model
        self.training = training
        self.creature = TokenKind.CREATURE
        self.enemy = Zone.ENEMY
        self.boss = labels.index(BOSS)
        self.entries = {}
        self.results = {}
        self.decisions = {}

    def observe(self, engines, lane, obs, status, step):
        if lane in self.results:
            return None
        if status is not None:
            if lane in self.entries:
                local = "lost" if status == "lost" else "unknown"
                self.finish(lane, local, 0 if local == "lost" else None, None)
            return None
        at_boss = obs.act == 0 and obs.floor == 17 and obs.in_combat
        if lane in self.entries:
            if at_boss:
                return "expert"
            public = engines.describe(obs, 0, np.zeros(obs.num_actions))
            self.finish(lane, "won", int(obs.hp), len(public["pot"]))
            return "stop" if self.training else None
        if at_boss:
            kinds, ids, zones = obs.tok_ints[:, :3].T
            if np.any((kinds == self.creature) & (ids == self.boss) & (zones == self.enemy)):
                public = engines.describe(obs, 0, np.zeros(obs.num_actions))
                self.entries[lane] = dict(step=step, sha256=public_hash(obs), hp=int(obs.hp),
                                          max_hp=int(obs.max_hp), potions=len(public["pot"]))
                self.decisions[lane] = []
                return "expert"
            return "stop" if self.training else None
        if self.training and (obs.act > 0 or obs.floor > 17):
            return "stop"
        return None

    def finish(self, lane, outcome, hp_after, potions_after):
        self.results[lane] = dict(outcome=outcome, entry=self.entries[lane], hp_after=hp_after,
                                  potions_after=potions_after)
        if self.training and outcome in NORMAL:
            self.decisions[lane][-1].reward = float(outcome == "won")

    def choose(self, batch, lanes):
        if not self.training:
            return self.model(*batch).argmax(dim=-1)
        logits, values = self.model(*batch)
        distribution = Categorical(logits=logits / TEMPERATURE)
        actions = distribution.sample()
        for (i, position), action, logp, value in zip(
                lanes, actions.tolist(), distribution.log_prob(actions).tolist(), values.tolist(), strict=True):
            self.decisions[i].append(Decision(position, action, logp, value, 0.))
        return actions


def run_training(args, engines, models, labels, model):
    frozen = models[0]
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    checkpoint = args.out / "train-state.pt"
    progress = dict(seeds=0, updates=0, elapsed_seconds=0., boss_outcomes={})
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.policy.score.load_state_dict(saved["score"])
        model.value.load_state_dict(saved["value"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if args.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
        progress = saved["progress"]
    counts = Counter(progress["boss_outcomes"])
    elapsed = progress["elapsed_seconds"]
    start = monotonic()
    deadline = start + args.train_seconds - elapsed if args.train_seconds else None
    while (args.updates is None or progress["updates"] < args.updates) and (
            deadline is None or monotonic() < deadline):
        model.eval()
        segments = []
        for _ in range(32):
            if len(segments) >= args.fights_per_update:
                break
            first = progress["seeds"]
            seeds = [f"{TRAIN_PREFIX}{i:06X}" for i in range(first, first + args.envs)]
            route = Encounter(model, labels, training=True)
            result = rollout(engines, seeds, *models, labels, args.device, deadline, args.step_limit,
                             combat_expert=route)
            if result is None:
                break
            progress["seeds"] += len(seeds)
            counts.update(row["outcome"] for row in route.results.values())
            segments.extend((route.decisions[i], 0.) for i, row in route.results.items() if row["outcome"] in NORMAL)
        metrics = {}
        if segments:
            metrics = update(model, optimizer, segments, device=args.device, gae_lambda=0.95, epochs=3,
                             minibatch=64, clip=0.2, entropy_weight=0.01, reference=frozen,
                             reference_kl_weight=0.1, sampling_temperature=TEMPERATURE, advantage_min_std=0.05)
            progress["updates"] += 1
        progress.update(elapsed_seconds=elapsed + monotonic() - start, boss_outcomes=dict(counts))
        saved = dict(progress=progress, score=model.policy.score.state_dict(), value=model.value.state_dict(),
                     optimizer=optimizer.state_dict(), rng=torch.get_rng_state())
        if args.device.type == "cuda":
            saved["cuda_rng"] = torch.cuda.get_rng_state(args.device)
        atomic_write(checkpoint, lambda path: torch.save(saved, path))
        print("TRAIN", json.dumps(dict(progress, **metrics)), flush=True)
    if not progress["updates"]:
        raise RuntimeError("No completed PPO update on the target encounter")
    return progress


def evaluate(args, engines, models, labels, expert, *, prefix=EVAL_PREFIX):
    output = args.out / "evaluation"
    output.mkdir(exist_ok=True)
    arms = {"reference": models[0], "expert": expert}
    whole = {name: [] for name in arms}
    encounters = {name: [] for name in arms}
    boss_pairs = []
    rescued_boss_followup = Counter()
    common_clear_hp, common_clear_potions = [], []
    for offset in range(0, args.eval_count, args.envs):
        seeds = [f"{prefix}{i:06X}" for i in range(offset, min(offset + args.envs, args.eval_count))]
        path = output / f"{offset:06d}.json"
        if path.is_file():
            batch = read(path)
        else:
            batch = {}
            for name, policy in arms.items():
                route = Encounter(policy, labels)
                _, rows = rollout(engines, seeds, *models, labels, args.device, None, args.step_limit,
                                  combat_expert=route)
                batch[name] = [dict(run=row, boss=route.results.get(i)) for i, row in enumerate(rows)]
        for arm in arms:
            if [row["run"]["seed"] for row in batch[arm]] != seeds:
                raise ValueError(f"Saved evaluation batch does not match {path}")
        for left, right in zip(batch["reference"], batch["expert"], strict=True):
            a, b = left["boss"], right["boss"]
            if a is not None and b is not None and a["entry"] != b["entry"]:
                raise RuntimeError(f"Different visible boss entry for {left['run']['seed']}")
            complete = left["run"]["outcome"] in NORMAL and right["run"]["outcome"] in NORMAL
            if complete and ((a is None) != (b is None) or (a is None and left["run"] != right["run"])):
                raise RuntimeError(f"Different trajectory outside the target fight for {left['run']['seed']}")
            if a is not None or b is not None:
                seed = left["run"]["seed"]
                boss_pairs.append(tuple(dict(seed=seed, outcome=boss["outcome"] if boss else "unknown")
                                        for boss in (a, b)))
            if a and b and a["outcome"] == b["outcome"] == "won":
                common_clear_hp.append(b["hp_after"] - a["hp_after"])
                common_clear_potions.append(b["potions_after"] - a["potions_after"])
            if a and b and (a["outcome"], b["outcome"]) == ("lost", "won"):
                rescued_boss_followup["boss_clears_gained"] += 1
                rescued_boss_followup["final_boss_reached"] += right["run"]["boss_entry"] is not None
                rescued_boss_followup["whole_run_won"] += right["run"]["outcome"] == "won"
                rescued_boss_followup["whole_run_unknown"] += right["run"]["outcome"] not in NORMAL
        if not path.is_file():
            write_json(path, batch)
        for name, rows in batch.items():
            whole[name].extend(row["run"] for row in rows)
            encounters[name].extend(row["boss"] for row in rows if row["boss"] is not None)
        end = offset + len(seeds)
        if end % 64 == 0 or end == args.eval_count:
            print(f"EVAL {end}/{args.eval_count}", flush=True)
    results = {}
    for name, results_at_boss in encounters.items():
        wins = [row for row in results_at_boss if row["outcome"] == "won"]
        results[name] = dict(
            whole_run=dict(Counter(row["outcome"] for row in whole[name])),
            boss=dict(Counter(row["outcome"] for row in results_at_boss)),
            clear_hp_median=median(row["hp_after"] for row in wins) if wins else None,
            clear_potions_median=median(row["potions_after"] for row in wins) if wins else None,
        )
    local = paired(boss_pairs, lambda row: row["outcome"] == "won", len(boss_pairs)) if boss_pairs else None
    common_clear = dict(pairs=len(common_clear_hp),
                        expert_minus_reference_hp_median=median(common_clear_hp) if common_clear_hp else None,
                        expert_minus_reference_potions_median=median(common_clear_potions) if common_clear_potions else None)
    return dict(seeds=args.eval_count, arms=results, boss_clear=local, both_clear=common_clear,
                rescued_boss_followup=dict(rescued_boss_followup),
                whole_run=compare_pairs(zip(whole["reference"], whole["expert"], strict=True), args.eval_count))


def prepare_output(path, plan):
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "manifest.json"
    if manifest.is_file():
        if read(manifest) != plan:
            raise ValueError("Saved expert run has a different manifest")
    else:
        if any(path.iterdir()):
            raise ValueError("Saved expert results have no manifest")
        write_json(manifest, plan)


def replicate(args, ref, models, labels, model_paths):
    source = args.replicate
    original = read(source / "manifest.json")
    report = read(source / "summary.json")
    training = read(source / "train-summary.json")
    expected = dict(encounter=BOSS, models=[checksum(path) for path in model_paths],
                    engine_sha256=ref["engine_sha256"], vocab_sha256=ref["vocab_sha256"],
                    envs=args.envs, step_limit=args.step_limit, eval_count=512, primary="boss_clear",
                    train_prefix=TRAIN_PREFIX, eval_prefix=EVAL_PREFIX)
    if (report["status"] != "complete" or report["plan"] != original or report["training"] != training
            or any(original.get(key) != value for key, value in expected.items())
            or training["sha256"] != REPLICATION_HEAD):
        raise ValueError("Expected the completed 512-seed evaluation and its original expert checkpoint")
    if REPLICATION_PREFIX in {TRAIN_PREFIX, EVAL_PREFIX, ref["train_prefix"], ref["eval_prefix"]}:
        raise ValueError("Replication seed prefix overlaps a prior cohort")
    head = check_hash(source / "expert-head.pt", REPLICATION_HEAD)
    expert = make_expert(models[0]).policy
    expert.score.load_state_dict(torch.load(head, map_location="cpu", weights_only=True))
    plan = dict(**(expected | {"eval_prefix": REPLICATION_PREFIX, "eval_count": args.eval_count}),
                source_head_sha256=REPLICATION_HEAD, source_eval_prefix=original["eval_prefix"],
                source_eval_count=original["eval_count"], evaluation="greedy")
    prepare_output(args.out, plan)
    print("LAGAVULIN REPLICATION", json.dumps(plan), flush=True)
    runtime = Namespace(out=args.out, engine_timeout=45)
    with Engines(runtime, "lagavulin-replication", args.envs) as engines:
        evaluation = evaluate(args, engines, models, labels, expert.eval(), prefix=REPLICATION_PREFIX)
    summary = dict(status="complete", plan=plan, evaluation=evaluation)
    write_json(args.out / "summary.json", summary)
    print("SUMMARY", json.dumps(summary), flush=True)


def rescue_batches(run, plan, evaluation):
    batches = []
    followup = Counter()
    for offset in range(0, plan["eval_count"], plan["envs"]):
        seeds = [f"{plan['eval_prefix']}{i:06X}" for i in
                 range(offset, min(offset + plan["envs"], plan["eval_count"]))]
        batch = read(run / "evaluation" / f"{offset:06d}.json")
        for arm in ("reference", "expert"):
            if [row["run"]["seed"] for row in batch[arm]] != seeds:
                raise ValueError(f"Saved {arm} seed order differs at offset {offset}")
        expert_rows = batch["expert"]
        targets = {}
        for lane, (left, right) in enumerate(zip(batch["reference"], expert_rows, strict=True)):
            a, b = left["boss"], right["boss"]
            if not (a and b and (a["outcome"], b["outcome"]) == ("lost", "won")):
                continue
            row = right["run"]
            if a["entry"] != b["entry"] or row["outcome"] not in NORMAL:
                raise ValueError(f"Invalid rescued Boss pair for {row['seed']}")
            targets[lane] = b
            followup["boss_clears_gained"] += 1
            followup["final_boss_reached"] += row["boss_entry"] is not None
            followup["whole_run_won"] += row["outcome"] == "won"
        if targets:
            batches.append((seeds, expert_rows, targets))
    if followup != Counter(evaluation["rescued_boss_followup"]):
        raise ValueError("Saved rescues disagree with the replication summary")
    return batches


def observe_opening(opening, room, obs, public, action, labels, action_kind):
    previous = opening.pop("previous", None)
    hp, max_hp = int(obs.hp), int(obs.max_hp)
    fight = opening.get("active_fight")
    in_same_fight = fight is not None and obs.in_combat and room == (1, fight["floor"])
    if fight is not None and not in_same_fight:
        fight.update(outcome="won", hp_out=hp, max_hp_out=max_hp, exit_act=room[0] + 1, exit_floor=room[1],
                     potions_out=[labels[p[0]] for p in public["pot"]])
        del opening["active_fight"]
    if previous is not None:
        if previous["route"] is not None and (room[0] != previous["act"] or room[1] != previous["floor"]):
            previous["route"].update(to_act=room[0] + 1, to_floor=room[1])
        if (hp, max_hp) != (previous["hp"], previous["max_hp"]):
            opening["hp_changes"].append(dict(
                from_act=previous["act"] + 1, from_floor=previous["floor"],
                to_act=room[0] + 1, to_floor=room[1], combat=previous["combat"],
                decision=previous["decision"], action=previous["action"], target=previous["target"],
                hp_before=previous["hp"], hp_after=hp, max_hp_before=previous["max_hp"], max_hp_after=max_hp,
            ))
    if room[0] > 1 or room[1] >= FOCUS_FLOORS.stop:
        return

    decision = obs.decision.name
    choice = public["c"][action]
    kind = action_kind(choice[0]).name
    target = labels[choice[1][1]] if choice[1] is not None else None
    potions = [labels[p[0]] for p in public["pot"]]
    route_choice = None
    if decision == "MAP" and target is not None and target.startswith("MAPNODE:"):
        nodes = {labels[c[1][1]] for c in public["c"] if c[1] is not None}
        route_choice = dict(from_act=room[0] + 1, from_floor=room[1], hp=hp, max_hp=max_hp,
                            potions=potions, selected=target,
                            legal_nodes=sorted(node for node in nodes if node.startswith("MAPNODE:")))
        opening["routes"].append(route_choice)
    if room[0] == 1:
        if "act2_entry" not in opening:
            opening["act2_entry"] = dict(floor=room[1], hp=hp, max_hp=max_hp, potions=potions)
        if obs.in_combat:
            if not in_same_fight:
                map_choice = next((r for r in reversed(opening["routes"])
                                   if (r.get("to_act"), r.get("to_floor")) == (2, room[1])), None)
                fight = dict(floor=room[1], node=map_choice["selected"] if map_choice else "unknown",
                             enemies=sorted(labels[e["n"]] for e in public["en"] if e["al"]),
                             hp_in=hp, max_hp_in=max_hp, potions_in=potions, potions_used=[])
                opening["fights"].append(fight)
                opening["active_fight"] = fight
            if kind == "USE_POTION":
                fight["potions_used"].append(target)
    opening["previous"] = dict(act=room[0], floor=room[1], hp=hp, max_hp=max_hp, combat=bool(obs.in_combat),
                               decision=decision, action=kind, target=target, route=route_choice)


def replay_rescues(engines, seeds, saved, targets, models, labels, expert, args, *, combat_traces=None):
    from sts2env.protocol import ActionKind

    route = Encounter(expert, labels)
    states = {lane: {} for lane in targets}
    combat_traces = combat_traces or {}

    def observe(lane, step, obs, action, _is_picker):
        if lane not in states:
            return action
        state = states[lane]
        before_boss = step < targets[lane]["entry"]["step"] and not obs.in_combat
        first_exit = lane in route.results and "exit" not in state
        room = (int(obs.act), int(obs.floor))
        new_combat = obs.in_combat and state.get("combat") != room
        at_map = obs.decision.name == "MAP"
        opening = state.get("opening")
        track_opening = first_exit or (opening is not None and "previous" in opening)
        trace = combat_traces.get(lane)
        trace_fight = trace is not None and room == (1, trace["floor"]) and obs.in_combat
        if before_boss or first_exit or new_combat or at_map or track_opening or trace_fight:
            public = engines.describe(obs, action, np.zeros(obs.num_actions))
            if trace_fight:
                trace["frames"].append(combat_frame(step, public, obs, action, labels, ActionKind))
            if before_boss and "deck" in public:
                state["pre_boss_deck"] = public["deck"]
            if first_exit:
                deck = public.get("deck")
                deck_observed = deck is not None
                if not deck_observed:
                    deck = state.get("pre_boss_deck")
                state["exit"] = dict(
                    hp=int(obs.hp), max_hp=int(obs.max_hp), potions=[labels[p[0]] for p in public["pot"]],
                    deck=[[labels[card], level] for card, level in deck] if deck is not None else None,
                    deck_observation="boss_exit" if deck_observed else "before_boss" if deck is not None else None,
                )
                opening = state["opening"] = dict(fights=[], routes=[], hp_changes=[])
            if track_opening:
                observe_opening(opening, room, obs, public, action, labels, ActionKind)
            if at_map:
                target = public["c"][action][1]
                state["map_node"] = (room[0], labels[target[1]] if target is not None else None)
            if new_combat:
                state["enemies"] = sorted(labels[enemy["n"]] for enemy in public["en"] if enemy["al"])
        state["combat"] = room if obs.in_combat else None
        node_act, node = state.get("map_node", (None, None))
        state["last_decision"] = dict(act=room[0] + 1, floor=room[1], decision=obs.decision.name,
                                      node=node if node_act == room[0] else None,
                                      enemies=state["enemies"] if obs.in_combat else [])
        return action

    _, rows = rollout(engines, seeds, *models, labels, args.device, None, args.step_limit,
                      replay_action=observe, combat_expert=route)
    cases = []
    for lane, boss in targets.items():
        run = rows[lane]
        state = states[lane]
        if run != saved[lane]["run"] or route.results.get(lane) != boss or "exit" not in state:
            raise RuntimeError(f"Did not reproduce the saved expert result for {seeds[lane]}")
        resources = state["exit"]
        if (resources["hp"], len(resources["potions"])) != (boss["hp_after"], boss["potions_after"]):
            raise RuntimeError(f"Boss exit resources differ for {seeds[lane]}")
        opening = state["opening"]
        opening.pop("previous", None)
        fight = opening.pop("active_fight", None)
        if fight is not None:
            if (run["outcome"], run["act"], run["floor"]) != ("lost", 1, fight["floor"]):
                raise RuntimeError(f"Unresolved early Act 2 fight for {seeds[lane]}")
            fight.update(outcome="lost", hp_out=0, max_hp_out=None, potions_out=None,
                         exit_act=2, exit_floor=run["floor"])
        cases.append(dict(seed=run["seed"], outcome=run["outcome"], act=run["act"] + 1, floor=run["floor"],
                          final_boss_reached=run["boss_entry"] is not None, boss_exit=resources,
                          last_decision=state["last_decision"], early_act2=opening))
    return cases


def summarize_rescues(cases):
    before_final = [case for case in cases if not case["final_boss_reached"]]
    reached_final = [case for case in cases if case["final_boss_reached"]]
    deaths = defaultdict(list)
    for case in before_final:
        last = case["last_decision"]
        same_room = (last["act"], last["floor"]) == (case["act"], case["floor"])
        node = last["node"] if same_room and last["decision"] != "MAP" else None
        deaths[case["act"], node or "unknown"].append(case["floor"])

    resources = {}
    for group, rows in (("before_final_boss", before_final), ("reached_final_boss", reached_final)):
        exits = [case["boss_exit"] for case in rows]
        decks = [entry["deck"] for entry in exits if entry["deck"] is not None]
        resources[group] = dict(
            n=len(rows), hp_median=median(r["hp"] for r in exits) if exits else None,
            hp_percent_median=median(100 * r["hp"] / r["max_hp"] for r in exits) if exits else None,
            potions_median=median(len(r["potions"]) for r in exits) if exits else None,
            without_potions=sum(not r["potions"] for r in exits),
            deck_observations=dict(Counter(r["deck_observation"] or "missing" for r in exits)),
            deck_size_median=median(map(len, decks)) if decks else None,
            upgraded_cards_median=median(sum(level > 0 for _, level in d) for d in decks) if decks else None,
        )
    return dict(rescued=len(cases), died_before_final_boss=len(before_final),
                final_boss_reached=len(reached_final), whole_run_won=sum(c["outcome"] == "won" for c in cases),
                deaths_before_final_by_act_node=[dict(act=act, node=node, n=len(floors),
                                                      floors=dict(sorted(Counter(floors).items())))
                                                for (act, node), floors in sorted(deaths.items())],
                boss_exit_resources=resources)


def summarize_opening(cases):
    groups = {"died_through_floor_25": [], "passed_floor_25": []}
    focused_fights = defaultdict(list)
    route_choices = Counter()
    floor_stats = {floor: dict(combats=0, combat_deaths=0, run_deaths=0) for floor in FOCUS_FLOORS}
    for case in cases:
        died_early = case["outcome"] == "lost" and case["act"] <= 2 and case["floor"] < FOCUS_FLOORS.stop
        group = "died_through_floor_25" if died_early else "passed_floor_25"
        groups[group].append(case)
        opening = case["early_act2"]
        for fight in opening["fights"]:
            if fight["floor"] in FOCUS_FLOORS:
                focused_fights[fight["node"]].append(fight)
                floor_stats[fight["floor"]]["combats"] += 1
                floor_stats[fight["floor"]]["combat_deaths"] += fight["outcome"] == "lost"
        if died_early and case["act"] == 2 and case["floor"] in FOCUS_FLOORS:
            floor_stats[case["floor"]]["run_deaths"] += 1
        for choice in opening["routes"]:
            if choice.get("to_act") != 2 or choice.get("to_floor") not in FOCUS_FLOORS:
                continue
            route_choices["map_choices_observed"] += 1
            nodes = set(choice["legal_nodes"])
            if "MAPNODE:Elite" in nodes and nodes & {"MAPNODE:Monster", "MAPNODE:RestSite", "MAPNODE:Unknown"}:
                route_choices["elite_with_other_room_available"] += 1
                route_choices["elite_selected_with_other_room_available"] += choice["selected"] == "MAPNODE:Elite"
                if choice["hp"] * 2 <= choice["max_hp"]:
                    route_choices["elite_with_other_room_available_at_half_hp_or_less"] += 1
                    route_choices["elite_selected_with_other_room_available_at_half_hp_or_less"] += choice["selected"] == "MAPNODE:Elite"

    by_node = {}
    for node, fights in sorted(focused_fights.items()):
        wins = [fight for fight in fights if fight["outcome"] == "won"]
        same_floor_wins = [f for f in wins if (f["exit_act"], f["exit_floor"]) == (2, f["floor"])]
        by_node[node] = dict(
            fights=len(fights), deaths=len(fights) - len(wins), entry_hp_median=median(f["hp_in"] for f in fights),
            wins_with_same_floor_exit=len(same_floor_wins),
            net_hp_loss_median_in_same_floor_wins=(median(f["hp_in"] - f["hp_out"] for f in same_floor_wins)
                                                   if same_floor_wins else None),
            fights_using_potions=sum(bool(f["potions_used"]) for f in fights),
            potions_used=sum(len(f["potions_used"]) for f in fights),
        )

    by_outcome = {}
    for group, rows in groups.items():
        entries = [opening["act2_entry"] for case in rows
                   if "act2_entry" in (opening := case["early_act2"])]
        changes = [change for case in rows for change in case["early_act2"]["hp_changes"]]
        recovery = Counter()
        for change in changes:
            gain = change["hp_after"] - change["hp_before"]
            if gain > 0:
                source = "act_transition" if change["from_act"] != change["to_act"] else change["decision"]
                recovery[source] += gain
        by_outcome[group] = dict(
            runs=len(rows), act2_entries=len(entries),
            act2_entry_hp_median=median(e["hp"] for e in entries) if entries else None,
            act2_entry_potions_median=median(len(e["potions"]) for e in entries) if entries else None,
            positive_hp_changes_total_by_source=dict(sorted(recovery.items())),
        )
    return dict(floors=list(FOCUS_FLOORS), by_floor=floor_stats, combat_exposure_by_node=by_node,
                route_choices={key: route_choices[key] for key in (
                    "map_choices_observed", "elite_with_other_room_available", "elite_selected_with_other_room_available",
                    "elite_with_other_room_available_at_half_hp_or_less",
                    "elite_selected_with_other_room_available_at_half_hp_or_less")},
                resources_by_outcome=by_outcome)


def combat_frame(step, public, obs, action, labels, action_kind):
    options = []
    for code, item, target, *_ in public["c"]:
        label = action_kind(code).name
        if item is not None:
            label += f" {labels[item[1]]}"
        if target is not None:
            label += f" -> {labels[target[1]]}"
        options.append(label)
    return dict(step=step, turn=public["g"][7], hp=int(obs.hp), block=public["pl"]["b"], energy=public["g"][5],
                hand=[labels[card] + ("+" if upgrade else "") for card, upgrade, *_ in public["hand"]],
                potions=[labels[p[0]] for p in public["pot"]],
                enemies=[dict(name=labels[e["n"]], hp=e["hp"], damage_per_hit=e["it"][0], hits=e["it"][1])
                         for e in public["en"] if e["al"]],
                chosen_index=action, chosen=options[action], legal_actions=options)


def combat_highlights(frames, fight, *, limit=2):
    previous_turn = None
    earlier_actions = []
    drops = []
    lethal = None
    for i, frame in enumerate(frames):
        if frame["turn"] != previous_turn:
            earlier_actions = []
            previous_turn = frame["turn"]
        last = i == len(frames) - 1
        hp_after = fight["hp_out"] if last else frames[i + 1]["hp"]
        drop = frame["hp"] - hp_after
        if drop > 0:
            row = dict(frame, hp_after=hp_after, hp_drop=drop, earlier_actions_this_turn=list(earlier_actions))
            if last and fight["outcome"] == "lost":
                lethal = row
            else:
                drops.append(row)
        earlier_actions.append(frame["chosen"])
    drops.sort(key=lambda frame: (-frame["hp_drop"], frame["step"]))
    return dict(nonterminal_drops=drops[:limit], lethal_step=lethal)


def low_hp_paths(cases):
    paths = []
    for case in cases:
        opening = case["early_act2"]
        fights = opening["fights"]
        death = next((f for f in fights if f["outcome"] == "lost" and f["floor"] in FOCUS_FLOORS
                      and f["node"] == "MAPNODE:Monster"), None)
        if death is None:
            continue
        changes = opening["hp_changes"]
        refill = next((i for i, c in enumerate(changes) if (c["to_act"], c["from_floor"], c["to_floor"]) == (2, 17, 18)
                       and c["hp_after"] == c["max_hp_after"]), None)
        if refill is None:
            raise ValueError(f"Missing floor 18 refill observation for {case['seed']}")
        crossed = next((c for c in changes[refill + 1:] if c["hp_before"] >= 30 > c["hp_after"]), None)
        if crossed is None:
            raise ValueError(f"Missing observed transition below 30 HP for {case['seed']}")
        encounter_floor = crossed["from_floor"] if crossed["combat"] else crossed["to_floor"]
        nearby = [dict(floor=f["floor"], node=f["node"], enemies=f["enemies"], hp_in=f["hp_in"], hp_out=f["hp_out"],
                       outcome=f["outcome"]) for f in fights if 18 <= f["floor"] <= encounter_floor]
        paths.append(dict(seed=case["seed"], floor18_full_hp=changes[refill]["hp_after"], first_below_30=crossed,
                          fights_through_threshold_floor=nearby, death_floor=death["floor"],
                          death_entry_hp=death["hp_in"], death_enemies=death["enemies"]))
    return sorted(paths, key=lambda path: (path["first_below_30"]["to_floor"], path["seed"]))


def review_opening(args, plan, batches, models, labels, expert):
    cached = read(args.out / "rescue-diagnosis.json")
    if cached["plan"] != plan:
        raise ValueError("Saved rescue diagnostics differ from the replication plan")
    cases = cached["cases"]
    paths = low_hp_paths(cases)
    target_fights = {}
    for case in cases:
        fights = case["early_act2"]["fights"]
        matches = [f for f in fights if f["floor"] in FOCUS_FLOORS and ENTOMANCER in f["enemies"]]
        if matches:
            if len(matches) != 1 or sum(f["floor"] == matches[0]["floor"] for f in fights) != 1:
                raise ValueError(f"Ambiguous Entomancer fight for {case['seed']}")
            target_fights[case["seed"]] = matches[0]
    if Counter(f["outcome"] for f in target_fights.values()) != {"lost": 2, "won": 1} or len(paths) != 7:
        raise ValueError("Expected the three Entomancer fights and seven regular combat losses in M18E")

    reviews = []
    frames_by_seed = {}
    with Engines(Namespace(out=args.out, engine_timeout=45), "lagavulin-opening-review", args.envs) as engines:
        for seeds, saved, targets in batches:
            selected = {lane: boss for lane, boss in targets.items() if seeds[lane] in target_fights}
            if not selected:
                continue
            traces = {lane: dict(floor=target_fights[seeds[lane]]["floor"], frames=[]) for lane in selected}
            replayed = replay_rescues(engines, seeds, saved, selected, models, labels, expert, args, combat_traces=traces)
            for case in replayed:
                seed = case["seed"]
                fight = target_fights[seed]
                frames = traces[seeds.index(seed)]["frames"]
                if fight not in case["early_act2"]["fights"] or not frames or frames[0]["hp"] != fight["hp_in"]:
                    raise RuntimeError(f"Entomancer fight did not reproduce for {seed}")
                frames_by_seed[seed] = frames
                reviews.append(dict(seed=seed, fight=fight, **combat_highlights(frames, fight)))
    if frames_by_seed.keys() != target_fights.keys():
        raise RuntimeError("Some selected Entomancer cases were missing from the saved evaluation batches")
    result = dict(entomancer=reviews, regular_combat_low_hp_paths=paths)
    path = args.out / "opening-review.json"
    write_json(path, dict(plan=plan, **result, entomancer_frames=frames_by_seed))
    print(json.dumps(dict(**result, case_file=str(path)), indent=2), flush=True)


def replay_decision_fight(engines, seeds, lane, floor, models, labels, expert, args, *,
                          prefix_through=None, stop_potions=None, reference_prefix=None,
                          verify_through=None, choose_action=None):
    from sts2env.protocol import ActionKind

    route = Encounter(expert, labels)
    frames = []
    prefix = {}
    exit_hp = None
    changed = False
    verify_through = stop_potions if verify_through is None else verify_through

    def observe(i, step, obs, action, _is_picker):
        nonlocal exit_hp, changed
        if i != lane or exit_hp is not None:
            return action
        if prefix_through is not None and step <= prefix_through:
            prefix[step] = (public_hash(obs), action)
        if verify_through is not None and step <= verify_through:
            if (public_hash(obs), action) != reference_prefix.get(step):
                raise RuntimeError(f"Replay diverged before the intervention: {step}")
        if obs.act == 1 and obs.floor == floor and obs.in_combat:
            public = engines.describe(obs, action, np.zeros(obs.num_actions))
            frame = combat_frame(step, public, obs, action, labels, ActionKind)
            if step == stop_potions:
                if frame["turn"] != 1 or frame["chosen"] != FOUL_POTION_ACTION:
                    raise RuntimeError("Expected the first-turn Foul Potion decision")
                action = frame["legal_actions"].index("END_TURN")
                frame.update(chosen_index=action, chosen="END_TURN")
                changed = True
            if choose_action is not None:
                action = choose_action(obs, frame, frames)
                if not 0 <= action < len(frame["legal_actions"]):
                    raise RuntimeError("Intervention selected an illegal action")
                frame.update(chosen_index=action, chosen=frame["legal_actions"][action])
            frames.append(frame)
        elif frames:
            exit_hp = int(obs.hp)
        return action

    _, rows = rollout(engines, seeds, *models, labels, args.device, None, args.step_limit,
                      replay_action=observe, combat_expert=route)
    run = rows[lane]
    if not frames or (stop_potions is not None and not changed):
        raise RuntimeError(f"Missing target combat or potion decision for {seeds[lane]}")
    if exit_hp is not None:
        outcome = "won"
    elif (run["outcome"], run["act"], run["floor"]) == ("lost", 1, floor):
        outcome, exit_hp = "lost", 0
    else:
        outcome = "unknown"
    return dict(outcome=outcome, hp_out=exit_hp, run=run, boss=route.results.get(lane), frames=frames, prefix=prefix)


def potion_arm(replay, count=None):
    frames = replay["frames"]
    first_turn_uses = sum(f["chosen"] == FOUL_POTION_ACTION and f["turn"] == 1 for f in frames)
    if count is not None and first_turn_uses != count:
        raise RuntimeError(f"Expected {count} first-turn Foul Potions, observed {first_turn_uses}")
    hp_after_turn = next((f["hp"] for f in frames if f["turn"] > 1), replay["hp_out"])
    return dict(first_turn_foul_potions=first_turn_uses, hp_after_first_turn=hp_after_turn,
                total_foul_potions=sum(f["chosen"] == FOUL_POTION_ACTION for f in frames),
                encounter_outcome=replay["outcome"], encounter_exit_hp=replay["hp_out"],
                whole_run_outcome=replay["run"]["outcome"], end_act=(replay["run"]["act"] + 1
                                                                       if replay["run"]["act"] is not None else None),
                end_floor=replay["run"]["floor"])


def foul_potion_cap(engines, frozen, device, cap):
    used = 0

    def choose(obs, frame, _frames):
        nonlocal used
        if frame["chosen"] != FOUL_POTION_ACTION:
            return frame["chosen_index"]
        if used < cap:
            used += 1
            return frame["chosen_index"]
        allowed = [i for i, option in enumerate(frame["legal_actions"]) if option != FOUL_POTION_ACTION]
        if not allowed:
            raise RuntimeError("Potion cap left no legal actions")
        batch = policy_batch([engines.project(obs, frozen.power_ids)], device)
        scores = frozen(*batch)[0, allowed]
        return allowed[int(scores.argmax().item())]

    return choose


def hp_around_turn(replay, turn):
    hp_start = next((f["hp"] for f in replay["frames"] if f["turn"] == turn), None)
    hp_after = next((f["hp"] for f in replay["frames"] if f["turn"] > turn), replay["hp_out"])
    return dict(turn=turn, hp_start=hp_start, hp_after=hp_after,
                net_hp_lost=hp_start - hp_after if hp_start is not None and hp_after is not None else None,
                encounter_outcome=replay["outcome"], encounter_exit_hp=replay["hp_out"], run=replay["run"])


def compare_hunter_replacement(params, baseline, pyre):
    options = [i for i, option in enumerate(pyre["legal_actions"])
               if option.split(" -> ", 1)[0] == "PLAY_CARD CARD.BLOOD_WALL"]
    result = dict(before_pyre=pyre, baseline=hp_around_turn(baseline, 4))
    if not options:
        return dict(result, replacement_status="blood_wall_unavailable"), None
    blood_walls = [card for card in pyre["hand"] if card in ("CARD.BLOOD_WALL", "CARD.BLOOD_WALL+")]
    if len(options) != 1 or blood_walls != ["CARD.BLOOD_WALL+"]:
        return dict(result, replacement_status="blood_wall_candidate_ambiguous"), None

    def replace(_obs, frame, _frames):
        if frame["step"] == pyre["step"]:
            if frame != pyre:
                raise RuntimeError("The observed choice at Pyre no longer matches the baseline")
            return options[0]
        return frame["chosen_index"]

    replay = replay_decision_fight(*params, verify_through=pyre["step"], reference_prefix=baseline["prefix"],
                                    choose_action=replace)
    return dict(result, replacement_status="tested", blood_wall=hp_around_turn(replay, 4)), replay["frames"]


def review_interventions(args, plan, batches, models, labels, expert):
    saved_review = read(args.out / "decision-review.json")
    if saved_review["plan"] != plan:
        raise ValueError("Saved decision review differs from the replication plan")
    entomancer_frames = saved_review["frames"]["entomancer"][-1]
    first_potion = next(f for f in entomancer_frames if f["chosen"] == FOUL_POTION_ACTION)
    hunter_frames = saved_review["frames"]["hunter_killer"]
    pyre, = [f for f in hunter_frames if f["turn"] == 4 and f["chosen"] == "PLAY_CARD CARD.PYRE"]
    comparisons, details = {}, {}
    with Engines(Namespace(out=args.out, engine_timeout=45), "lagavulin-interventions", args.envs) as engines:
        inputs = (("entomancer", ENTOMANCER_REVIEW_SEED, 24, entomancer_frames, first_potion["step"]),
                  ("hunter_killer", HUNTER_REVIEW_SEED, 22, hunter_frames, pyre["step"]))
        for name, seed, floor, frames, step in inputs:
            seeds, saved, targets = next(batch for batch in batches if seed in batch[0])
            lane = seeds.index(seed)
            params = (engines, seeds, lane, floor, models, labels, expert, args)
            baseline = replay_decision_fight(*params, prefix_through=step)
            if (baseline["run"] != saved[lane]["run"] or baseline["boss"] != targets[lane]
                    or baseline["frames"] != frames):
                raise RuntimeError(f"The original combat did not reproduce for {seed}")
            if name == "entomancer":
                replays = [replay_decision_fight(
                    *params, verify_through=step, reference_prefix=baseline["prefix"],
                    choose_action=foul_potion_cap(engines, models[0], args.device, cap),
                ) for cap in (0, 1)] + [baseline]
                arms = [dict(potion_arm(replay), foul_potion_cap=cap) for cap, replay in enumerate(replays)]
                if any(arm["total_foul_potions"] > arm["foul_potion_cap"] for arm in arms):
                    raise RuntimeError("Observed more Foul Potions than the configured cap")
                comparisons[name] = dict(seed=seed, arms=arms)
                details[name] = [replay["frames"] for replay in replays]
            else:
                result, changed_frames = compare_hunter_replacement(params, baseline, pyre)
                comparisons[name] = dict(seed=seed, **result)
                details[name] = dict(baseline=frames, blood_wall=changed_frames)
    path = args.out / "act2-interventions.json"
    write_json(path, dict(plan=plan, **comparisons, frames=details))
    print(json.dumps(dict(**comparisons, case_file=str(path)), indent=2), flush=True)


def review_decisions(args, plan, batches, models, labels, expert):
    opening = read(args.out / "opening-review.json")
    diagnosis = read(args.out / "rescue-diagnosis.json")
    if opening["plan"] != plan or diagnosis["plan"] != plan:
        raise ValueError("Saved opening reviews differ from the replication plan")
    source_frames = opening["entomancer_frames"][ENTOMANCER_REVIEW_SEED]
    foul_steps = [f["step"] for f in source_frames if f["turn"] == 1 and f["chosen"] == FOUL_POTION_ACTION]
    if len(foul_steps) != 2:
        raise ValueError("The reference Entomancer trace must use two Foul Potions in round one")
    source_cases = {case["seed"]: case for case in diagnosis["cases"]}
    comparisons = {}
    details = {}
    with Engines(Namespace(out=args.out, engine_timeout=45), "lagavulin-decision-review", args.envs) as engines:
        for seed, floor in ((ENTOMANCER_REVIEW_SEED, 24), (HUNTER_REVIEW_SEED, 22)):
            seeds, saved, targets = next(batch for batch in batches if seed in batch[0])
            lane = seeds.index(seed)
            original_fight, = [f for f in source_cases[seed]["early_act2"]["fights"] if f["floor"] == floor]
            params = (engines, seeds, lane, floor, models, labels, expert, args)
            baseline = replay_decision_fight(*params, prefix_through=foul_steps[-1] if seed == ENTOMANCER_REVIEW_SEED else None)
            if (baseline["run"] != saved[lane]["run"] or baseline["boss"] != targets[lane]
                    or any(baseline[k] != original_fight[k] for k in ("outcome", "hp_out"))
                    or baseline["frames"][0]["hp"] != original_fight["hp_in"]):
                raise RuntimeError(f"Original fight did not reproduce for {seed}")
            if seed == ENTOMANCER_REVIEW_SEED:
                if baseline["frames"] != source_frames:
                    raise RuntimeError("The original Entomancer action trace did not reproduce")
                arms = [replay_decision_fight(*params, stop_potions=step, reference_prefix=baseline["prefix"])
                        for step in foul_steps] + [baseline]
                comparisons["entomancer"] = dict(seed=seed, arms=[potion_arm(arm, n) for n, arm in enumerate(arms)])
                details["entomancer"] = [arm["frames"] for arm in arms]
            else:
                comparisons["hunter_killer"] = dict(seed=seed, fight=original_fight,
                                                     **combat_highlights(baseline["frames"], original_fight, limit=4))
                details["hunter_killer"] = baseline["frames"]
    path = args.out / "decision-review.json"
    write_json(path, dict(plan=plan, **comparisons, frames=details))
    print(json.dumps(dict(**comparisons, case_file=str(path)), indent=2), flush=True)


def diagnose_rescues(args, ref, models, labels, model_paths):
    plan = read(args.out / "manifest.json")
    report = read(args.out / "summary.json")
    expected = dict(encounter=BOSS, eval_prefix=REPLICATION_PREFIX, eval_count=REPLICATION_COUNT,
                    source_head_sha256=REPLICATION_HEAD, evaluation="greedy", envs=args.envs,
                    step_limit=args.step_limit, engine_sha256=ref["engine_sha256"],
                    vocab_sha256=ref["vocab_sha256"], models=[checksum(path) for path in model_paths])
    if (report["status"] != "complete" or report["plan"] != plan
            or any(plan.get(key) != value for key, value in expected.items())):
        raise ValueError("Expected the completed M18E replication with its original environment and models")
    batches = rescue_batches(args.out, plan, report["evaluation"])
    head = check_hash(args.diagnose / "expert-head.pt", plan["source_head_sha256"])
    expert = make_expert(models[0]).policy
    expert.score.load_state_dict(torch.load(head, map_location="cpu", weights_only=True))
    expert.eval()
    if args.review_interventions:
        review_interventions(args, plan, batches, models, labels, expert)
        return
    if args.review_decisions:
        review_decisions(args, plan, batches, models, labels, expert)
        return
    if args.review_opening:
        review_opening(args, plan, batches, models, labels, expert)
        return
    cases = []
    with Engines(Namespace(out=args.out, engine_timeout=45), "lagavulin-rescue-diagnosis", args.envs) as engines:
        for seeds, saved, targets in batches:
            cases.extend(replay_rescues(engines, seeds, saved, targets, models, labels, expert, args))
    summary = summarize_rescues(cases)
    summary["early_act2"] = summarize_opening(cases)
    path = args.out / "rescue-diagnosis.json"
    write_json(path, dict(plan=plan, summary=summary, cases=cases))
    print(json.dumps(dict(summary=summary, case_file=str(path)), indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "package", "upstream", "game-bin", "dotnet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-seconds", type=int, default=3600)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--fights-per-update", type=int, default=8)
    parser.add_argument("--eval-count", type=int)
    parser.add_argument("--replicate", type=Path, metavar="SOURCE_RUN")
    parser.add_argument("--diagnose", type=Path, metavar="SOURCE_RUN",
                        help="Diagnose Boss rescues in the completed replication at --out")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--review-opening", action="store_true", help="Review saved Act 2 openings with --diagnose")
    review.add_argument("--review-decisions", action="store_true", help="Review the two selected Act 2 fights with --diagnose")
    review.add_argument("--review-interventions", action="store_true", help="Compare the selected Act 2 interventions")
    args = parser.parse_args()
    if args.diagnose and args.replicate:
        parser.error("Choose replication or diagnosis")
    if (args.review_opening or args.review_decisions or args.review_interventions) and not args.diagnose:
        parser.error("Act 2 reviews require --diagnose")
    if args.eval_count is None:
        args.eval_count = REPLICATION_COUNT if args.replicate else 512
    if args.eval_count < 1 or (not args.replicate and (
            args.train_seconds < 0 or not (args.train_seconds or args.updates) or args.fights_per_update < 1
            or (args.updates is not None and args.updates < 1))):
        parser.error("Use a positive training budget and evaluation count")
    ref = read(args.ref / "manifest.json")
    vocab, labels = prepare_engine(args, ref)
    picker_hash = read(args.ref / "train-summary.json")["checkpoint_sha256"]
    paths = [check_hash(args.package / CHECKPOINTS[name][0], ref["checkpoints"][name]) for name in ("frozen", "act3")]
    paths.append(check_hash(args.ref / "picker.pt", picker_hash))
    models = [load_policy(path, vocab).to(args.device).eval() for path in paths]
    if args.diagnose:
        diagnose_rescues(args, ref, models, labels, paths)
        return
    if args.replicate:
        replicate(args, ref, models, labels, paths)
        return
    torch.manual_seed(171203)
    expert = make_expert(models[0])
    plan = dict(encounter=BOSS, train_prefix=TRAIN_PREFIX, eval_prefix=EVAL_PREFIX, models=[checksum(path) for path in paths],
                engine_sha256=ref["engine_sha256"], vocab_sha256=vocab, envs=args.envs, step_limit=args.step_limit,
                train_seconds=args.train_seconds, updates=args.updates, fights_per_update=args.fights_per_update,
                eval_count=args.eval_count, learning_rate=LR, sampling_temperature=TEMPERATURE,
                trainable_actor_parameters=sum(p.numel() for p in expert.policy.score.parameters()),
                primary="boss_clear")
    prepare_output(args.out, plan)
    print("LAGAVULIN EXPERT", json.dumps(plan), flush=True)
    runtime = Namespace(out=args.out, engine_timeout=45)
    head = args.out / "expert-head.pt"
    train_report = args.out / "train-summary.json"
    if train_report.is_file():
        training = read(train_report)
        expert.policy.score.load_state_dict(torch.load(check_hash(head, training["sha256"]),
                                                        map_location="cpu", weights_only=True))
    else:
        with Engines(runtime, "lagavulin-train", args.envs) as engines:
            training = run_training(args, engines, models, labels, expert)
        atomic_write(head, lambda path: torch.save(expert.policy.score.state_dict(), path))
        training["sha256"] = checksum(head)
        write_json(train_report, training)
    with Engines(runtime, "lagavulin-eval", args.envs) as engines:
        evaluation = evaluate(args, engines, models, labels, expert.policy.eval())
    summary = dict(status="complete", plan=plan, training=training, evaluation=evaluation)
    write_json(args.out / "summary.json", summary)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
