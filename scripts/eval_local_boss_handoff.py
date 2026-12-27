"""Matched diagnostics: buy one skipped item or hand only the final fight to a public teacher."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from scripts import collect_local_boss as audit
from scripts.collect_local_boss import arch, base, confirm, source, stable


TRIALS = ("shop", "boss")
PER_BOSS = 192
MIN_GOLD = 150


@lru_cache(maxsize=1)
def vocab():
    return audit.VOCAB.read_text(encoding="utf-8").splitlines()


def verified(arm, plan):
    folder = audit.ROOT / arm
    if arch.read(folder / "manifest.json") != audit.manifest(plan, arm):
        raise ValueError("Changed audit manifest")
    hashes, records = {}, []
    for key, block in audit.schedule(plan, arm):
        rows = arch.read(folder / key)
        audit.validate(rows, block)
        hashes[key] = arch.digest(folder / key)
        records.extend(rows)
    if arch.read(folder / "summary.json") != dict(status="complete", hashes=hashes):
        raise ValueError("Changed audit archive")
    return records


def extra_item(item):
    return vocab()[item].startswith(("RELIC.", "POTION."))


def eligible(shop):
    return shop["kind"] == 11 and shop["gold"] >= MIN_GOLD and any(extra_item(i) for i, _ in shop["offers"])


def subset(rows, trial):
    if trial == "shop":
        return [r for r in rows if any(eligible(c) for c in r["shops"])]
    groups = defaultdict(list)
    for r in rows:
        if r["actions"]:
            groups[r["boss"]].append(r)
    if len(groups) != 3 or min(map(len, groups.values())) < PER_BOSS:
        raise ValueError("Missing boss sample")
    # Use only the encounter and a fixed key independent of outcomes. Keep
    # the original duration-based batching order after drawing the sample.
    def key(r):
        return sha256(("boss-v1/" + r["run"]["seed"]).encode()).digest()
    chosen = {key(r) for group in groups.values() for r in sorted(group, key=key)[:PER_BOSS]}
    return [r for r in rows if key(r) in chosen]


def offers(o):
    return [j for j, kind in enumerate(o.cand_ints[:, 0]) if kind == 14 and extra_item(audit.item(o, j))]


def trigger(trial, o, choice):
    if o.act != 2:
        return False
    if trial == "boss":
        return o.in_combat and int(o.tok_feats[0, 14]) == 3
    return (o.decision.name == "SHOP" and o.gold >= MIN_GOLD
            and int(o.cand_ints[choice, 0]) == 11 and bool(offers(o)))


def digest_frame(o):
    h = sha256()
    stable.hash_frame(h, o)
    return h.hexdigest()


class Prefix:
    """Record G2 actions through the last step before the intervention."""

    def __init__(self, engines, trial, n):
        self.engines, self.trial = engines, trial
        self.frames = {}
        self.tapes = [[] for _ in range(n)]
        self.anchors = {}

    def replace(self, i):
        self.engines.replace(i)

    def call(self, commands):
        for i, cmd in commands.items():
            if i in self.frames and i not in self.anchors:
                o, choice = self.frames[i][0], cmd["action"]
                if trigger(self.trial, o, choice):
                    self.anchors[i] = digest_frame(o)
                else:
                    self.tapes[i].append(choice)
        self.frames = self.engines.call(commands)
        return self.frames


@torch.inference_mode()
def choose_purchase(o, g2):
    candidates = offers(o)
    batch = arch.to_batch([arch.public_position(o)], g2, next(g2.parameters()).device)
    scores = g2(*batch).cpu().numpy()[:, candidates]
    return candidates[int(stable.decide(scores)[0][0])]


def play(engines, g2, teacher, trial, block):
    seeds = [r["run"]["seed"] for r in block]
    recorder = Prefix(engines, trial, len(block))
    original, _ = stable.play(recorder, seeds, g2, capture=True)
    for i, row in enumerate(block):
        if (row["trajectory"] != original["traces"][i]["trajectory"]
                or original["runs"][i] != row["run"] or i not in recorder.anchors):
            raise ValueError(f"Unmatched baseline {seeds[i]}")
    replies = engines.call({i: dict(arch.request(seed), replay=recorder.tapes[i]) for i, seed in enumerate(seeds)})
    games = [arch.Game(seed, decisions=len(recorder.tapes[i])) for i, seed in enumerate(seeds)]
    results = [dict(reference=r["run"], boss=vocab()[r["boss"]], prefix=len(recorder.tapes[i]),
                    anchor=recorder.anchors[i], actions=[]) for i, r in enumerate(block)]
    while replies:
        live, actions, frozen, specialist = {}, {}, {}, {}
        for i, (o, error) in replies.items():
            game, result = games[i], results[i]
            first = game.decisions == result["prefix"]
            status, reason = arch.outcome(o, error, game.decisions, 6000)
            arch.set_frame(game, o)
            if status:
                if first:
                    raise ValueError(f"Missing opening frame {game.seed}: {reason}")
                result["run"] = arch.episode(game, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(o)
            if first and digest_frame(o) != result["anchor"]:
                raise ValueError(f"Changed handoff frame {game.seed}")
            live[i] = o
            if first and trial == "shop":
                a = actions[i] = choose_purchase(o, g2)
                result.update(price=int(o.cand_feats[a, 0]), gold=o.gold, floor=o.floor,
                              item=vocab()[audit.item(o, a)])
            elif o.num_actions == 1:
                actions[i] = 0
            elif trial == "boss" and trigger(trial, o, None):
                specialist[i] = o
            else:
                frozen[i] = arch.public_position(o)
        if frozen:
            actions.update(zip(frozen, stable.greedy(g2, list(frozen.values()), Counter()), strict=True))
        if specialist:
            for i, p in zip(specialist, teacher.probabilities(list(specialist.values())), strict=True):
                actions[i] = int(np.argmax(p))
        for i, o in live.items():
            if not 0 <= actions[i] < o.num_actions:
                raise ValueError("Illegal decision")
            if trigger("boss", o, None):
                results[i]["actions"].append(audit.boss_action(o, actions[i]))
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
        for i, (o, error) in replies.items():
            if trial == "shop" and games[i].decisions == results[i]["prefix"] + 1 and not error:
                results[i]["after"] = o.gold
    return results


def effect(rows):
    pairs = [r for r in rows if r["run"]["outcome"] in arch.NORMAL]
    wins = [int(r["run"]["outcome"] == "won") for r in pairs]
    controls = [int(r["reference"]["outcome"] == "won") for r in pairs]
    return dict(n=len(rows), baseline=sum(controls), variant=sum(wins),
                **confirm.pilot.paired.effect([b-a for a, b in zip(controls, wins)], len(rows)))


def run(trial):
    args, g2, _, plan = confirm.prepare()
    args.out = audit.ROOT / trial
    args.teacher = base.local.PAYLOAD / "ironclad_ema_v24782.pt"
    args.teacher_device, args.audit_count, args.prefix = args.student_device, 4, "LGB"
    if trial == "boss" and arch.digest(args.teacher) != arch.TEACHER_SHA:
        raise ValueError("Changed teacher")
    selected = subset(verified("G2", plan), trial)
    with source.running(args.out):
        base.bind(args.out, dict(audit.manifest(plan, "G2"), trial=trial, script=arch.digest(Path(__file__)),
                                 seeds=[r["run"]["seed"] for r in selected],
                                 teacher=arch.TEACHER_SHA if trial == "boss" else None))
        teacher = arch.audited_teacher(args) if trial == "boss" else None
        records, hashes = [], {}
        arch.progress(args, trial, 0, len(selected))
        with arch.Engines(args, trial, confirm.WIDTH) as engines:
            for offset in range(0, len(selected), confirm.WIDTH):
                block = selected[offset:offset+confirm.WIDTH]
                path = args.out / f"{offset:06d}.json"
                if not path.exists():
                    arch.write_json(path, play(engines, g2, teacher, trial, block))
                rows = arch.read(path)
                for r, src in zip(rows, block, strict=True):
                    if r["reference"] != src["run"] or r["run"]["seed"] != src["run"]["seed"]:
                        raise ValueError("Unpaired trial")
                records.extend(rows)
                hashes[path.name] = arch.digest(path)
                arch.progress(args, trial, len(records), len(selected))
                print(trial, len(records), "/", len(selected), flush=True)
        report = dict(status="complete", hashes=hashes, total=effect(records),
                      bosses={b: effect([r for r in records if r["boss"] == b]) for b in sorted({r["boss"] for r in records})})
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != report:
            raise ValueError("Changed trial results")
        arch.write_json(dest, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=len(records), planned=len(selected)))
        print(report["total"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, choices=TRIALS)
    run(parser.parse_args().trial)
