"""Paired Act 2 factorial evaluation of the frozen local PPO specialist vs G2."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import torch

from scripts import confirm_local_g2 as confirm
from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_architecture as arch
from scripts import train_local_g2_act2 as pilot
from scripts.study_entity_followup import assert_disjoint, canonical_hash, load_entity


ROOT = base.local.RUNS / "local-g2-v115-act2-split-v1"
SHA = "d263cbca7610ac393092839753975160ce434d267f0ba62f8c1d14e9bf7aa9d7"
NEW = [f"LGDE{i:06X}" for i in range(1024)]
GROUPS = {"previous": pilot.HOLDOUT, "new0": NEW[:512], "new1": NEW[512:]}
ARMS = ("G2", "Combat", "Noncombat", "Both")
ENVS = 32


def prepare():
    args, g2, ck, info = base.prepare(ROOT, "LGD", len(NEW))
    args.envs = info["envs"] = ENVS
    parent = pilot.ROOT / "Act2"
    manifest = arch.read(parent / "manifest.json")
    second, export = load_entity(parent / "Act2.pt", "Act2", info["vocab_sha256"], SHA)
    if (export["init_sha256"] != base.G2_SHA or export["scope"] != "only_act2"
            or export["plan_sha256"] != canonical_hash(manifest)
            or any(manifest[k] != v for k, v in info.items() if k not in ("count", "eval_prefix"))):
        raise ValueError("Changed policy, runtime or pilot provenance")
    confirm.check_split({"G2": ck, "Act2": export}, arch.read(base.SOURCE / "dataset.json"), NEW + pilot.HOLDOUT)
    assert_disjoint(NEW, pilot.HOLDOUT, pilot.TRAIN, confirm.SEEDS)
    plan = dict(info, schema="act2-split-v1", specialist=SHA, arms=list(ARMS), groups=canonical_hash(GROUPS),
                evaluator=arch.digest(Path(__file__)), primary="Combat_minus_Noncombat.wins",
                rule="act == 1 and num_actions > 1, split by in_combat", teacher=False)
    models = [m.eval().requires_grad_(False).to(args.student_device) for m in (g2, second)]
    return args, models, plan


def window(obs, arm):
    if obs.act != 1 or obs.num_actions <= 1:
        return None
    category = "Combat" if obs.in_combat else "Noncombat"
    return category if arm in (category, "Both") else None


class Trace:
    def __init__(self):
        self.prefix = sha256()
        self.data = dict(entry=None, third=None, first=None, steps=0, checkpoints=[],
                         eligible={}, changes={}, events=[])

    def record(self, obs, step, arm, proposed, action):
        d = self.data
        if not step and (obs.act != 0 or int(obs.header[12]) != 0):
            raise ValueError("Invalid opening")
        if not (0 <= proposed < obs.num_actions and 0 <= action < obs.num_actions):
            raise ValueError("Illegal action")
        if d["first"] is None:
            for field in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
                self.prefix.update(getattr(obs, field).tobytes())
            self.prefix.update(int(proposed).to_bytes(4, "little"))
            d["steps"] += 1
            if arm == "G2":
                d["checkpoints"].append(self.prefix.hexdigest())
            if obs.act == 1 and d["entry"] is None:
                d["entry"] = dict(prefix=self.prefix.hexdigest(), hp=int(obs.hp), floor=int(obs.floor))
        if obs.act == 2 and d["third"] is None:
            d["third"] = dict(hp=int(obs.hp), gold=int(obs.gold))
        category = window(obs, arm)
        if category:
            key = category + "/" + obs.decision.name
            d["eligible"][key] = d["eligible"].get(key, 0) + 1
            if action != proposed:
                d["changes"][key] = d["changes"].get(key, 0) + 1
                event = dict(step=step, floor=int(obs.floor), hp=int(obs.hp), kind=key,
                             g2=proposed, act2=action, g2_action=int(obs.cand_ints[proposed, 0]),
                             act2_action=int(obs.cand_ints[action, 0]))
                d["events"].append(event)
                if d["first"] is None:
                    d["first"] = event
        elif proposed != action:
            raise ValueError("Action changed outside the designated window")

    def finish(self):
        return dict(self.data, prefix=self.prefix.hexdigest())


@torch.inference_mode()
def batch(engines, seeds, models, arm):
    g2, specialist = models
    games = [arch.Game(seed) for seed in seeds]
    traces = [Trace() for _ in seeds]
    records = [None] * len(seeds)
    replies = engines.call({i: arch.request(s) for i, s in enumerate(seeds)})
    while replies:
        live = {}
        for i, (obs, error) in replies.items():
            game = games[i]
            status, reason = arch.outcome(obs, error, game.decisions, 6000)
            if not game.decisions and status:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)
            if status:
                records[i] = dict(row=arch.episode(game, status, reason), trace=traces[i].finish())
                if status == "engine_failed":
                    engines.replace(i)
            else:
                arch.check_visible(obs)
                live[i] = obs
        if not live:
            break
        # Keep both networks' batch shapes identical to the prior full-act evaluation.
        positions = [arch.public_position(obs) for obs in live.values()]
        inputs = arch.to_batch(positions, g2, next(g2.parameters()).device)
        proposals = g2(*inputs).argmax(-1)
        flags = [window(obs, arm) for obs in live.values()]
        if any(flags):
            choices = torch.stack((proposals, specialist(*inputs).argmax(-1)), dim=1).tolist()
        else:
            choices = [(a, a) for a in proposals.tolist()]
        commands = {}
        for (i, obs), flag, (proposed, alt) in zip(live.items(), flags, choices, strict=True):
            action = alt if flag else proposed
            traces[i].record(obs, games[i].decisions, arm, proposed, action)
            commands[i] = dict(op="step", action=action)
            games[i].decisions += 1
        replies = engines.call(commands)
    return records


def check_batch(records, expected):
    if ([r["row"]["seed"] for r in records] != expected
            or any(r["row"]["outcome"] not in ("won", "lost", "truncated", "engine_failed") for r in records)):
        raise ValueError("Unexpected seed order or terminal state")


def run(args, models, plan, group):
    args.out = ROOT / group
    seeds = GROUPS[group]
    planned = len(seeds) * len(ARMS)
    with source.running(args.out):
        base.bind(args.out, dict(plan, group=group))
        hashes = {}
        for index, arm in enumerate(ARMS):
            folder = args.out / arm
            folder.mkdir(exist_ok=True)
            pending = []
            for offset in range(0, len(seeds), ENVS):
                path = folder / f"{offset:06d}.json"
                expected = seeds[offset:offset+ENVS]
                if path.exists():
                    check_batch(arch.read(path)["runs"], expected)
                    hashes[f"{arm}/{path.name}"] = arch.digest(path)
                else:
                    pending.append((offset, path, expected))
            if not pending:
                continue
            arch.progress(args, arm, index*len(seeds)+pending[0][0], planned)
            with arch.Engines(args, arm, ENVS) as engines:
                for offset, path, expected in pending:
                    runs = batch(engines, expected, models, arm)
                    check_batch(runs, expected)
                    arch.write_json(path, {"runs": runs})
                    hashes[f"{arm}/{path.name}"] = arch.digest(path)
                    done = index*len(seeds)+offset+len(expected)
                    arch.progress(args, arm, done, planned)
                    print(group, arm, done, "/", planned, flush=True)
        report = dict(status="complete", hashes=hashes)
        receipt = args.out / "summary.json"
        if receipt.exists() and arch.read(receipt) != report:
            raise ValueError("Archived data changed")
        arch.write_json(receipt, report)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=planned, planned=planned))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS)
    opt = parser.parse_args()
    args, models, plan = prepare()
    for group in [opt.group] if opt.group else GROUPS:
        run(args, models, plan, group)


if __name__ == "__main__":
    main()
