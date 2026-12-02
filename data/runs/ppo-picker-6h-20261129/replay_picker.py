"""Reproduce two pickers on an original evaluation batch and intervene once."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from picker import CHECKPOINTS, Engines, NORMAL, checksum, load_policy, public_hash, rollout


SEED = "X2F70007E"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_file(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def check_inputs(args, reference, lower):
    keys = ("game_version", "checkpoints", "vocab_sha256", "engine_sha256", "device",
            "torch_version", "envs", "decision_limit", "eval_prefix", "eval_count", "evaluation")
    if any(reference[key] != lower[key] for key in keys):
        raise ValueError("Reference and lower-KL evaluation configurations differ")
    engine = args.upstream / "engine"
    if (engine / "game_version.txt").read_text(encoding="utf-8-sig").strip() != reference["game_version"]:
        raise ValueError("Game version differs from the evaluation")
    if str(torch.__version__) != reference["torch_version"]:
        raise ValueError("PyTorch version differs from the evaluation")
    checked_file(engine / "Sts2Headless/bin/Release/net9.0/Sts2Headless.dll", reference["engine_sha256"])
    return checked_file(engine / "catalog/vocab.txt", reference["vocab_sha256"])


def saved_batch(path, manifest, seed):
    prefix = manifest["eval_prefix"]
    if not seed.startswith(prefix):
        raise ValueError(f"{seed} is outside the holdout")
    index = int(seed[len(prefix):], 16)
    offset = index - index % manifest["envs"]
    rows = read_json(path / "batches" / f"{offset:04d}.json")["ppo"]
    seeds = [row["seed"] for row in rows]
    return seeds, rows[seeds.index(seed)]


def action_label(candidate, labels):
    from sts2env.protocol import ActionKind

    code, target, _, key, *_ = candidate
    return dict(kind=ActionKind(code).name, card=labels[target[1]] if target else None, key=labels[key])


def snapshot(engines, obs, action, labels, *, include_options=False):
    row = engines.describe(obs, action, np.zeros(obs.num_actions))
    result = dict(act=obs.act + 1, floor=obs.floor, hp=obs.hp, max_hp=obs.max_hp,
                  potions=[labels[pot[0]] for pot in row["pot"]],
                  enemies=[labels[enemy["n"]] for enemy in row.get("en", [])])
    if "deck" in row:
        result["deck"] = [(labels[card], upgraded) for card, upgraded in row["deck"]]
    if include_options:
        result["options"] = [action_label(candidate, labels) for candidate in row["c"]]
    return result


def combat_step(engines, obs, action, labels, *, row=None):
    from sts2env.protocol import ActionKind

    if row is None:
        row = engines.describe(obs, action, np.zeros(obs.num_actions))
    code, obj, target, *_ = row["c"][action]
    kind = ActionKind(code).name
    item = labels[obj[1]].split(".", 1)[-1] if obj else ""
    recipient = labels[target[1]].split(".", 1)[-1] if target else ""
    name = " ".join(piece for piece in (kind, item, f"->{recipient}" if recipient else "") if piece)
    return dict(turn=row["g"][7], hp=obs.hp, energy=row["g"][5],
                hand=[labels[card].removeprefix("CARD.") + ("+" if upgraded else "")
                      for card, upgraded, *_ in row["hand"]],
                enemies=[(labels[e["n"]].removeprefix("MONSTER."), e["hp"]) for e in row["en"]],
                action=name)


def combat_rounds(steps, exit_hp):
    rounds = []
    for index, frame in enumerate(steps):
        current = rounds[-1] if rounds else None
        if current is None or frame["turn"] != current["turn"]:
            current = dict(turn=frame["turn"], hp_start=frame["hp"], energy_start=frame["energy"],
                           hand=frame["hand"], enemies=frame["enemies"], actions=[])
            rounds.append(current)
        action = frame["action"]
        following = steps[index + 1] if index + 1 < len(steps) else None
        if following and following["turn"] == frame["turn"]:
            appeared = Counter(following["hand"]) - Counter(frame["hand"])
            if appeared:
                action += " [new_to_hand: " + ", ".join(appeared.elements()) + "]"
        current["actions"].append(action)
        current["hp_next"] = following["hp"] if following else exit_hp
    return rounds


def replay(engines, seeds, lane, frozen, specialist, policy, labels, device, limit, force=None, combat_floor=None):
    frames = []
    milestones = {}
    overrides = 0
    combat = []
    exit_hp = None

    def action_hook(i, step, obs, action, is_picker):
        nonlocal overrides, exit_hp
        if i != lane:
            return action
        if step != len(frames):
            raise RuntimeError("Target lane decision numbering changed")
        frame = dict(hash=public_hash(obs), action=action, is_picker=is_picker)
        if force is not None and step == force["step"]:
            if frame != force["reference_frame"] or not 0 <= force["action"] < obs.num_actions:
                raise RuntimeError("Single-action replacement did not reach the original legal choice")
            action = force["action"]
            frame["action"] = action
            overrides += 1
        if is_picker:
            frame["state"] = snapshot(engines, obs, action, labels, include_options=True)
        if obs.act == 1 and obs.floor == 33 and obs.in_combat and "act2_floor33" not in milestones:
            milestones["act2_floor33"] = dict(step=step, **snapshot(engines, obs, action, labels))
        if obs.act == 2 and "act3_entry" not in milestones:
            milestones["act3_entry"] = dict(step=step, **snapshot(engines, obs, action, labels))
        if combat_floor is not None and exit_hp is None:
            if obs.floor == combat_floor and obs.in_combat:
                combat.append(combat_step(engines, obs, action, labels))
            elif combat:
                exit_hp = obs.hp
        frames.append(frame)
        return action

    result = rollout(engines, seeds, frozen, specialist, policy, labels, device, monotonic() + 180,
                     limit, replay_action=action_hook)
    if result is None:
        raise RuntimeError("Replay hit its wall-time limit")
    row = result[1][lane]
    if row["outcome"] not in NORMAL:
        raise RuntimeError(f"Replay has no terminal game outcome: {row}")
    if overrides != int(force is not None):
        raise RuntimeError("Wrong number of action replacements")
    if combat:
        if exit_hp is None and row["outcome"] == "lost" and row["floor"] == combat_floor:
            exit_hp = 0
        milestones["combat_rounds"] = combat_rounds(combat, exit_hp)
    return row, frames, milestones


def divergence(ref, low):
    for step, (a, b) in enumerate(zip(ref, low)):
        if (a["hash"], a["is_picker"]) != (b["hash"], b["is_picker"]):
            raise RuntimeError(f"Public frames differ before different actions at step {step}")
        if a["action"] != b["action"]:
            if not a["is_picker"] or a["state"] != b["state"]:
                raise RuntimeError(f"First action difference was not at a shared card reward: {step}")
            return step, a, b
    if len(ref) != len(low):
        raise RuntimeError("Trajectories ended at different steps without an observed action difference")
    return None


def configure_replay(args, manifest, vocab_path):
    labels = list(dict.fromkeys(line for line in vocab_path.read_text(encoding="utf-8-sig").splitlines() if line))
    os.environ["STS2_GAME_DIR"] = str(args.game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    sys.path.insert(0, str((args.upstream / "python").resolve(strict=True)))
    torch.set_num_threads(1)
    return labels, torch.device(manifest["device"])


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ref", "low", "package", "upstream", "game-bin", "dotnet"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--combat", type=int, metavar="FLOOR")
    args = parser.parse_args()
    ref_manifest = read_json(args.ref / "manifest.json")
    low_manifest = read_json(args.low / "manifest.json")
    vocab_path = check_inputs(args, ref_manifest, low_manifest)
    vocab = ref_manifest["vocab_sha256"]
    labels, device = configure_replay(args, ref_manifest, vocab_path)
    frozen_paths = [checked_file(args.package / CHECKPOINTS[k][0], ref_manifest["checkpoints"][k])
                    for k in ("frozen", "act3")]
    model_paths = [checked_file(run / "picker.pt", read_json(run / "train-summary.json")["checkpoint_sha256"])
                   for run in (args.ref, args.low)]
    frozen, specialist, ref_policy, low_policy = (load_policy(path, vocab).to(device).eval()
                                                   for path in frozen_paths + model_paths)
    seeds, saved_ref = saved_batch(args.ref, ref_manifest, args.seed)
    low_seeds, saved_low = saved_batch(args.low, low_manifest, args.seed)
    if seeds != low_seeds:
        raise ValueError("The original evaluation batches differ")
    lane = seeds.index(args.seed)
    limit = ref_manifest["decision_limit"]

    with TemporaryDirectory(prefix="picker-replay-", dir=args.scratch) as folder:
        engine_args = Namespace(out=Path(folder), engine_timeout=45)
        with Engines(engine_args, "replay", len(seeds)) as engines:
            def play(policy, force=None):
                return replay(engines, seeds, lane, frozen, specialist, policy, labels, device, limit,
                              force, combat_floor=args.combat)

            reference = play(ref_policy)
            lower = play(low_policy)
            for key, actual, saved in (("reference", reference[0], saved_ref), ("lower_kl", lower[0], saved_low)):
                if actual != saved:
                    raise RuntimeError(f"{key} failed to reproduce the evaluated row: actual={actual}; saved={saved}")
            report = dict(seed=args.seed, reproduced=True, original_batch=seeds,
                          reference=dict(result=reference[0], milestones=reference[2]),
                          lower_kl=dict(result=lower[0], milestones=lower[2]))
            diff = divergence(reference[1], lower[1])
            if diff is not None:
                step, a, b = diff
                force = dict(step=step, reference_frame={k: v for k, v in a.items() if k != "state"}, action=b["action"])
                changed = play(ref_policy, force)
                if changed[1][:step] != reference[1][:step]:
                    raise RuntimeError("Single-action replay did not reproduce the reference prefix")
                state = a["state"]
                report["first_disagreement"] = dict(step=step + 1, state=state,
                    reference_choice=state["options"][a["action"]], lower_kl_choice=state["options"][b["action"]])
                report["reference_swap_once"] = dict(result=changed[0], milestones=changed[2])
            if args.combat is None:
                print(json.dumps(report, indent=2, allow_nan=False), flush=True)
            else:
                print_combat(report, args.combat)


def print_combat(report, floor):
    print(f"Seed {report['seed']} | floor {floor} | both original rows verified")
    if "first_disagreement" in report:
        choice = report["first_disagreement"]
        print(f"Reward floor {choice['state']['floor']}: "
              f"{choice['reference_choice']['card'] or choice['reference_choice']['key']} -> "
              f"{choice['lower_kl_choice']['card'] or choice['lower_kl_choice']['key']}")
    names = ["reference", "lower_kl"]
    if "reference_swap_once" in report:
        names.append("reference_swap_once")
    for name in names:
        arm = report[name]
        rounds = arm["milestones"].get("combat_rounds", [])
        print(f"=== {name} | {arm['result']['outcome']} at floor {arm['result']['floor']} ===")
        entry = arm["milestones"].get("act2_floor33")
        if floor == 33 and entry is not None:
            print("Entry potions: " + ", ".join(entry["potions"]))
        if name == "reference_swap_once" and rounds == report["lower_kl"]["milestones"].get("combat_rounds", []):
            print("Same recorded rounds as lower_kl")
            continue
        for turn in rounds:
            print("TURN", json.dumps(turn, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
