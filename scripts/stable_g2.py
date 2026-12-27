"""Stable public greedy decisions and repeatability checks for local G2 experiments."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_ar7 as ar7
from scripts import study_entity_architecture as arch


ROOT = base.local.RUNS / "local-g2-v115-combat-v1"
CHECK = ROOT / "stability"
PROBE = "LGDE0001C9"
REPEAT = [PROBE] + [f"LGDE{i:06X}" for i in range(63)]
TOLERANCE = 1e-4


def decide(values, tolerance=TOLERANCE):
    """Choose the first legal candidate in the top score band. Padding is -inf."""
    gap = values.max(axis=1, keepdims=True) - values
    if np.isnan(gap).any():
        raise ValueError("Nonfinite greedy scores or empty legal set")
    return (gap <= tolerance).argmax(axis=1), ((gap >= tolerance/2) & (gap <= 1.5*tolerance)).any(axis=1)


@torch.inference_mode()
def greedy(model, positions, counters):
    device = next(model.parameters()).device
    scores = model(*arch.to_batch(positions, model, device)).cpu().numpy()
    choices, borderline = decide(scores)
    # Re-score the rare boundary cases with a canonical shape and lane, so
    # harmless rounding in the initial batch cannot flip the tolerance test.
    for i in np.flatnonzero(borderline):
        one = model(*arch.to_batch([positions[i]], model, device)).cpu().numpy()
        choices[i] = decide(one)[0][0]
    counters["rescored"] += int(borderline.sum())
    counters["changed_argmax"] += int((choices != scores.argmax(axis=1)).sum())
    return choices.tolist()


def combat(obs):
    return obs.act == 1 and obs.in_combat and obs.num_actions > 1


def hash_frame(h, obs):
    for key in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
        h.update(getattr(obs, key).tobytes())


@torch.inference_mode()
def play(engines, seeds, g2, specialist=None, *, training=False, capture=False):
    """The frozen controller acts everywhere except Act 2 multi-action combat."""
    if training and specialist is None:
        raise ValueError("Missing training policy")
    if specialist is not None:
        specialist.eval()
    games = [arch.Game(seed) for seed in seeds]
    rows, samples = [None]*len(seeds), []
    parts = [[] for _ in seeds]
    hashes = [sha256() for _ in seeds]
    traces = [dict(entry=None, first=None, combat=0, changed=0, checkpoints=[]) for _ in seeds]
    counters = Counter()
    replies = engines.call({i: arch.request(s) for i, s in enumerate(seeds)})
    while replies:
        actions, frozen, active, live = {}, {}, {}, {}
        for i, (obs, error) in replies.items():
            game = games[i]
            status, reason = arch.outcome(obs, error, game.decisions, 6000)
            if not game.decisions and status:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)
            if status:
                rows[i] = arch.episode(game, status, reason)
                if training:
                    samples.extend(ar7.finish_episode(parts[i], status))
                    parts[i] = []
                if status == "engine_failed":
                    engines.replace(i)
                continue
            arch.check_visible(obs)
            if not game.decisions and (obs.act != 0 or int(obs.header[12]) != 0):
                raise ValueError("Unexpected opening frame")
            live[i] = obs
            if not training:
                hash_frame(hashes[i], obs)
                if obs.act == 1 and traces[i]["entry"] is None:
                    traces[i]["entry"] = hashes[i].hexdigest()
            if obs.num_actions == 1:
                actions[i] = 0
                continue
            position = arch.public_position(obs)
            if combat(obs):
                traces[i]["combat"] += 1
                if specialist is not None:
                    active[i] = position
                    if training:
                        continue
            frozen[i] = position
        if frozen:
            actions.update(zip(frozen, greedy(g2, list(frozen.values()), counters), strict=True))
        if active and training:
            inputs = arch.to_batch(list(active.values()), g2, next(g2.parameters()).device)
            logits, values = specialist(*inputs)
            dist = Categorical(logits=logits / TEMPERATURE)
            choices = dist.sample()
            for i, a, logp, v in zip(active, choices.tolist(), dist.log_prob(choices).tolist(),
                                     values.tolist(), strict=True):
                parts[i].append(ar7.Sample(active[i], a, logp, v))
                actions[i] = a
        elif active:
            for i, a in zip(active, greedy(specialist, list(active.values()), counters), strict=True):
                if actions[i] != a:
                    traces[i]["changed"] += 1
                    if traces[i]["first"] is None:
                        traces[i]["first"] = dict(index=traces[i]["combat"]-1,
                                                  prefix=hashes[i].hexdigest(), proposed=actions[i])
                actions[i] = a
        for i, obs in live.items():
            a = actions[i]
            if not 0 <= a < obs.num_actions:
                raise ValueError("Illegal action")
            if not training:
                if capture and combat(obs):
                    traces[i]["checkpoints"].append([hashes[i].hexdigest(), a])
                hashes[i].update(a.to_bytes(4, "little"))
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=actions[i]) for i in live}) if live else {}
    for t, h in zip(traces, hashes, strict=True):
        if not training:
            t["trajectory"] = h.hexdigest()
    return dict(runs=rows, traces=traces, counters=dict(counters)), samples


TEMPERATURE = 0.2


def audit_plan(info):
    return dict(info, stable=arch.digest(Path(__file__)), tolerance=TOLERANCE,
                check_seeds=REPEAT, widths=[32, 16], order=["forward", "reverse"])


def verify(report):
    if (report["status"] != "passed" or sorted(report["trajectories"]) != sorted(REPEAT)
            or any(not row["match"] for row in report["trajectories"].values())
            or len(set(report["clone_choices"])) != 1):
        raise ValueError("Inconsistent evaluation")


@torch.inference_mode()
def clone_check(g2, args):
    with arch.Engines(args, "clones", 1) as engines:
        obs, err = engines.call({0: arch.request(PROBE)})[0]
        for step in range(7):
            if err or obs.done or obs.stuck:
                raise ValueError("Probe unavailable")
            arch.check_visible(obs)
            pos = arch.public_position(obs)
            if step == 6:
                break
            action = greedy(g2, [pos], Counter())[0]
            obs, err = engines.call({0: dict(op="step", action=action)})[0]
        choices, original = [], []
        for width in (1, 8, 16, 32):
            batch = [pos]*width
            scores = g2(*arch.to_batch(batch, g2, args.student_device))
            original.extend(scores.argmax(1).tolist())
            choices.extend(greedy(g2, batch, Counter()))
        if len(set(choices)) != 1:
            raise ValueError("Clone choices differ")
        print("clone check", Counter(original), Counter(choices), flush=True)
        return original, choices


def main():
    args, g2, _, info = base.prepare(CHECK, "LGB", 2048)
    args.out = CHECK
    g2.to(args.student_device).eval().requires_grad_(False)
    with source.running(CHECK):
        base.bind(CHECK, audit_plan(info))
        dest = CHECK / "summary.json"
        if dest.exists():
            verify(arch.read(dest))
            return
        arch.progress(args, "clones", 0, 128)
        original, choices = clone_check(g2, args)
        copies = []
        for width, seeds in [(32, REPEAT), (16, REPEAT[::-1])]:
            records = {}
            with arch.Engines(args, f"repeat-{width}", width) as engines:
                for start in range(0, len(seeds), width):
                    block = seeds[start:start+width]
                    batch, _ = play(engines, block, g2)
                    arch.write_json(CHECK / f"repeat-{width}-{start}.json", batch)
                    for row, trace in zip(batch["runs"], batch["traces"], strict=True):
                        records[row["seed"]] = (row, trace["trajectory"])
                    arch.progress(args, f"repeat-{width}", len(copies)*len(REPEAT)+len(records), 128)
                    print("repeat", width, len(records), flush=True)
            copies.append(records)
        a, b = copies
        rows = {s: dict(match=a[s] == b[s] and a[s][0]["outcome"] in arch.NORMAL,
                        decisions=a[s][0]["decisions"], outcomes=[a[s][0]["outcome"], b[s][0]["outcome"]])
                for s in REPEAT}
        failures = [s for s in rows if not rows[s]["match"]]
        print("mismatches", failures, flush=True)
        report = dict(status="passed" if not failures else "failed", trajectories=rows,
                      clone_choices=choices, original_choices=original)
        verify(report)
        arch.write_json(dest, report)
        arch.write_json(CHECK / "progress.json", dict(status="complete"))


if __name__ == "__main__":
    main()
