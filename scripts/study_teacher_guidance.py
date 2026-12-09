"""Audit public teacher inputs, then collect and compare on-policy distillation data."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from math import isfinite
from time import monotonic
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_alphadefect_ppo import Engines, Game, Start, episode, outcome, policy_batch, request, run_lock, set_frame, write_json
from scripts.study_dual_clock_ppo import paired
from sts2_rl.online_ppo import reference_kl
from sts2_rl.student import COMBAT_SCHEMA, encode, load_policy, vocabulary_hash

TEACHER_SHA = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"
NORMAL = {"won", "lost"}
PUBLIC_FIELDS = ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")
CPU_AUDIT_TOLERANCE = 1e-6
GPU_AUDIT_TOLERANCE = 2e-5


class BudgetElapsed(Exception):
    pass


def check_budget(args):
    if getattr(args, "deadline", None) is not None and monotonic() >= args.deadline:
        raise BudgetElapsed


def progress(args, phase, completed, planned):
    write_json(args.out / "progress.json", dict(status="running", phase=phase, completed=completed, planned=planned))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_visible(obs):
    from sts2env.protocol import TokenKind

    if (obs.header[0] != 28 or obs.num_actions <= 0 or obs.done or obs.stuck
        or np.any(obs.tok_priv) or np.isin(obs.tok_ints[:, 0], (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE)).any()
        or obs.extra):
        raise RuntimeError("Refusing nonpublic or invalid teacher input")


class Teacher:
    def __init__(self, args, device=None):
        from ability_test import load_net
        from sts2rl.actor import MODE_RUN
        from sts2rl.features import Ragged, collate_ragged

        self.mode, self.ragged, self.collate = MODE_RUN, Ragged, collate_ragged
        self.device = torch.device(device or args.teacher_device)
        self.net, _ = load_net(str(args.teacher))
        self.net.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def probabilities(self, observations):
        for obs in observations:
            check_visible(obs)
        batch = self.collate(self.ragged.from_obs(observations, np.full(len(observations), self.mode)),
                             attend=bool(self.net.cfg.macro_attend)).to(self.device)
        logits, _ = self.net(batch)
        values = logits.float().softmax(dim=-1).cpu().numpy()
        result = []
        for obs, probability in zip(observations, values, strict=True):
            p = probability[:obs.num_actions]
            if not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=1e-6):
                raise RuntimeError("Teacher probability outside legal candidate set")
            result.append(p)
        return result


def public_differences(a, b):
    return [field for field in PUBLIC_FIELDS if not np.array_equal(getattr(a, field), getattr(b, field))]


def probability_difference(a, b):
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else None


def anchor_passed(repeat_diff, mutations, runtime_repeat_diff=None):
    """Require exact public arrays and a stable CPU shadow; GPU noise is separate."""
    if repeat_diff or not any(m["hidden_changed"] for m in mutations):
        return False
    if runtime_repeat_diff is not None and runtime_repeat_diff > GPU_AUDIT_TOLERANCE:
        return False
    for m in mutations:
        d = m["max_probability_difference"]
        if m["public_differences"] or d is None or d > CPU_AUDIT_TOLERANCE:
            return False
        if "runtime_max_probability_difference" in m:
            d = m["runtime_max_probability_difference"]
            if d is None or d > GPU_AUDIT_TOLERANCE:
                return False
    return True


def hidden_signature(obs, kind):
    """Audit only: never passed to teacher or student. Compare hidden order/content."""
    from sts2env.protocol import TokenKind, Zone

    if kind == "combat":
        mask = (obs.tok_ints[:, 0] == TokenKind.CARD) & (obs.tok_ints[:, 2] == Zone.DRAW)
        ids = obs.tok_ints[mask, 1]
        ranks = obs.tok_priv[mask, 0]
        return tuple(int(x) for x in ids[np.argsort(ranks)])
    mask = obs.tok_ints[:, 0] == TokenKind.FUTURE_CONTENT
    return tuple(sorted((tuple(t.tolist()), tuple(f.tolist())) for t, f in zip(obs.tok_ints[mask], obs.tok_feats[mask])))


def frame(engines, command):
    obs, error = engines.call({0: command})[0]
    if error is not None or obs is None or obs.done or obs.stuck or obs.num_actions <= 0:
        raise RuntimeError(f"Audit replay failed: {error}")
    return obs


def find_anchors(engines, seed, teacher):
    from sts2env.protocol import TokenKind, Zone

    obs = frame(engines, request(seed))
    tape, anchors = [], {}
    for _ in range(256):
        check_visible(obs)
        if obs.decision.name == "MAP" and "strategy" not in anchors:
            anchors["strategy"] = (list(tape), obs)
        draw = (obs.tok_ints[:, 0] == TokenKind.CARD) & (obs.tok_ints[:, 2] == Zone.DRAW)
        if obs.in_combat and len(set(obs.tok_ints[draw, 1].tolist())) >= 2 and "combat" not in anchors:
            anchors["combat"] = (list(tape), obs)
        if len(anchors) == 2:
            return anchors
        action = int(teacher.probabilities([obs])[0].argmax())
        tape.append(action)
        obs = frame(engines, dict(op="step", action=action))
    raise RuntimeError(f"Could not find both audit anchors for {seed}")


def audit(args, teacher, runtime_teacher=None):
    # A CPU reference avoids mistaking nondeterministic GPU reductions for seed leakage.
    # The runtime device is additionally checked, including identical-input repeats.
    checks = []
    with Engines(args, "teacher-audit", 1) as engines:
        for i in range(args.audit_count):
            check_budget(args)
            progress(args, "audit", i, args.audit_count)
            seed = f"{args.prefix}A{i:06X}"
            anchors = find_anchors(engines, seed, teacher)
            for kind, (tape, anchor) in anchors.items():
                base = dict(request(seed), replay=tape)
                public = frame(engines, base)
                check_visible(public)
                repeat_diff = public_differences(anchor, public)
                p = teacher.probabilities([public])[0]
                runtime_p, runtime_repeat_diff = None, None
                if runtime_teacher is not None:
                    runtime_p = runtime_teacher.probabilities([public])[0]
                    control = [probability_difference(runtime_p, runtime_teacher.probabilities([public])[0])
                               for _ in range(4)]
                    if any(d is None for d in control):
                        raise RuntimeError("Runtime teacher candidate shape changed on identical input")
                    runtime_repeat_diff = max(control)
                private = frame(engines, dict(base, privileged=True, future_content=True))
                signature = hidden_signature(private, kind)
                mutations = []
                for salt in (173, 941, 2027):
                    change = dict(reseed=salt, keep_top=True, rewards=True) if kind == "combat" else dict(branch=salt)
                    other = frame(engines, dict(base, **change))
                    check_visible(other)
                    differences = public_differences(public, other)
                    q = teacher.probabilities([other])[0]
                    private_other = frame(engines, dict(base, privileged=True, future_content=True, **change))
                    hidden_changed = hidden_signature(private_other, kind) != signature
                    mutation = dict(salt=salt, hidden_changed=hidden_changed, public_differences=differences,
                                    max_probability_difference=probability_difference(p, q))
                    if runtime_teacher is not None:
                        runtime_q = runtime_teacher.probabilities([other])[0]
                        mutation["runtime_max_probability_difference"] = probability_difference(runtime_p, runtime_q)
                    mutations.append(mutation)
                passed = anchor_passed(repeat_diff, mutations, runtime_repeat_diff)
                checks.append(dict(seed=seed, category=kind, floor=int(public.floor), prefix_length=len(tape),
                                   repeat_differences=repeat_diff, mutations=mutations,
                                   runtime_repeat_max_probability_difference=runtime_repeat_diff, passed=passed))
                print(f"audit {seed} {kind}: {'passed' if passed else 'not passed'}", flush=True)
    return dict(status="passed" if all(c["passed"] for c in checks) else "not_passed", checks=checks,
                cpu_reference_tolerance=CPU_AUDIT_TOLERANCE,
                runtime_device=args.teacher_device, runtime_tolerance=GPU_AUDIT_TOLERANCE if runtime_teacher is not None else None,
                scope="sampled map and combat positions; not an exhaustive NoSL certification")


@torch.inference_mode()
def play_batch(engines, seeds, teacher, policy, *, collect, stride):
    """Teacher labels only public live observations; student actions never consult labels."""
    games = [Game(seed) for seed in seeds]
    records = [[] for _ in seeds]
    seen = [0] * len(seeds)
    results = [None] * len(seeds)
    replies = engines.call({i: request(seed) for i, seed in enumerate(seeds)})
    while replies:
        live = {}
        for i, (obs, error) in replies.items():
            game = games[i]
            status, reason = outcome(obs, error, game.decisions, 6000)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            set_frame(game, obs)
            if status is not None:
                results[i] = episode(game, status, reason)
                if status == "engine_failed":
                    engines.replace(i)
            else:
                check_visible(obs)
                live[i] = obs
        if not live:
            break
        ids = list(live)
        # The student chooses without any teacher probability. Only selected states are annotated.
        if policy is not None:
            positions = [engines.project(live[i], policy.power_ids) for i in ids]
            acts = policy(*policy_batch(positions, next(policy.parameters()).device)).argmax(dim=-1).tolist()
        selected = []
        if collect:
            for i, obs in live.items():
                if obs.num_actions <= 1:
                    continue
                if obs.in_combat:
                    seen[i] += 1
                    if (seen[i] - 1) % stride:
                        continue
                selected.append(i)
        # A single legal candidate has probability one; skip expensive teacher inference.
        query = [i for i in ids if live[i].num_actions > 1] if policy is None else selected
        labels = dict(zip(query, teacher.probabilities([live[i] for i in query]), strict=True)) if query else {}
        if policy is None:
            acts = [int(labels[i].argmax()) if i in labels else 0 for i in ids]
        act_by_id = dict(zip(ids, acts, strict=True))
        for i in selected:
            obs, action = live[i], act_by_id[i]
            p = labels[i]
            row = engines.describe(obs, action, p)
            row.pop("pr", None)
            row.update(teacher_probs=p.tolist(), teacher_action=int(p.argmax()),
                       step=games[i].decisions, act=int(obs.act), combat=bool(obs.in_combat))
            records[i].append(row)
        for i in ids:
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=act_by_id[i]) for i in ids})
    return [dict(seed=seed, result=run, samples=samples if run["outcome"] in NORMAL else [])
            for seed, run, samples in zip(seeds, results, records, strict=True)]


def cohort(args, phase, prefix, count, teacher, policy, collect):
    folder = args.out / phase
    folder.mkdir(exist_ok=True)
    rows = []
    with Engines(args, phase, args.envs) as engines:
        for offset in range(0, count, args.envs):
            seeds = [f"{prefix}{i:06X}" for i in range(offset, min(offset + args.envs, count))]
            path = folder / f"{offset:06d}.json"
            if path.exists():
                batch = read(path)["rows"]
            else:
                check_budget(args)
                progress(args, phase, len(rows), count)
                batch = play_batch(engines, seeds, teacher, policy, collect=collect, stride=args.combat_stride)
                write_json(path, dict(rows=batch))
            if [row["seed"] for row in batch] != seeds:
                raise ValueError(f"Saved cohort seeds differ: {path}")
            rows.extend(batch)
            progress(args, phase, len(rows), count)
            if len(rows) % 8 == 0 or len(rows) == count:
                print(f"{phase}: {len(rows)}/{count}", flush=True)
    return rows


def summary(rows):
    runs = [row["result"] for row in rows]
    samples = [s for row in rows for s in row["samples"]]
    labels = Counter(f"act{s['act'] + 1}-{'combat' if s['combat'] else 'strategy'}" for s in samples)
    return dict(seeds=len(rows), outcomes=dict(Counter(r["outcome"] for r in runs)),
                reached_act2=sum(r["act"] >= 1 for r in runs if r["outcome"] in NORMAL),
                reached_act3=sum(r["act"] >= 2 for r in runs if r["outcome"] in NORMAL),
                labels=dict(labels), label_count=len(samples),
                disagreements=sum(s["a"] != s["teacher_action"] for s in samples))


def fit(args, init, datasets, vocab, name):
    """Fixed number of updates, group-balanced samples and a frozen policy anchor."""
    data = defaultdict(list)
    for rows in datasets:
        for row in rows:
            for sample in row["samples"]:
                key = (sample["act"], sample["combat"])
                data[key].append((encode(sample, init.power_ids), torch.tensor(sample["teacher_probs"])))
    if not data:
        raise ValueError("No complete, public teacher labels")
    path, report = args.out / f"{name}.pt", args.out / f"{name}-fit.json"
    if path.exists() and report.exists():
        if digest(path) != read(report)["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint hash changed: {name}")
        return load_policy(path, vocab).to(args.student_device)
    check_budget(args)
    progress(args, "fit-" + name, 0, args.fit_updates)
    torch.manual_seed(20261204)
    model = deepcopy(init).to(args.student_device).train()
    anchor = deepcopy(init).to(args.student_device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(20261204)
    groups = list(data)
    last = None
    for n in range(args.fit_updates):
        part = []
        for _ in range(64):
            group = data[groups[int(rng.integers(len(groups)))]]
            part.append(group[int(rng.integers(len(group)))])
        positions, labels = zip(*part, strict=True)
        batch = policy_batch(positions, args.student_device)
        target = pad_sequence(labels, batch_first=True).to(args.student_device)
        logits = model(*batch)
        loss = -(target * F.log_softmax(logits, dim=-1).masked_fill(~batch[-1], 0)).sum(-1).mean()
        with torch.no_grad():
            old = anchor(*batch)
        kl = reference_kl(old, logits, batch[-1]).mean()
        optimizer.zero_grad(set_to_none=True)
        (loss + 0.2 * kl).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        last = dict(teacher_ce=float(loss.detach()), anchor_kl=float(kl.detach()))
        if (n + 1) % 128 == 0 or n + 1 == args.fit_updates:
            progress(args, "fit-" + name, n + 1, args.fit_updates)
            print(f"fit {name}: {n+1}/{args.fit_updates}", flush=True)
    blob = dict(schema=COMBAT_SCHEMA, vocab_sha256=vocab, power_ids=init.power_ids, widths=init.widths,
                state={k: v.cpu() for k, v in model.state_dict().items()},
                train_seeds=sorted({row["seed"] for rows in datasets for row in rows}))
    pending = path.with_suffix(".tmp")
    torch.save(blob, pending)
    pending.replace(path)
    write_json(report, dict(updates=args.fit_updates, checkpoint_sha256=digest(path), last=last,
                            labels={f"{a+1}:{b}": len(rows) for (a, b), rows in data.items()}))
    return model.eval()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "teacher", "init", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--student-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--audit-count", type=int, default=2)
    parser.add_argument("--collect-count", type=int, default=16)
    parser.add_argument("--eval-count", type=int, default=16)
    parser.add_argument("--fit-updates", type=int, default=256)
    parser.add_argument("--combat-stride", type=int, default=3)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--prefix", default="TG1")
    parser.add_argument("--max-hours", type=float, default=0, help="Soft invocation budget; finish the current batch or fit")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if (min(args.audit_count, args.collect_count, args.eval_count, args.fit_updates, args.combat_stride, args.envs) <= 0
        or not args.prefix.startswith("TG") or not args.prefix.isalnum() or not args.prefix.isupper()
        or not isfinite(args.max_hours) or args.max_hours < 0):
        parser.error("Use positive budgets and a distinct TG... prefix")
    for name in ("upstream", "game_bin", "dotnet", "teacher", "init"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    args.engine_timeout = 45
    if digest(args.teacher) != TEACHER_SHA:
        raise ValueError("Unexpected frozen teacher checkpoint")
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools")]
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    plan = dict(schema="teacher-guidance-v1", teacher_sha256=TEACHER_SHA, init_sha256=digest(args.init),
                engine_sha256=digest(args.upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                vocab_sha256=vocab, code_sha256=digest(Path(__file__)),
                teacher_code_sha256={name: digest(args.upstream / name) for name in
                                     ("python/sts2rl/model.py", "python/sts2rl/features.py", "tools/ability_test.py")},
                config={k: v for k, v in vars(args).items() if not isinstance(v, Path) and k not in ("audit_only", "max_hours")})
    args.out.mkdir(parents=True, exist_ok=True)
    args.deadline = monotonic() + 3600 * args.max_hours if args.max_hours else None
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("Study manifest differs")
        if not manifest.exists():
            write_json(manifest, plan)
        try:
            run_study(args, vocab)
        except BudgetElapsed:
            previous = args.out / "progress.json"
            state = read(previous) if previous.exists() else {}
            state["status"] = "paused"
            write_json(previous, state)
            print("Soft time budget reached; rerun the same configuration to resume.", flush=True)
        except BaseException:
            previous = args.out / "progress.json"
            state = read(previous) if previous.exists() else {}
            state["status"] = "failed"
            write_json(previous, state)
            raise


def run_study(args, vocab):
    teacher = Teacher(args)
    report = args.out / "audit.json"
    if report.exists():
        verified = read(report)
    elif args.teacher_device == "cuda":
        cpu_teacher = Teacher(args, device="cpu")
        verified = audit(args, cpu_teacher, teacher)
        del cpu_teacher
    else:
        verified = audit(args, teacher)
    write_json(report, verified)
    if verified["status"] != "passed":
        print(json.dumps(verified, indent=2), flush=True)
        raise RuntimeError("Teacher input audit did not pass; no training labels collected")
    if args.audit_only:
        print(json.dumps(verified, indent=2), flush=True)
        return
    initial = load_policy(args.init, vocab).to(args.student_device).eval()
    teacher_rows = cohort(args, "teacher-train", args.prefix + "T", args.collect_count, teacher, None, True)
    t0 = fit(args, initial, [teacher_rows], vocab, "T0")
    dagger_rows = cohort(args, "dagger-train", args.prefix + "D", args.collect_count, teacher, t0, True)
    # Extra updates on the old corpus are the control for one DAgger iteration.
    control = fit(args, t0, [teacher_rows], vocab, "T0-long")
    t1 = fit(args, t0, [teacher_rows, dagger_rows], vocab, "T1")
    evaluation, evaluated = {}, {}
    for name, policy in (("teacher", None), ("initial", initial), ("T0", t0), ("T0-long", control), ("T1", t1)):
        evaluated[name] = cohort(args, "eval-" + name, args.prefix + "E", args.eval_count, teacher, policy, False)
        evaluation[name] = summary(evaluated[name])
    joined = [dict(seed=row["seed"], arms={k: rows[i]["result"] for k, rows in evaluated.items()})
              for i, row in enumerate(evaluated["initial"])]
    if any(any(run["seed"] != row["seed"] for run in row["arms"].values()) for row in joined):
        raise ValueError("Evaluation arms do not have identical seed order")
    comparisons = {}
    for a, b in (("T0-long", "T1"), ("initial", "T0"), ("initial", "T1"), ("initial", "teacher")):
        comparisons[f"{b}_minus_{a}"] = dict(
            wins=paired(joined, a, b, lambda r: r["outcome"] == "won", args.eval_count),
            act2=paired(joined, a, b, lambda r: r["act"] >= 1, args.eval_count),
            act3=paired(joined, a, b, lambda r: r["act"] >= 2, args.eval_count))
    result = dict(status="complete", audit=verified["status"], primary_metric="whole_run_wins", evaluation=evaluation,
                  primary_comparison="T1_minus_T0-long", comparisons=comparisons,
                  collection=dict(teacher=summary(teacher_rows), student_dagger=summary(dagger_rows)))
    write_json(args.out / "summary.json", result)
    write_json(args.out / "progress.json", dict(status="complete"))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
