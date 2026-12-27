"""Shared-corpus architecture ablation: compact/wide MLP, entity pool, entity attention."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from scripts.train_alphadefect_ppo import Engines, Game, episode, outcome, request, run_lock, set_frame, write_json
from scripts.study_teacher_guidance import (Teacher, TEACHER_SHA, NORMAL, audit, check_visible, BudgetElapsed,
                                             check_budget, progress, read, digest)
from scripts.study_dual_clock_ppo import paired
from sts2_rl.entity_student import EntityStudent, PublicPosition, collate_public, public_position, RAW_SCHEMA
from sts2_rl.student import StudentPolicy, COMBAT_SCHEMA, DEFAULT_WIDTHS, collate, encode, load_policy, vocabulary_hash

INIT_SHA = "eab242cf635c5aa18cab8276b67aae9b33153da7f35e625b1019fee2a620598a"
ARMS = ("A0", "A1", "A2", "A3")
WIDE = (352, 320, 344)
FIELDS = ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")


def build(arm, powers):
    if arm in ("A0", "A1"):
        return StudentPolicy(powers, widths=DEFAULT_WIDTHS if arm == "A0" else WIDE)
    if arm in ("A2", "A3"):
        return EntityStudent("pool" if arm == "A2" else "attention")
    raise ValueError(f"Unknown arm {arm}")


def raw_model(model):
    return isinstance(model, EntityStudent)


def to_batch(positions, model, device):
    return tuple(t.to(device) for t in (collate_public(positions) if raw_model(model) else collate(positions)))


@torch.inference_mode()
def rollout(engines, seeds, teacher, policy, collect, stride):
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
        if policy is not None:
            positions = [public_position(live[i]) if raw_model(policy) else engines.project(live[i], policy.power_ids)
                         for i in ids]
            acts = policy(*to_batch(positions, policy, next(policy.parameters()).device)).argmax(-1).tolist()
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
        query = [i for i in ids if live[i].num_actions > 1] if policy is None else selected
        labels = dict(zip(query, teacher.probabilities([live[i] for i in query]), strict=True)) if query else {}
        if policy is None:
            acts = [int(labels[i].argmax()) if i in labels else 0 for i in ids]
        chosen = dict(zip(ids, acts, strict=True))
        for i in selected:
            obs, p = live[i], labels[i]
            compact = engines.describe(obs, chosen[i], p)
            compact.pop("pr", None)
            compact.pop("teacher_probs", None)
            records[i].append((dict(seed=seeds[i], step=games[i].decisions, act=int(obs.act), combat=bool(obs.in_combat),
                                    compact=compact), public_position(obs), torch.tensor(p, dtype=torch.float32)))
        for i in ids:
            games[i].decisions += 1
        replies = engines.call({i: dict(op="step", action=chosen[i]) for i in ids})
    samples = [sample for items, run in zip(records, results, strict=True) if run["outcome"] in NORMAL for sample in items]
    return results, samples


def pack(runs, samples):
    """Store ragged public records as a few contiguous tensors, not one storage per token."""
    meta, positions, targets = zip(*samples, strict=True) if samples else ((), (), ())
    lengths_t = [len(p.tok_ints) for p in positions]
    lengths_c = [len(p.cand_ints) for p in positions]
    return dict(schema="public-corpus-shard-v1", runs=runs, meta=list(meta),
                headers=torch.stack([p.header for p in positions]) if positions else torch.empty((0, 34), dtype=torch.int32),
                tok_ints=torch.cat([p.tok_ints for p in positions]) if positions else torch.empty((0, 5), dtype=torch.int32),
                tok_feats=torch.cat([p.tok_feats for p in positions]) if positions else torch.empty((0, 30)),
                cand_ints=torch.cat([p.cand_ints for p in positions]) if positions else torch.empty((0, 5), dtype=torch.int32),
                cand_feats=torch.cat([p.cand_feats for p in positions]) if positions else torch.empty((0, 20)),
                tok_offsets=torch.tensor(np.cumsum([0, *lengths_t])), cand_offsets=torch.tensor(np.cumsum([0, *lengths_c])),
                targets=torch.cat(targets) if targets else torch.empty(0))


def save_pt(path, blob):
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


def collect_cohort(args, phase, prefix, count, teacher, policy):
    folder = args.out / phase
    folder.mkdir(exist_ok=True)
    paths = []
    with Engines(args, phase, args.envs) as engines:
        for offset in range(0, count, args.envs):
            seeds = [f"{prefix}{i:06X}" for i in range(offset, min(offset + args.envs, count))]
            path = folder / f"{offset:06d}.pt"
            if path.exists():
                runs = torch.load(path, weights_only=True, map_location="cpu")["runs"]
            else:
                check_budget(args)
                progress(args, phase, offset, count)
                runs, samples = rollout(engines, seeds, teacher, policy, True, args.combat_stride)
                save_pt(path, pack(runs, samples))
            if [r["seed"] for r in runs] != seeds:
                raise ValueError(f"Corpus seed mismatch: {path}")
            paths.append(path)
            progress(args, phase, offset + len(seeds), count)
            if (offset + len(seeds)) % 8 == 0 or offset + len(seeds) == count:
                print(f"{phase}: {offset+len(seeds)}/{count}", flush=True)
    return paths


@dataclass
class Example:
    compact: object
    public: PublicPosition
    target: torch.Tensor
    source: str
    act: int
    combat: bool


def unpack(blob, powers, source):
    if blob.get("schema") != "public-corpus-shard-v1":
        raise ValueError("Invalid raw corpus schema")
    to, co = blob["tok_offsets"].tolist(), blob["cand_offsets"].tolist()
    if (len(to) != len(blob["meta"]) + 1 or len(co) != len(to) or to[-1] != len(blob["tok_ints"])
        or co[-1] != len(blob["cand_ints"]) or co[-1] != len(blob["targets"])):
        raise ValueError("Invalid corpus offsets")
    for i, m in enumerate(blob["meta"]):
        t, c = slice(to[i], to[i + 1]), slice(co[i], co[i + 1])
        raw = PublicPosition(blob["headers"][i], blob["tok_ints"][t], blob["tok_feats"][t],
                             blob["cand_ints"][c], blob["cand_feats"][c])
        target = blob["targets"][c]
        compact = encode(m["compact"], powers)
        if (len(target) != len(compact.candidates) or len(target) < 2 or len(raw.tok_ints) == 0
            or raw.header[0] != 28 or torch.isin(raw.tok_ints[:, 0], torch.tensor([17, 20])).any()
            or not torch.isfinite(target).all() or (target < 0).any() or abs(float(target.sum()) - 1) > 1e-6):
            raise ValueError("Invalid public training label")
        yield Example(compact, raw, target, source, m["act"], m["combat"])


def load_corpus(paths_by_source, powers):
    data, hashes, groups, seeds = [], {}, Counter(), set()
    for source, paths in paths_by_source.items():
        for path in paths:
            hashes[str(path.parent.name + "/" + path.name)] = digest(path)
            blob = torch.load(path, weights_only=True, map_location="cpu")
            for run in blob["runs"]:
                if run["seed"] in seeds:
                    raise ValueError("Duplicate training/validation seed")
                seeds.add(run["seed"])
            for example in unpack(blob, powers, source):
                data.append(example)
                groups[f"{source}/act{example.act+1}-{'combat' if example.combat else 'strategy'}"] += 1
    if not data:
        raise ValueError("No valid public corpus samples")
    return data, hashes, groups, seeds


def labeled_batch(examples, model, device):
    positions = [s.public if raw_model(model) else s.compact for s in examples]
    batch = to_batch(positions, model, device)
    target = pad_sequence([s.target for s in examples], batch_first=True).to(device)
    return batch, target


def microbatches(examples, model, max_items=16, max_cells=2_000_000):
    """Bound padded attention memory without changing the logical sample budget."""
    if not raw_model(model):
        yield examples
        return
    current, longest = [], 0
    for sample in examples:
        length = len(sample.public.tok_ints)
        proposed = max(longest, length)
        if current and (len(current) >= max_items or (len(current) + 1) * proposed**2 > max_cells):
            yield current
            current, longest = [], 0
        current.append(sample)
        longest = max(longest, length)
    if current:
        yield current


@torch.inference_mode()
def label_metrics(data, model, device, size):
    model.eval()
    totals = defaultdict(Counter)
    for start in range(0, len(data), size):
        for part in microbatches(data[start:start + size], model):
            batch, target = labeled_batch(part, model, device)
            logits = model(*batch)
            ce = -(target * F.log_softmax(logits, -1).masked_fill(~batch[-1], 0)).sum(-1)
            entropy = -(target * target.clamp_min(1e-30).log()).sum(-1)
            right = logits.argmax(-1) == target.argmax(-1)
            for s, vals in zip(part, torch.stack((ce, ce - entropy, right.float()), dim=1).cpu().tolist(), strict=True):
                key = f"{s.source}/{'combat' if s.combat else 'strategy'}"
                b = totals[key]
                b["n"] += 1
                for k, v in zip(("ce", "teacher_kl", "top1"), vals, strict=True):
                    b[k] += v
    return {k: dict(n=v["n"], **{m: x / v["n"] for m, x in v.items() if m != "n"}) for k, v in totals.items()}


def fit(args, arm, train, validation, powers, vocab, data_hash, train_seeds, validation_seeds):
    """Identical sampled examples at each update; fixed final weights, no holdout selection."""
    device = torch.device(args.student_device)
    torch.manual_seed(20261204)
    model = build(arm, powers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    path = args.out / f"{arm}.pt"
    report = args.out / f"{arm}-fit.json"
    latest = args.out / f"{arm}-latest.pt"
    n = 0
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=True)
        if ck["data_sha256"] != data_hash or ck["arm"] != arm:
            raise ValueError("Training corpus or arm changed on resume")
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        n = int(ck["updates"])
    if path.exists() and report.exists():
        if digest(path) != read(report)["checkpoint_sha256"] or n != args.fit_updates:
            raise ValueError(f"Exported checkpoint differs: {arm}")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["state"])
        return model.eval(), read(report)
    sources = {key: [i for i, s in enumerate(train) if s.source == key] for key in ("teacher", "student")}
    if any(not pool for pool in sources.values()):
        raise ValueError("Both teacher and frozen-student source groups must contain labels")
    model.train()
    progress(args, "fit-" + arm, n, args.fit_updates)
    while n < args.fit_updates:
        check_budget(args)
        rng = np.random.default_rng(20261205 + n)
        indices = np.concatenate([rng.choice(pool, args.batch_size // 2, replace=True) for pool in sources.values()])
        examples = [train[int(i)] for i in indices]
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for part in microbatches(examples, model):
            batch, target = labeled_batch(part, model, device)
            logits = model(*batch)
            loss = -(target * F.log_softmax(logits, -1).masked_fill(~batch[-1], 0)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite architecture distillation loss")
            weight = len(part) / len(examples)
            (weight * loss).backward()
            loss_total += weight * loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        n += 1
        expired = args.deadline is not None and monotonic() >= args.deadline
        if n % 128 == 0 or n == args.fit_updates or expired:
            save_pt(latest, dict(arm=arm, data_sha256=data_hash, updates=n,
                                 state=model.state_dict(), optimizer=optimizer.state_dict()))
            progress(args, "fit-" + arm, n, args.fit_updates)
            print(f"fit {arm}: {n}/{args.fit_updates} CE={loss_total:.4f}", flush=True)
        if expired:
            raise BudgetElapsed
    check_budget(args)
    valid = label_metrics(validation, model, device, args.batch_size)
    checkpoint = dict(schema=RAW_SCHEMA if raw_model(model) else COMBAT_SCHEMA, arm=arm, vocab_sha256=vocab,
                      updates=n, state={k: v.cpu() for k, v in model.state_dict().items()},
                      train_seeds=sorted(train_seeds), validation_seeds=sorted(validation_seeds))
    if raw_model(model):
        checkpoint.update(architecture=model.architecture, width=model.width, layers=model.layers)
    else:
        checkpoint.update(power_ids=powers, widths=model.widths)
    save_pt(path, checkpoint)
    result = dict(updates=n, parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_sha256=digest(path), validation=valid)
    write_json(report, result)
    return model.eval(), result


def evaluate_cohort(args, name, teacher, model):
    folder = args.out / ("eval-" + name)
    folder.mkdir(exist_ok=True)
    runs = []
    with Engines(args, "eval-" + name, args.envs) as engines:
        for offset in range(0, args.eval_count, args.envs):
            seeds = [f"{args.prefix}E{i:06X}" for i in range(offset, min(offset + args.envs, args.eval_count))]
            path = folder / f"{offset:06d}.json"
            if path.exists():
                batch = read(path)["runs"]
            else:
                check_budget(args)
                progress(args, "eval-" + name, offset, args.eval_count)
                batch, _ = rollout(engines, seeds, teacher, model, False, args.combat_stride)
                write_json(path, {"runs": batch})
            if [r["seed"] for r in batch] != seeds:
                raise ValueError("Evaluation seed mismatch")
            runs.extend(batch)
            progress(args, "eval-" + name, len(runs), args.eval_count)
            if len(runs) % 16 == 0 or len(runs) == args.eval_count:
                print(f"eval-{name}: {len(runs)}/{args.eval_count}", flush=True)
    return runs


def audited_teacher(args):
    teacher = Teacher(args)
    path = args.out / "audit.json"
    if path.exists():
        verified = read(path)
    else:
        cpu = Teacher(args, "cpu") if args.teacher_device == "cuda" else teacher
        verified = audit(args, cpu, teacher if args.teacher_device == "cuda" else None)
        write_json(path, verified)
        del cpu
    if verified["status"] != "passed":
        raise RuntimeError("Public teacher audit failed")
    return teacher


def collect_dataset(args, teacher, initial):
    powers = initial.power_ids
    train_paths, val_paths = {}, {}
    for source, policy, suffix in (("teacher", None, "T"), ("student", initial, "S")):
        train_paths[source] = collect_cohort(args, "train-" + source, args.prefix + suffix, args.collect_count, teacher, policy)
        val_paths[source] = collect_cohort(args, "validate-" + source, args.prefix + "V" + suffix,
                                          args.validation_count, teacher, policy)
    train, th, tg, ts = load_corpus(train_paths, powers)
    validation, vh, vg, vs = load_corpus(val_paths, powers)
    if ts & vs:
        raise ValueError("Training and validation seeds overlap")
    dataset = dict(train_hashes=th, val_hashes=vh, train_labels=dict(tg), validation_labels=dict(vg),
                   train_seeds=sorted(ts), validation_seeds=sorted(vs))
    dataset_path = args.out / "dataset.json"
    if dataset_path.exists() and read(dataset_path) != dataset:
        raise ValueError("Corpus changed on resume")
    write_json(dataset_path, dataset)
    data_hash = sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
    return train, validation, data_hash, ts, vs, dataset


def run(args, vocab):
    teacher = audited_teacher(args)
    initial = load_policy(args.init, vocab).to(args.student_device).eval()
    powers = initial.power_ids
    train, validation, data_hash, ts, vs, dataset = collect_dataset(args, teacher, initial)
    models, reports = {}, {}
    initial_validation = label_metrics(validation, initial, args.student_device, args.batch_size)
    for arm in ARMS:
        model, report = fit(args, arm, train, validation, powers, vocab, data_hash, ts, vs)
        models[arm], reports[arm] = model.cpu().eval(), report
    del train, validation
    evaluated = {}
    for name, model in (("teacher", None), ("initial", initial), *models.items()):
        if model is not None:
            model.to(args.student_device)
        evaluated[name] = evaluate_cohort(args, name, teacher, model)
        if model is not None:
            model.cpu()
    joined = [dict(seed=r["seed"], arms={k: runs[i] for k, runs in evaluated.items()})
              for i, r in enumerate(evaluated["initial"])]
    summaries = {k: dict(outcomes=dict(Counter(r["outcome"] for r in v)),
                         act2=sum(r["act"] >= 1 for r in v if r["outcome"] in NORMAL),
                         act3=sum(r["act"] >= 2 for r in v if r["outcome"] in NORMAL)) for k, v in evaluated.items()}
    comparisons = {}
    for a, b in (("A0", "A1"), ("A1", "A2"), ("A2", "A3"), *(("initial", arm) for arm in ARMS)):
        comparisons[f"{b}_minus_{a}"] = dict(wins=paired(joined, a, b, lambda r: r["outcome"] == "won", args.eval_count),
                                               act2=paired(joined, a, b, lambda r: r["act"] >= 1, args.eval_count),
                                               act3=paired(joined, a, b, lambda r: r["act"] >= 2, args.eval_count))
    result = dict(status="complete", audit="passed", primary_comparison="A3_minus_A2", primary_metric="whole_run_wins",
                  dataset={k: dataset[k] for k in ("train_labels", "validation_labels")}, training=reports,
                  initial_validation=initial_validation, evaluation=summaries, comparisons=comparisons)
    write_json(args.out / "summary.json", result)
    write_json(args.out / "progress.json", dict(status="complete"))
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("upstream", "game-bin", "dotnet", "teacher", "init", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--student-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--audit-count", type=int, default=4)
    parser.add_argument("--collect-count", type=int, default=128)
    parser.add_argument("--validation-count", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=256)
    parser.add_argument("--fit-updates", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--combat-stride", type=int, default=3)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--prefix", default="AR1")
    parser.add_argument("--max-hours", type=float, default=6)
    args = parser.parse_args()
    if (min(args.audit_count, args.collect_count, args.validation_count, args.eval_count, args.fit_updates,
            args.batch_size, args.combat_stride, args.envs) < 1 or args.batch_size % 2
        or not args.prefix.startswith("AR") or not args.prefix.isalnum() or not args.prefix.isupper()
        or not isfinite(args.max_hours) or args.max_hours < 0):
        parser.error("Invalid experiment budget or seed prefix")
    for name in ("upstream", "game_bin", "dotnet", "teacher", "init"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    args.engine_timeout = 45
    if digest(args.teacher) != TEACHER_SHA or digest(args.init) != INIT_SHA:
        raise ValueError("Teacher or initial checkpoint is not the frozen comparison")
    if (args.upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = [str(args.upstream / "python"), str(args.upstream / "tools")]
    torch.set_num_threads(2)
    vocab = vocabulary_hash(args.upstream / "engine/catalog/vocab.txt")
    plan = dict(schema="entity-architecture-study-v1", teacher_sha256=TEACHER_SHA, init_sha256=INIT_SHA,
                vocab_sha256=vocab, engine_sha256=digest(args.upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                code_hashes={name: digest(ROOT / name) for name in ("scripts/study_entity_architecture.py", "scripts/study_teacher_guidance.py",
                             "sts2_rl/entity_student.py", "sts2_rl/student.py", "scripts/train_alphadefect_ppo.py")},
                teacher_code_sha256={name: digest(args.upstream / name) for name in ("python/sts2rl/model.py", "python/sts2rl/features.py", "tools/ability_test.py")},
                config={k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "max_hours"})
    args.out.mkdir(parents=True, exist_ok=True)
    args.deadline = monotonic() + 3600 * args.max_hours if args.max_hours else None
    with run_lock(args.out):
        manifest = args.out / "manifest.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("Architecture experiment manifest changed")
        if not manifest.exists():
            write_json(manifest, plan)
        try:
            run(args, vocab)
        except BudgetElapsed:
            p = args.out / "progress.json"
            state = read(p) if p.exists() else {}
            state["status"] = "paused"
            write_json(p, state)
            print("Time budget reached; resume the same manifest.", flush=True)
        except BaseException:
            p = args.out / "progress.json"
            state = read(p) if p.exists() else {}
            state["status"] = "failed"
            write_json(p, state)
            raise


if __name__ == "__main__":
    main()
