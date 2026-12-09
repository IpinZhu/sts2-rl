"""Measure fit to existing teacher labels without generating new training data."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sts2_rl.student import collate, encode, load_policy, vocabulary_hash


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def candidate_aliases(position, target):
    """Rows with the same actual scoring input must receive the same logit."""
    groups = defaultdict(list)
    for i, (ids, features) in enumerate(zip(position.candidates.tolist(), position.features.tolist(), strict=True)):
        groups[(tuple(ids), tuple(features))].append(i)
    best = int(target.argmax())
    tied = any(len(indices) > 1 for indices in groups.values())
    best_alias = next(indices for indices in groups.values() if best in indices)
    # Minimum extra KL imposed by uniform probability inside every alias group.
    extra_kl = 0.0
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        mass = target[indices].sum().item()
        if mass:
            p = target[indices]
            positive = p > 0
            extra_kl += float((p[positive] * (p[positive] / (mass / len(indices))).log()).sum())
    return dict(any_alias=int(tied), top1_alias=int(len(best_alias) > 1),
                teacher_top1_unreachable_by_first_tie=int(best != best_alias[0]), alias_kl=extra_kl)


@torch.inference_mode()
def measure(samples, models, device, stats, aliases):
    keys, positions, targets = zip(*samples, strict=True)
    batch = tuple(t.to(device) for t in collate(list(positions)))
    legal = batch[-1]
    target = pad_sequence(targets, batch_first=True).to(device)
    entropy = -(target * target.clamp_min(1e-30).log()).sum(dim=-1)
    teacher_action = target.argmax(dim=-1)
    for i, key in enumerate(keys):
        alias = candidate_aliases(positions[i], targets[i])
        for name, v in alias.items():
            aliases[key][name] += v
        aliases[key]["samples"] += 1
        aliases[key]["teacher_entropy"] += entropy[i].item()
        aliases[key]["teacher_max_probability"] += target[i].max().item()
    for name, model in models.items():
        logits = model(*batch)
        logp = F.log_softmax(logits, dim=-1).masked_fill(~legal, 0)
        ce = -(target * logp).sum(dim=-1)
        predicted = logits.argmax(dim=-1)
        metrics = torch.stack((ce, ce - entropy, (predicted == teacher_action).float(),
                               target.gather(1, predicted[:, None]).squeeze(1)), dim=1).cpu().tolist()
        for key, values in zip(keys, metrics, strict=True):
            bucket = stats[name][key]
            bucket["samples"] += 1
            for metric, value in zip(("ce", "teacher_kl", "top1", "teacher_probability_of_pick"), values, strict=True):
                bucket[metric] += value


def mean_stats(bucket):
    return {"samples": bucket["samples"], **{k: v / bucket["samples"] for k, v in bucket.items() if k != "samples"}}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "init", "vocab", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Expected positive batch size")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    manifest = read(args.run / "manifest.json")
    report = read(args.run / "summary.json")
    vocab = vocabulary_hash(args.vocab)
    if (manifest.get("schema") != "teacher-guidance-v1" or manifest["vocab_sha256"] != vocab
        or manifest["init_sha256"] != digest(args.init) or report.get("status") != "complete"):
        raise ValueError("Guidance experiment is incomplete or initial checkpoint/vocabulary differ")
    paths = {"initial": args.init, **{name: args.run / f"{name}.pt" for name in ("T0", "T0-long", "T1")}}
    for name, path in paths.items():
        if name != "initial" and digest(path) != read(args.run / f"{name}-fit.json")["checkpoint_sha256"]:
            raise ValueError(f"Fitted checkpoint hash differs: {name}")
    models = {name: load_policy(path, vocab).to(device).eval() for name, path in paths.items()}
    aliases = defaultdict(Counter)
    stats = {name: defaultdict(Counter) for name in paths}
    for source, phase in (("teacher", "teacher-train"), ("student", "dagger-train")):
        seeds, pending = set(), []
        for path in sorted((args.run / phase).glob("*.json")):
            for row in read(path)["rows"]:
                if row["seed"] in seeds or row["result"]["seed"] != row["seed"]:
                    raise ValueError(f"Invalid cohort: {path}")
                seeds.add(row["seed"])
                for s in row["samples"]:
                    key = f"{source}/act{s['act']+1}-{'combat' if s['combat'] else 'strategy'}"
                    position = encode(s, models["initial"].power_ids)
                    target = torch.tensor(s["teacher_probs"], dtype=torch.float32)
                    pending.append((key, position, target))
                    if len(pending) == args.batch_size:
                        measure(pending, models, device, stats, aliases)
                        pending.clear()
            if len(seeds) % 32 == 0:
                print(f"{phase} {len(seeds)} seeds", flush=True)
        if pending:
            measure(pending, models, device, stats, aliases)
        if len(seeds) != manifest["config"]["collect_count"]:
            raise ValueError(f"Missing source seeds: {phase}")
    result = dict(status="complete", source="training-state fit only; not independent generalization",
                  checkpoints={name: digest(path) for name, path in paths.items()},
                  aliases={key: mean_stats(value) for key, value in aliases.items()},
                  metrics={name: {key: mean_stats(value) for key, value in buckets.items()}
                           for name, buckets in stats.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.out)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
