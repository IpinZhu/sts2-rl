"""Distill legal-action probabilities, holding out complete game seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sts2_rl.student import (
    COMBAT_SCHEMA, DEFAULT_WIDTHS, SCHEMA, Demonstrations, StudentPolicy, collate, load_policy, read_action_labels,
    read_demonstrations, vocabulary_hash, vocabulary_power_ids,
)


def run_epoch(
    model: StudentPolicy, dataset: Demonstrations, batch_size: int, device: torch.device, optimizer=None,
) -> dict[str, float | int]:
    training = optimizer is not None
    model.train(training)
    count = len(dataset.positions)
    order = torch.randperm(count) if training else torch.arange(count)
    loss_sum, right, multi_right, multi_count, uniform_sum = 0.0, 0, 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for indices in order.split(batch_size):
            ids = indices.tolist()
            batch = tuple(tensor.to(device) for tensor in collate([dataset.positions[i] for i in ids]))
            legal = batch[-1]
            target = pad_sequence([dataset.targets[i] for i in ids], batch_first=True).to(device)
            logits = model(*batch)
            log_prob = F.log_softmax(logits, dim=-1).masked_fill(~legal, 0)
            loss = -(target * log_prob).sum(dim=-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite distillation loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            candidate_count = legal.sum(dim=-1)
            multi = candidate_count > 1
            matches = logits.argmax(dim=-1) == dataset.actions[indices].to(device)
            loss_sum += float(loss.detach()) * len(ids)
            right += int(matches.sum())
            multi_right += int((matches & multi).sum())
            multi_count += int(multi.sum())
            uniform_sum += float(candidate_count.float().log().sum())
    return {
        "cross_entropy": loss_sum / count, "uniform_cross_entropy": uniform_sum / count,
        "top1": right / count, "multi_choice_top1": multi_right / max(1, multi_count),
        "decisions": count, "multi_choice_decisions": multi_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--combat-features", action="store_true", help="Include visible intent and power features")
    parser.add_argument("--widths", nargs=3, type=int, metavar=("CONTEXT", "STATE", "CANDIDATE"),
                        help="MLP widths for the context hidden layer, state, and candidate hidden layer")
    parser.add_argument("--init", type=Path, help="Warm start from a student checkpoint")
    parser.add_argument("--extra-labels", type=Path, help="Add sparse teacher labels to the training split")
    parser.add_argument("--extra-repeat", type=int, default=1, help="Include each additional label this many times per epoch")
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=114)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.extra_repeat) <= 0 or args.out.exists():
        parser.error("Use positive training limits and a new checkpoint path")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if args.extra_repeat != 1 and not args.extra_labels:
        parser.error("--extra-repeat requires --extra-labels")
    if args.widths and min(args.widths) < 1:
        parser.error("--widths requires three positive sizes")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a CUDA or ROCm device")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    vocab_hash = vocabulary_hash(args.vocab)
    power_ids = vocabulary_power_ids(args.vocab) if args.combat_features else ()
    if args.init:
        model = load_policy(args.init, vocab_hash)
        if power_ids and power_ids != model.power_ids:
            parser.error("Initial checkpoint does not use the requested combat features")
        if args.widths and tuple(args.widths) != model.widths:
            parser.error("--widths must match the initial checkpoint")
        power_ids = model.power_ids
    else:
        model = StudentPolicy(power_ids, widths=tuple(args.widths) if args.widths else DEFAULT_WIDTHS)
    train = read_demonstrations(args.train, vocab_hash, power_ids)
    validation = read_demonstrations(args.validation, vocab_hash, power_ids)
    if train.seeds & validation.seeds:
        parser.error("Training and validation must use disjoint game seeds")
    provenance = {"learning_rate": args.learning_rate}
    if args.init:
        provenance["init_sha256"] = hashlib.sha256(args.init.read_bytes()).hexdigest()
    if args.extra_labels:
        extra = read_action_labels(args.extra_labels, vocab_hash, power_ids)
        if extra.seeds & (train.seeds | validation.seeds):
            parser.error("Additional labels must use separate game seeds")
        train.positions.extend(extra.positions * args.extra_repeat)
        train.targets.extend(extra.targets * args.extra_repeat)
        train.actions = torch.cat((train.actions, extra.actions.repeat(args.extra_repeat)))
        train.seeds.update(extra.seeds)
        provenance.update(extra_label_sha256=hashlib.sha256(args.extra_labels.read_bytes()).hexdigest(),
                          extra_label_count=len(extra.positions), extra_repeat=args.extra_repeat)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best = math.inf
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    history = []
    for epoch in range(1, args.epochs + 1):
        trained = run_epoch(model, train, args.batch_size, device, optimizer)
        verified = run_epoch(model, validation, args.batch_size, device)
        record = {"epoch": epoch, "train": trained, "validation": verified}
        history.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
        if verified["cross_entropy"] < best:
            best = verified["cross_entropy"]
            torch.save({
                "schema": COMBAT_SCHEMA if power_ids else SCHEMA,
                "vocab_sha256": vocab_hash, "training_device": args.device, "power_ids": power_ids,
                "widths": model.widths,
                "state": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
                "train_seeds": sorted(train.seeds), "validation_seeds": sorted(validation.seeds),
                "selection": record,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                **provenance,
            }, temporary)
    temporary.rename(args.out)
    args.out.with_suffix(".metrics.jsonl").write_text(
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in history),
        encoding="utf-8", newline="\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
