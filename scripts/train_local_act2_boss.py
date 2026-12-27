"""Train one shared Act 2 boss policy from a fresh copy of the frozen G2 network."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import collect_local_act2_boss as data
from scripts import collect_local_boss_distill as original
from scripts.collect_local_act2_boss import CFG, ROOT, WIDTH, arch, base, combat, source
from scripts.study_entity_followup import canonical_hash, load_entity


OUT = ROOT / "training"
MODEL = OUT / "Act2Boss.pt"


def verified_batches(part, plan):
    folder = ROOT / part
    if arch.read(folder / "manifest.json") != dict(plan, part=part):
        raise ValueError("Collection plan changed")
    meta = arch.read(folder / "summary.json")
    audit = folder / "audit.json"
    if meta["audit"] != arch.digest(audit) or arch.read(audit)["status"] != "passed":
        raise ValueError("Missing teacher audit")
    seeds = data.PARTS[part]
    counts = Counter()
    files = [f"{j:06d}.pt" for j in range(0, len(seeds), WIDTH)]
    if meta["status"] != "complete" or set(meta["hashes"]) != set(files):
        raise ValueError("Incomplete collection")
    for n, key in enumerate(files):
        path = folder / key
        if meta["hashes"][key] != arch.digest(path):
            raise ValueError(f"Changed shard {path}")
        block = seeds[n*WIDTH:(n+1)*WIDTH]
        blob = original.read_batch(path, block, False)
        data.validate(blob, block)
        counts.update(m["source"] for m in blob["corpus"]["meta"])
        yield blob
    if counts != meta["labels"]:
        raise ValueError("Changed label counts")


def unpack(blob):
    b = blob["corpus"]
    targets = b["targets"]
    to, co = b["tok_offsets"].tolist(), b["cand_offsets"].tolist()
    n = len(b["meta"])
    if (b["schema"] != "public-corpus-shard-v1" or len(b["headers"]) != n
            or len(to) != n+1 or len(co) != n+1 or to[0] or co[0]
            or to[-1] != len(b["tok_ints"]) or to[-1] != len(b["tok_feats"])
            or co[-1] != len(b["cand_ints"]) or co[-1] != len(b["cand_feats"]) or co[-1] != len(targets)
            or torch.isin(b["tok_ints"][:, 0], torch.tensor([17, 20])).any()
            or not torch.isfinite(targets).all() or (targets < 0).any()):
        raise ValueError("Invalid public corpus")
    encounters = {r["run"]["seed"]: r["entries"][1]["encounter"] for r in blob["teacher"]
                  if r["matched"] and r["run"]["outcome"] in arch.NORMAL}

    actions = {r["run"]["seed"]: iter([r["tape"][j] for j in r["teacher_steps"]]) for r in blob["teacher"]}
    for i, m in enumerate(b["meta"]):
        t, c = slice(to[i], to[i+1]), slice(co[i], co[i+1])
        pos = arch.PublicPosition(b["headers"][i], b["tok_ints"][t], b["tok_feats"][t],
                                  b["cand_ints"][c], b["cand_feats"][c])
        p, h = targets[c], pos.header
        if (m["source"] not in ("teacher", "G2") or encounters.get(m["seed"]) != original.handoff.vocab()[m["boss"]]
                or (m["source"] == "teacher" and next(actions[m["seed"]], None) != int(p.argmax()))
                or int(h[0]) != 28 or int(h[6]) != 1 or int(h[11]) != 1 or int(h[16]) != m["boss"]
                or len(pos.tok_ints) != int(h[2]) or int(pos.tok_feats[0, 14]) != 3
                or len(p) != int(h[3]) or len(p) < 2 or abs(float(p.sum())-1) > 1e-6):
            raise ValueError("Label outside the expected public boss fight")
        yield m["seed"], arch.Example(None, pos, p, m["source"], 1, True)


def dataset(plan):
    train, valid = [], []
    train_ids, valid_ids = set(data.TRAIN), set(data.VALID)
    stats = {k: dict(g2=Counter(), teacher=Counter(), bosses=Counter(), labels=Counter())
             for k in ("train", "validation")}
    for part in data.PARTS:
        for blob in verified_batches(part, plan):
            for name, field in (("g2", "rows"), ("teacher", "teacher")):
                for row in blob[field]:
                    seed = row["run"]["seed"]
                    group = stats["train" if seed in train_ids else "validation"]
                    group[name][row["run"]["outcome"]] += 1
                    if name == "teacher" and row["matched"] and row["run"]["outcome"] in arch.NORMAL:
                        group["bosses"][row["entries"][1]["encounter"]] += 1
            for seed, example in unpack(blob):
                if seed not in train_ids and seed not in valid_ids:
                    raise ValueError("Unexpected seed")
                (train if seed in train_ids else valid).append(example)
                stats["train" if seed in train_ids else "validation"]["labels"][example.source] += 1
    if any(set(group["bosses"]) != data.BOSSES for group in stats.values()):
        raise ValueError("Missing boss coverage")
    return train, valid, stats


def training_plan(plan):
    return dict(plan, trainer=arch.digest(Path(__file__)), archives={
        part: arch.digest(ROOT / part / "summary.json") for part in ("data0", "data1")})


def load(plan):
    report = arch.read(OUT / "summary.json")
    recipe = training_plan(plan)
    if arch.read(OUT / "manifest.json") != recipe or report["status"] != "complete":
        raise ValueError("Unverified training run")
    model, ck = load_entity(MODEL, "Act2Boss", plan["vocab"], report["checkpoint_sha256"])
    if (ck["plan_sha256"] != canonical_hash(recipe) or ck["init_sha256"] != base.G2_SHA
            or ck["scope"] != plan["scope"] or ck["teacher_sha256"] != arch.TEACHER_SHA or ck["updates"] != CFG["updates"]
            or not set(data.TRAIN) <= set(ck["train_seeds"]) or not set(data.VALID) <= set(ck["validation_seeds"])
            or set(data.TEST).intersection(ck["train_seeds"] + ck["validation_seeds"])
            or not all(torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Invalid Act 2 boss checkpoint")
    return model.requires_grad_(False).eval(), report


def fit(args, g2, ck, recipe, train, valid):
    device = args.student_device
    torch.manual_seed(CFG["rng"])
    model = deepcopy(g2).requires_grad_(True).train()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
    pools = [[i for i, s in enumerate(train) if s.source == name] for name in ("G2", "teacher")]
    if not all(pools) or not valid:
        raise ValueError("Missing trajectory source")
    latest = OUT / "latest.pt"
    start = 0
    if latest.exists():
        old = torch.load(latest, map_location="cpu", weights_only=True)
        if old["plan"] != recipe:
            raise ValueError("Training schedule changed")
        model.load_state_dict(old["state"])
        opt.load_state_dict(old["optimizer"])
        start = old["updates"]
    arch.progress(args, "distill", start, CFG["updates"])
    for step in range(start, CFG["updates"]):
        rng = np.random.default_rng(CFG["rng"] + step)
        examples = [train[i] for pool in pools for i in rng.choice(pool, CFG["batch"]//2)]
        examples.sort(key=lambda s: len(s.public.tok_ints))
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for group in arch.microbatches(examples, model, max_items=32):
            inputs, targets = arch.labeled_batch(group, model, device)
            logp = F.log_softmax(model(*inputs), -1).masked_fill(~inputs[-1], 0)
            part = -(targets * logp).sum() / len(examples)
            part.backward()
            loss += part.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"], error_if_nonfinite=True)
        opt.step()
        n = step+1
        if not n % 128 or n == CFG["updates"]:
            combat.storage.save(latest, dict(plan=recipe, state=model.state_dict(), optimizer=opt.state_dict(), updates=n))
            arch.progress(args, "distill", n, CFG["updates"])
            print(f"distill {n}/{CFG['updates']} CE={loss.item():.4f}", flush=True)
    if (not all(torch.isfinite(p).all() for p in model.parameters())
            or all(torch.equal(p, q) for p, q in zip(model.parameters(), g2.parameters(), strict=True))):
        raise ValueError("Invalid student parameters")
    scores = {k: arch.label_metrics(valid, m, device, 64) for k, m in (("G2", g2), ("Act2Boss", model))}
    combat.storage.save(MODEL, dict(schema=arch.RAW_SCHEMA, architecture="attention", width=64, layers=2,
                        arm="Act2Boss", vocab_sha256=recipe["vocab"], init_sha256=base.G2_SHA, scope=recipe["scope"],
                        teacher_sha256=arch.TEACHER_SHA, plan_sha256=canonical_hash(recipe), updates=CFG["updates"],
                        train_seeds=sorted(set(ck["train_seeds"] + data.TRAIN)),
                        validation_seeds=sorted(set(ck["validation_seeds"] + data.VALID)),
                        state={k: v.cpu() for k, v in model.state_dict().items()}))
    return scores


def main():
    args, g2, _, plan = data.prepare()
    ck = torch.load(base.G2, map_location="cpu", weights_only=True)
    args.out = OUT
    with source.running(OUT):
        recipe = training_plan(plan)
        base.bind(OUT, recipe)
        if not (OUT / "summary.json").exists():
            arch.progress(args, "load", 0, CFG["updates"])
            train, valid, stats = dataset(plan)
            print(stats, flush=True)
            scores = fit(args, g2, ck, recipe, train, valid)
            arch.write_json(OUT / "summary.json", dict(status="complete", dataset=stats, validation=scores,
                                                       checkpoint_sha256=arch.digest(MODEL)))
        _, report = load(plan)
        arch.write_json(OUT / "progress.json", dict(status="complete", completed=CFG["updates"], planned=CFG["updates"]))
        print(report["validation"])


if __name__ == "__main__":
    main()
