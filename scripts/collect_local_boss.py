"""Audit Act 3 shops and final fights against the frozen 4096-pair evaluation."""

from argparse import ArgumentParser
from pathlib import Path

from scripts import collect_local_act3_resources as replay
from scripts.collect_local_act3_resources import arch, base, confirm, source, stable


ROOT = base.local.RUNS / "local-g2-v115-boss-v1"
VOCAB = base.local.RUNTIME / "upstream/game-v0.115.0/engine/catalog/vocab.txt"


def item(obs, candidate):
    _, ref, _, vocab, _ = obs.cand_ints[candidate]
    return int(obs.tok_ints[ref, 1]) if ref >= 0 else int(vocab)


def tokens(obs, kind, zone):
    return (obs.tok_ints[:, 0] == kind) & (obs.tok_ints[:, 2] == zone)


def boss_action(o, a):
    foes = tokens(o, 2, 2)
    pots = tokens(o, 6, 1)
    return dict(turn=int(o.tok_feats[0, 9]), hp=o.hp, energy=int(o.tok_feats[0, 6]),
                foes=o.tok_ints[foes, 1].tolist(), enemy_hp=o.tok_feats[foes, 0].tolist(),
                intent=int(o.tok_feats[foes, 8].sum()), potions=o.tok_ints[pots, 1].tolist(),
                kind=int(o.cand_ints[a, 0]), item=item(o, a),
                can_use=bool((o.cand_ints[:, 0] == 3).any()),
                can_play=bool((o.cand_ints[:, 0] == 2).any()))


class Audit:
    """Observe a frame only after the policy has chosen. Never modify engine commands."""

    def __init__(self, engines, count):
        self.engines = engines
        self.frames = {}
        self.outside = [None] * count
        self.rows = [dict(maps=[], shops=[], changes=[], fights=[], actions=[]) for _ in range(count)]

    def replace(self, i):
        self.engines.replace(i)

    def call(self, commands):
        replies = self.engines.call(commands)
        for i, (new, error) in replies.items():
            old = self.frames.get(i)
            if old is not None and old.act == 2 and not error:
                self.observe(i, old, commands[i]["action"], new)
            self.frames[i] = new
        return replies

    def observe(self, i, o, a, new):
        row = self.rows[i]
        kind = int(o.cand_ints[a, 0])
        if "boss" not in row:
            row.update(boss=int(o.header[16]), entry_gold=o.gold, entry_floor=o.floor)
        if not o.in_combat:
            self.outside[i] = o
        if kind == 15:  # MAP_MOVE
            row["maps"].append(dict(floor=o.floor, gold=o.gold, picked=item(o, a),
                                    options=[item(o, j) for j, k in enumerate(o.cand_ints[:, 0]) if k == 15]))
        if o.decision.name == "SHOP":
            row["shops"].append(dict(floor=o.floor, gold=o.gold, kind=kind, picked=item(o, a),
                                     offers=[[item(o, j), int(o.cand_feats[j, 0])]
                                             for j, k in enumerate(o.cand_ints[:, 0]) if k == 14]))
        if o.gold != new.gold or kind in (3, 4, 13, 14):
            row["changes"].append(dict(floor=o.floor, decision=o.decision.name, kind=kind,
                                       item=item(o, a), gold=o.gold, after=new.gold))
        if not o.in_combat:
            return
        room = int(o.tok_feats[0, 14])
        if not row["fights"] or row["fights"][-1]["floor"] != o.floor:
            row["fights"].append(dict(floor=o.floor, room=room, hp=o.hp, gold=o.gold,
                                      potions=int(tokens(o, 6, 1).sum())))
        if room == 3:
            if "deck" not in row:
                row["deck"] = replay.snapshot(self.outside[i])
                row["start"] = dict(hp=o.hp, max_hp=o.max_hp, gold=o.gold, floor=o.floor,
                                    boss=int(o.header[16]), cards=int(o.tok_feats[0, 12]))
            row["actions"].append(boss_action(o, a))


def schedule(plan, arm):
    pairs = []
    for name in confirm.PARTS:
        pairs.extend(replay.reference(name, plan)[arm])
    pairs.sort(key=lambda p: p[0]["decisions"])
    for offset in range(0, len(pairs), confirm.WIDTH):
        yield f"{offset:06d}.json", pairs[offset:offset+confirm.WIDTH]


def manifest(plan, arm):
    return dict(arm=arm, plan=plan, reference=replay.REFERENCE, collector=arch.digest(Path(__file__)),
                observer=arch.digest(Path(replay.__file__)), vocab=arch.digest(VOCAB))


def validate(rows, block):
    for row, (r, t) in zip(rows, block, strict=True):
        if row["run"] != r or row["trajectory"] != t["trajectory"] or "boss" not in row:
            raise ValueError(f"Changed game {r['seed']}")


def collect(arm):
    args, g2, specialist, plan = confirm.prepare()
    args.out = ROOT / arm
    with source.running(args.out):
        base.bind(args.out, manifest(plan, arm))
        pending, hashes, done = [], {}, 0
        for key, block in schedule(plan, arm):
            path = args.out / key
            if path.exists():
                validate(arch.read(path), block)
                hashes[key] = arch.digest(path)
                done += len(block)
            else:
                pending.append((key, block))
        total = done + sum(len(block) for _, block in pending)
        if pending:
            arch.progress(args, arm, done, total)
            with arch.Engines(args, "audit", confirm.WIDTH) as engines:
                for key, block in pending:
                    observer = Audit(engines, len(block))
                    seeds = [r["seed"] for r, _ in block]
                    batch, _ = stable.play(observer, seeds, g2, specialist if arm == "Combat" else None,
                                           capture=arm == "G2")
                    if list(zip(batch["runs"], batch["traces"], strict=True)) != block:
                        raise ValueError(f"Replay divergence in {arm}/{key}")
                    rows = [dict(state, run=r, trajectory=t["trajectory"])
                            for state, (r, t) in zip(observer.rows, block, strict=True)]
                    validate(rows, block)
                    arch.write_json(args.out / key, rows)
                    hashes[key] = arch.digest(args.out / key)
                    done += len(block)
                    arch.progress(args, arm, done, total)
                    print(arm, done, "/", total, flush=True)
        summary = dict(status="complete", hashes=hashes)
        dest = args.out / "summary.json"
        if dest.exists() and arch.read(dest) != summary:
            raise ValueError("Changed archive")
        arch.write_json(dest, summary)
        arch.write_json(args.out / "progress.json", dict(status="complete", completed=done, planned=total))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=confirm.ARMS, required=True)
    collect(parser.parse_args().arm)
