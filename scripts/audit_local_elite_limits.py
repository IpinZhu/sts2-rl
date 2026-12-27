"""Inspect public action sequences of decision-limit cases, without rescoring them."""

from argparse import ArgumentParser
from collections import Counter

from scripts.collect_local_elite import ROOT, WIDTH, arch, data
from scripts.eval_local_elite import ARMS, SCHEDULE, partitions, prepare


def replay(engines, game):
    from sts2env.protocol import ActionKind, TokenKind, Zone

    seed = game["run"]["seed"]
    tape = game["tape"]
    targets = {e["step"]: e["digest"] for e in game["elite"]}
    vocab = data.handoff.vocab()
    command = arch.request(seed)
    history = []
    for i, idx in enumerate(tape):
        o, error = engines.call({0: command})[0]
        if error:
            raise ValueError(error)
        arch.check_visible(o)
        if i in targets and targets[i] != data.handoff.digest_frame(o):
            raise ValueError("Public frame mismatch")
        if not 0 <= idx < o.num_actions:
            raise ValueError("Illegal recorded choice")
        kind, ref = map(int, o.cand_ints[idx, :2])
        tag = ActionKind(kind).name
        if ref >= 0:
            tag += " " + vocab[int(o.tok_ints[ref, 1])]
        enemy = (o.tok_ints[:, 0] == TokenKind.CREATURE) & (o.tok_ints[:, 2] == Zone.ENEMY)
        history.append(dict(step=i, floor=int(o.floor), turn=int(o.tok_feats[0, 9]), hp=int(o.hp),
                            foes=[(vocab[int(t[1])], int(f[0])) for t, f in zip(o.tok_ints[enemy], o.tok_feats[enemy])],
                            choice=tag, options=int(o.num_actions), elite=i in targets))
        command = dict(op="step", action=idx)
    last, error = engines.call({0: command})[0]
    if arch.outcome(last, error, len(tape), 6000)[0] != "truncated":
        raise ValueError("Limit not reproduced")
    tail = history[-1000:]
    start = len(history)-1
    while start and history[start-1]["choice"] == tail[-1]["choice"]:
        start -= 1
    return dict(seed=seed, first=tail[0], last=tail[-1], last_1000=dict(Counter(t["choice"] for t in tail)),
                hp_range=[min(t["hp"] for t in tail), max(t["hp"] for t in tail)],
                repeated=len(history)-start, repeated_from=history[start], final_frames=tail[-8:])


def main(phase):
    args, _, _, plan = prepare(phase)
    root = ROOT/phase
    report = arch.read(root/"summary.json")
    if report["plan"] != plan:
        raise ValueError("Unexpected trial plan")
    args.out = root/"limits"
    cases = []
    with arch.Engines(args, "replay", 1) as engines:
        for r in report["excluded"]:
            for k in ARMS:
                if r[k] != "truncated":
                    continue
                part, index = next((p, s.index(r["seed"])) for p, s in partitions(phase).items() if r["seed"] in s)
                path = root/part/f"{index-index%WIDTH:06d}.json"
                if (report["archives"][part] != arch.digest(path.parent/"summary.json") or
                        arch.read(path.parent/"summary.json")["hashes"][path.name] != arch.digest(path)):
                    raise ValueError("Changed reference archive")
                item = arch.read(path)[k][index%WIDTH]
                if item["run"]["seed"] != r["seed"]:
                    raise ValueError("Unexpected seed")
                case = dict(arm=k, **replay(engines, item))
                cases.append(case)
                print(case["seed"], case["last_1000"], case["repeated"], case["last"])
    arch.write_json(args.out/"summary.json", dict(source=arch.digest(root/"summary.json"), cases=cases))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SCHEDULE, default="confirm")
    main(parser.parse_args().phase)
