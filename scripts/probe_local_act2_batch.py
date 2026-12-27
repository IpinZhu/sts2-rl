"""Check whether copies of one public position have the same greedy candidate index."""

from collections import Counter

import torch

from scripts import eval_local_act2_split as split


@torch.inference_mode()
def measure(g2, position, candidates, batch_size, repeats):
    inputs = split.arch.to_batch([position] * batch_size, g2, next(g2.parameters()).device)
    if not all(torch.equal(v, v[:1].expand_as(v)) for v in inputs):
        raise ValueError("Replicated inputs changed")
    logits = torch.cat([g2(*inputs) for _ in range(repeats)]).cpu()
    values = logits[:, candidates]
    spread = values.max(1).values - values.min(1).values
    return dict(batch=batch_size, top_counts=dict(Counter(logits.argmax(1).tolist())),
                candidate_ids=candidates, maximum_spread=float(spread.max()),
                max_variation=float((logits.max(0).values - logits.min(0).values).max()),
                first_scores=values[0].tolist())


def main():
    args, (g2, _), plan = split.prepare()
    args.out = split.ROOT / "diagnostics"
    args.out.mkdir(exist_ok=True)
    # Replicate a snapshot before any second-act intervention. Nothing here is
    # passed back into the main evaluator or used to change the policy.
    seed, step, repeats = "LGDE0001C9", 6, 16
    with torch.inference_mode(), split.arch.run_lock(args.out), split.arch.Engines(args, "identical", 1) as engines:
        obs, error = engines.call({0: split.arch.request(seed)})[0]
        for i in range(step+1):
            if error or obs.done or obs.stuck:
                raise RuntimeError("Could not reproduce test frame")
            split.arch.check_visible(obs)
            pos = split.arch.public_position(obs)
            if i == step:
                break
            inputs = split.arch.to_batch([pos], g2, args.student_device)
            action = int(g2(*inputs).argmax(-1).item())
            obs, error = engines.call({0: dict(op="step", action=action)})[0]
        candidates = [i for i, c in enumerate(obs.cand_ints) if c[0] == 2 and c[2] == 8 and c[1] >= 0
                      and obs.tok_ints[c[1], 1] == 536]
        if len(candidates) != 3:
            raise ValueError("Expected three Strike candidates against the same target")
        results = [measure(g2, pos, candidates, n, repeats) for n in (1, 8, 16, 32)]
        report = dict(seed=seed, step=step, weights=plan["g2_sha256"], repeats=repeats,
                      inputs="cloned public position", results=results)
        print(report)
        split.arch.write_json(args.out / "identical-input-recheck.json", report)


if __name__ == "__main__":
    main()
