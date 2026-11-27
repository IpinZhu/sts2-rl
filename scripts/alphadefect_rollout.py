"""Run a frozen AlphaDefect teacher or our student on the same headless protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def potion_choice_under_attack(row: dict) -> bool:
    """Find Act 1 decisions with an unblocked attack where potion use and ending the turn are legal."""
    if row["g"][0] != 0 or row["kind"] != "COMBAT" or not {1, 3}.issubset(c[0] for c in row["c"]):
        return False
    incoming = sum(enemy["it"][0] * enemy["it"][1] for enemy in row["en"] if enemy["al"])
    return incoming > row["pl"]["b"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="AlphaDefect game-v0.114.0 directory")
    parser.add_argument("--game-bin", type=Path, required=True, help="Isolated game DLLs and res directory")
    parser.add_argument("--dotnet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Teacher inference device")
    parser.add_argument("--max-decisions", type=int, default=3_000)
    parser.add_argument("--time-cap", type=float, default=240)
    parser.add_argument("--first-act-only", action="store_true", help="Stop on entering Act 2")
    parser.add_argument("--annotate-potions", type=Path, metavar="TEACHER", help="Label student potion decisions")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--teacher", type=Path)
    policy.add_argument("--student", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Z0-9]+", args.seed) or min(args.threads, args.max_decisions, args.time_cap) <= 0:
        parser.error("Use an uppercase alphanumeric seed and positive limits")
    if args.annotate_potions and not args.student:
        parser.error("--annotate-potions requires --student")
    if args.device == "cuda" and (not (args.teacher or args.annotate_potions) or not torch.cuda.is_available()):
        parser.error("--device cuda requires a teacher checkpoint and a CUDA or ROCm device")

    checkpoint = (args.teacher or args.student).resolve(strict=True)
    upstream = args.upstream.resolve(strict=True)
    game_bin = args.game_bin.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    decisions = args.out / f"{args.seed}.jsonl"
    temporary = decisions.with_suffix(".jsonl.partial")
    result_path = args.out / f"{args.seed}.result.jsonl"
    if any(path.exists() for path in (decisions, temporary, result_path)):
        parser.error(f"Output already exists for {args.seed} in {args.out}")

    os.environ["STS2_GAME_DIR"] = str(game_bin)
    os.environ["ALPHADEFECT_USER_DIR"] = str((args.out / ".user" / args.seed).resolve())
    os.environ["ALPHADEFECT_DOTNET"] = str(args.dotnet.resolve(strict=True))
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(args.threads)
    vocab = upstream / "engine/catalog/vocab.txt"
    vocab_bytes = vocab.read_bytes()
    vocab_hash = hashlib.sha256(vocab_bytes).hexdigest()
    version = (upstream / "engine/game_version.txt").read_text(encoding="utf-8").strip()
    if version != "v0.114.0":
        parser.error(f"Expected v0.114.0, found {version}")
    sys.path[:0] = [str(upstream / "python"), str(upstream / "tools")]
    from sts2env.env import Sts2Env
    from sts2env.protocol import TokenKind, parse
    from sts2rl.replay import describe

    teacher_path = args.teacher or args.annotate_potions
    if teacher_path:
        from ability_test import load_net
        from sts2rl.actor import MODE_RUN
        from sts2rl.features import Ragged, collate_ragged

        teacher, _ = load_net(str(teacher_path.resolve(strict=True)))
        teacher.to(args.device)

        def teacher_probabilities(obs):
            batch = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN])))
            prepared = monotonic()
            logits, _ = teacher(batch.to(args.device))
            probabilities = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()[:obs.num_actions]
            inferred = monotonic()
            if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-6):
                raise RuntimeError("Invalid teacher probability distribution")
            return probabilities, prepared, inferred

    if args.student:
        from sts2_rl.student import load_policy

        student = load_policy(checkpoint, vocab_hash)

    req = dict(
        op="reset", mode="run", character="IRONCLAD", ascension=0, seed=args.seed,
        obs_format=28, privileged=False, oracle=False, future_content=False, route_summary=True,
    )
    result = dict(
        seed=args.seed, character="IRONCLAD", ascension=0, game_version=version, observation_format=28,
        vocab_sha256=vocab_hash, policy="teacher" if args.teacher else "student",
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        device=args.device, outcome="failed", decisions=0,
    )
    if args.annotate_potions:
        result.update(annotator_sha256=hashlib.sha256(args.annotate_potions.read_bytes()).hexdigest(), annotations=0)
    timing = dict(prepare=0.0, inference=0.0, game_step=0.0, record=0.0)
    started = monotonic()
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream, torch.inference_mode(), (
            args.out / f"{args.seed}-engine.txt"
        ).open("wb") as engine_log, Sts2Env(engine="csharp", log=engine_log) as env:
            env._proc.send(req)
            obs = parse(env._proc.recv())
            started = monotonic()
            while not obs.done and not obs.stuck:
                step_started = monotonic()
                if result["decisions"] >= args.max_decisions or monotonic() - started >= args.time_cap:
                    result.update(outcome="truncated", reason="decision/time cap")
                    break
                if args.first_act_only and obs.act > 0:
                    result.update(outcome="truncated", reason="completed first act")
                    break
                if obs.num_actions <= 0:
                    raise RuntimeError("A live observation has no legal actions")
                if np.any(obs.tok_priv) or np.isin(
                    obs.tok_ints[:, 0], (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE)
                ).any():
                    raise RuntimeError("Unexpected privileged observation")
                if args.teacher:
                    probabilities, prepared, inferred = teacher_probabilities(obs)
                    action = int(probabilities.argmax())
                    row = describe(obs, action, probabilities)
                    row["teacher_probs"] = probabilities.tolist()
                else:
                    row = describe(obs, 0, np.zeros(obs.num_actions))
                    row.pop("pr", None)
                    row.pop("teacher_probs", None)
                    prepared = monotonic()
                    action = student.choose(row)
                    inferred = monotonic()
                    row["a"] = action
                if len(row["c"]) != obs.num_actions or not 0 <= action < obs.num_actions:
                    raise RuntimeError("Chosen action disagrees with the engine candidate list")
                row.update(decision_index=result["decisions"], kind=obs.decision.name)
                timing["inference"] += inferred - prepared
                if args.annotate_potions and potion_choice_under_attack(row):
                    probabilities, label_prepared, label_inferred = teacher_probabilities(obs)
                    row.update(teacher_action=int(probabilities.argmax()), teacher_probs=probabilities.tolist())
                    timing["prepare"] += label_prepared - inferred
                    timing["inference"] += label_inferred - label_prepared
                    inferred = label_inferred
                    result["annotations"] += 1
                game_started = monotonic()
                next_obs = env.step(action)
                game_finished = monotonic()
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                timing["prepare"] += prepared - step_started
                timing["game_step"] += game_finished - game_started
                timing["record"] += game_started - inferred + monotonic() - game_finished
                result["decisions"] += 1
                result["last_decision_hp"] = int(obs.hp)
                obs = next_obs
            if obs.stuck:
                result.update(outcome="truncated", reason="engine stuck")
            elif obs.done:
                if obs.victory:
                    result["outcome"] = "won"
                elif obs.hp == 0:
                    result["outcome"] = "lost"
                else:
                    result["reason"] = "unexpected non-victory terminal frame"
            result.update(act=int(obs.act), floor=int(obs.floor), terminal_hp_raw=int(obs.hp))
        temporary.rename(decisions)
    except Exception as error:
        result["reason"] = str(error)
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
    result["elapsed_seconds"] = round(monotonic() - started, 3)
    result["timing_seconds"] = {stage: round(seconds, 3) for stage, seconds in timing.items()}
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))
    return int(result["outcome"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
