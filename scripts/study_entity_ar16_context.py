"""Probe an early AR15 block with its original engine history and compare public actions."""

from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import monotonic
from unittest.mock import patch


EXACT_SHA = "edacca4cc07f86e3c1b33fbf0c9272b2e1f5d09f4af978f9f53cf055edbacb17"
TERMINAL = ("seed", "outcome", "act", "floor", "decisions")
PREFIX_LIMIT = 128
PRIOR = (
    "source", "dagger-source", "replication-source", "ar5-source", "ar6-source", "ar7-dagger",
    "ar7-ppo", "ar8-confirm", "ar8-diagnose", "low-source", "high-source", "ar9-compare",
    "ar10-source", "corpus-source", "ppo-source", "replay-source", "hybrid-source", "ar11-compare",
    "ar12-source", "fixed-source", "project-source", "ar13-compare", "ar14-source",
    "fixed15-source", "balance15-source", "ar15-compare", "ar16-source", "exact-source",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_exact(root):
    path = root.parent / f"driver-{EXACT_SHA}.py"
    if digest(path) != EXACT_SHA:
        raise ValueError("Archived AR16 exact driver differs")
    spec = importlib.util.spec_from_file_location("_frozen_ar16_exact", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def select_probe(root, seeds, joined):
    previous_offsets = []
    fallback = None
    for file in sorted((root / "exact-G2").glob("[0-9]*.json")):
        offset = int(file.stem)
        if offset >= PREFIX_LIMIT:
            break
        block = read(file)
        expected = seeds[offset:offset+4]
        if offset % 4 or [row["seed"] for row in block["batch"]["runs"]] != expected:
            raise ValueError("Original exact-replay seed block differs")
        previous_offsets.append(offset)
        for seed, record in block["records"].items():
            if seed not in expected:
                raise ValueError("Previous trace seed is outside its block")
            if any(record["archived"][key] != joined[seed]["G2"].get(key) for key in TERMINAL):
                raise ValueError("Previous exact replay conflicts with AR15 archive")
        mismatches = [seed for seed, row in block["records"].items() if not row["reproduced"]]
        if mismatches:
            return dict(offset=offset, seed=sorted(mismatches)[0],
                        selection="earliest_terminal_mismatch", sparse_offsets=previous_offsets,
                        dense_offsets=list(range(0, offset+4, 4)))
        if fallback is None and block["records"]:
            fallback = dict(offset=offset, seed=sorted(block["records"])[0],
                            selection="earliest_sampled_block", sparse_offsets=list(previous_offsets),
                            dense_offsets=list(range(0, offset+4, 4)))
    if fallback is not None:
        return fallback
    raise RuntimeError(f"No recorded G2 sample in the first {PREFIX_LIMIT} seeds")


def field_hash(value):
    import numpy as np

    array = np.asarray(value)
    h = sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def frame_record(obs, action, header_columns, retain_header=False):
    import numpy as np

    fields = {key: field_hash(getattr(obs, key)) for key in ("tok_ints", "tok_feats", "cand_ints", "cand_feats")}
    header = np.asarray(obs.header)[list(header_columns)]
    fields["policy_header"] = field_hash(header)
    result = dict(act=int(obs.act), floor=int(obs.floor), hp=int(obs.hp), combat=bool(obs.in_combat),
                  num_actions=int(obs.num_actions), policy_fields=fields, raw_header=field_hash(obs.header),
                  action=action, candidate=[int(x) for x in obs.cand_ints[action]])
    if retain_header:
        result["policy_header_values"] = header.tolist()
    return result


def compare_trace(left, right):
    header_only = 0
    for index, (a, b) in enumerate(zip(left, right)):
        changed = [name for name, value in a["policy_fields"].items() if value != b["policy_fields"][name]]
        if changed or a["action"] != b["action"]:
            return dict(status="input_changed" if changed else "action_changed_on_same_input", step=index,
                        changed_policy_fields=changed, earlier_raw_header_only=header_only,
                        left={k:v for k,v in a.items() if k not in ("policy_fields","raw_header")},
                        right={k:v for k,v in b.items() if k not in ("policy_fields","raw_header")})
        header_only += a["raw_header"] != b["raw_header"]
    return dict(status="identical" if len(left)==len(right) else "length_changed",
                shared_steps=min(len(left),len(right)), earlier_raw_header_only=header_only,
                left_steps=len(left), right_steps=len(right))


def observe_calls(original, seed, header_columns, check_visible, position, collect_positions, retain_header=False):
    """Listen to the frozen rollout without modifying its requests or batches."""
    trace = []
    public_positions = []
    states = {}
    targets = set()

    def observed(engine, commands):
        for lane, cmd in commands.items():
            if cmd["op"] == "reset":
                states.pop(lane, None)
                targets.discard(lane)
                if cmd["seed"] == seed:
                    targets.add(lane)
            elif cmd["op"] == "step" and lane in targets:
                obs = states[lane]
                check_visible(obs)
                action = int(cmd["action"])
                trace.append(frame_record(obs, action, header_columns, retain_header))
                if collect_positions and obs.act == 0 and obs.num_actions > 1:
                    public_positions.append((len(trace)-1,position(obs)))
        replies = original(engine, commands)
        for lane, (obs, error) in replies.items():
            if lane in targets:
                states[lane] = obs if error is None else None
        return replies

    return observed, trace, public_positions


def replay_schedule(args, ar16, rollout, engines_type, name, offsets, seed, model, header_columns,
                    check_visible, position, collect_positions=False):
    from scripts.study_teacher_guidance import check_budget

    probe_args = copy(args)
    probe_args.out = Path(mkdtemp(prefix=f"{name}-engine-", dir=args.out))
    hook, trace, positions = observe_calls(engines_type.call, seed, header_columns,
                                           check_visible, position, collect_positions,
                                           retain_header=args.context_source is not None)
    rows = {}
    try:
        with patch.object(engines_type, "call", hook), engines_type(probe_args, "eval-G2", 4) as engines:
            for offset in offsets:
                check_budget(args)
                seeds = ar16.SEEDS[offset:offset+4]
                batch, _ = rollout(engines, seeds, None, model, False, args.combat_stride)
                if [row["seed"] for row in batch] != seeds:
                    raise ValueError("Frozen rollout returned an unexpected seed order")
                rows.update((row["seed"],row) for row in batch)
                print(f"{name} batch {offset}: {[r['outcome'] for r in batch]}", flush=True)
    finally:
        if seed in rows and not trace:
            raise RuntimeError("Frozen rollout completed without a captured action stream")
    return rows,trace,positions


def vocabulary_keys(path):
    return list(dict.fromkeys(line for line in path.read_text(encoding="utf-8-sig").splitlines() if line))


def vocab_key(vocab, index):
    return vocab[index] if 0 <= index < len(vocab) else None


def decode_candidate(position, index, vocab):
    action, a, b, key, extra = [int(x) for x in position.cand_ints[index]]
    refs = {}
    for name, token_index in (("a", a), ("b", b)):
        if 0 <= token_index < len(position.tok_ints):
            token = [int(x) for x in position.tok_ints[token_index]]
            refs[name] = dict(index=token_index, encoded=token, vocab_key=vocab_key(vocab, token[1]))
        else:
            refs[name] = None
    return dict(index=index, action_code=action, encoded=[action,a,b,key,extra],
                vocab_key=vocab_key(vocab,key), entity_references=refs)


def same_frame_choices(models, positions, trace, vocab_path, collate_public):
    import torch

    for model in models.values():
        model.cpu().eval()
    vocab = vocabulary_keys(vocab_path)
    result = {}
    reference_agrees = 0
    with torch.inference_mode():
        for index,position in positions:
            # Reuse the same public tensor batch for all three CPU forwards.
            batch = collate_public([position])
            scores = {arm:model(*batch)[0].masked_fill(~batch[-1][0],-torch.inf)
                      for arm,model in models.items()}
            actions = {arm:int(logits.argmax()) for arm,logits in scores.items()}
            if actions["G2"] != trace[index]["action"]:
                continue
            reference_agrees += 1
            for arm in ("F3","N3"):
                if arm in result or actions[arm]==actions["G2"]:
                    continue
                choices = {label:decode_candidate(position,actions[label],vocab) for label in ("G2",arm)}
                result[arm] = dict(step=index, floor=trace[index]["floor"], combat=trace[index]["combat"],
                                   hp=trace[index]["hp"], choices=choices)
    return dict(positions=len(positions), g2_cpu_agrees_with_executed=reference_agrees,
                first_act1_disagreement_on_g2_public_frames=result)


def input_differences(sparse, dense, header_columns, id_columns, vocab, positions, model, collate_public):
    import torch

    first_header = first_other_input = first_choice_or_candidate_change = None
    header_only_frames = 0
    first_header_only_greedy_change = None
    max_header_only_logit_gap = None
    sparse_positions, dense_positions = positions
    with torch.inference_mode():
        for step, (left, right) in enumerate(zip(sparse, dense)):
            changes = {field for field, value in left["policy_fields"].items()
                       if value != right["policy_fields"][field]}
            if "policy_header" in changes and first_header is None:
                columns = []
                for column, a, b in zip(header_columns, left["policy_header_values"], right["policy_header_values"], strict=True):
                    if a == b:
                        continue
                    entry = dict(column=column, sparse=a, dense=b)
                    if column in id_columns:
                        entry.update(sparse_vocab=vocab_key(vocab, a), dense_vocab=vocab_key(vocab, b))
                    columns.append(entry)
                first_header = dict(step=step, floor=left["floor"], columns=columns,
                                    other_changed_fields=sorted(changes-{"policy_header"}))
            other_changes = changes-{"policy_header"}
            if other_changes and first_other_input is None:
                first_other_input = dict(step=step, fields=sorted(other_changes))
            if changes == {"policy_header"} and step in sparse_positions and step in dense_positions:
                batch = collate_public([sparse_positions[step], dense_positions[step]])
                n = left["num_actions"]
                logits = model(*batch)[:, :n]
                gap = float((logits[0]-logits[1]).abs().max())
                if not math.isfinite(gap):
                    raise ValueError("Nonfinite header-only logit delta")
                header_only_frames += 1
                max_header_only_logit_gap = gap if max_header_only_logit_gap is None else max(max_header_only_logit_gap,gap)
                choice = logits.argmax(dim=-1).tolist()
                if choice[0] != choice[1] and first_header_only_greedy_change is None:
                    first_header_only_greedy_change = dict(step=step, sparse_cpu=choice[0], dense_cpu=choice[1],
                                                          sparse_executed=left["action"], dense_executed=right["action"])
            candidates_changed = bool(changes.intersection({"cand_ints","cand_feats"}))
            if candidates_changed or left["action"] != right["action"]:
                first_choice_or_candidate_change = dict(step=step, sparse_floor=left["floor"], dense_floor=right["floor"],
                                                        candidates_changed=candidates_changed, sparse_action=left["action"],
                                                        dense_action=right["action"])
                break
    return dict(first_policy_header_change=first_header, first_other_input_change=first_other_input,
                first_choice_or_candidate_change=first_choice_or_candidate_change,
                header_only_frames_scored=header_only_frames,
                max_header_only_logit_gap=max_header_only_logit_gap,
                first_header_only_cpu_greedy_change=first_header_only_greedy_change)


def main():
    p = ArgumentParser(description=__doc__)
    for k in (*PRIOR,"payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--context-source",type=Path)
    p.add_argument("--max-hours",type=float,default=1.)
    args = p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:
        p.error("Invalid time budget")
    for k in (*PRIOR,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_")
        setattr(args,name,getattr(args,name).resolve(strict=True))
    args.out=args.out.resolve()
    protected_paths = list(PRIOR)
    if args.context_source is not None:
        args.context_source=args.context_source.resolve(strict=True)
        protected_paths.append("context-source")
    for k in protected_paths:
        source=getattr(args,k.replace("-","_")).parent
        if args.out==source or source in args.out.parents or args.out in source.parents:
            p.error("Probe output overlaps source experiment")

    args.prefix,args.eval_count="AR4",2048
    args.student_device=args.teacher_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    import torch
    from scripts.study_teacher_guidance import BudgetElapsed,check_visible
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from sts2_rl.entity_student import HEADER_IDS,HEADER_NUM,collate_public,public_position
    from sts2_rl.student import vocabulary_hash

    torch.set_num_threads(2)
    vocab_path=args.upstream/"engine/catalog/vocab.txt"
    vocab=vocabulary_hash(vocab_path)
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        progress=args.out/"progress.json"
        try:
            exact=load_exact(args.exact_source)
            ar16=exact.load_ar16(args.ar16_source)
            driver,models,_,joined=exact.load_evaluation(args,ar16,vocab)
            probe=select_probe(args.exact_source,ar16.SEEDS,joined)
            previous=None
            if args.context_source is not None:
                previous=read(args.context_source/"summary.json")
                if previous["status"]!="complete" or previous["probe"]!=probe:
                    raise ValueError("Input trace source has a different context probe")
            seed=probe["seed"]
            write_json(args.out/"probe.json",probe)
            evaluate_cohort=driver.evaluate.__globals__["evaluate_cohort"]
            rollout=evaluate_cohort.__globals__["rollout"]
            engines_type=evaluate_cohort.__globals__["Engines"]
            models["G2"].to(args.student_device).eval()
            args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
            outcomes,traces,positions={},{},{}
            schedules=[("sparse",probe["sparse_offsets"]),("dense",probe["dense_offsets"])]
            if previous is None:
                schedules.append(("dense-repeat",probe["dense_offsets"]))
            for name,offsets in schedules:
                write_json(progress,dict(status="running",phase=name,target_seed=seed,planned_games=4*len(offsets)))
                rows,trace,positions_part=replay_schedule(args,ar16,rollout,engines_type,name,offsets,seed,
                                                          models["G2"],HEADER_NUM+HEADER_IDS,
                                                          check_visible,public_position,name=="dense" or previous is not None)
                outcomes[name]=rows
                traces[name]=trace
                positions[name]=positions_part
                write_json(args.out/f"{name}-trace.json",dict(runs=rows,target_trace=trace))
            archived=joined[seed]["G2"]
            summaries={}
            for name,rows in outcomes.items():
                summaries[name]=dict(target=rows[seed],games=len(rows),
                                     archive_terminal_matches=sum(all(row.get(k)==joined[s]["G2"].get(k) for k in TERMINAL[:-1])
                                                                  for s,row in rows.items()))
            report=dict(status="complete",probe=probe,expected=archived,runs=summaries,
                        sparse_vs_dense=compare_trace(traces["sparse"],traces["dense"]),
                        same_frame=same_frame_choices(models,positions["dense"],traces["dense"],vocab_path,collate_public))
            if previous is None:
                report["dense_repeated_exact_rows"]=sum(
                    all(row.get(k)==outcomes["dense-repeat"][s].get(k) for k in TERMINAL)
                    for s,row in outcomes["dense"].items())
                report["dense_vs_dense_repeat"]=compare_trace(traces["dense"],traces["dense-repeat"])
            else:
                report["prior_context_reproduced"]={name:summaries[name]==previous["runs"][name] for name in outcomes}
                report["input_differences"]=input_differences(
                    traces["sparse"],traces["dense"],HEADER_NUM+HEADER_IDS,HEADER_IDS,vocabulary_keys(vocab_path),
                    (dict(positions["sparse"]),dict(positions["dense"])),models["G2"],collate_public)
            write_json(args.out/"summary.json",report)
            write_json(progress,dict(status="complete"))
            print(json.dumps(report,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(status="paused"))
            print("Probe budget reached. Completed schedules are saved as diagnostic traces.",flush=True)
        except BaseException:
            write_json(progress,dict(status="failed"))
            raise


if __name__=="__main__":
    main()
