"""Probe an early AR15 block with its original engine history and compare public actions."""

from argparse import ArgumentParser
from copy import copy
from functools import partial
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic
from unittest.mock import patch


EXACT_SHA = "edacca4cc07f86e3c1b33fbf0c9272b2e1f5d09f4af978f9f53cf055edbacb17"
TERMINAL = ("seed", "outcome", "act", "floor", "decisions")
PREFIX_LIMIT = 128
COMBATS_WON = 12
ENGINE_SHA = "09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5"
ENGINE_DLL = Path("engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
TRIAL_ENGINE_SHA = "3a4e1362361cd1245317f5678b751e51dfca8b17e2dc82f99e8d3d87a272a63f"
HOLDOUT_PREFIX = "AR18E"
HOLDOUT_COUNT = 2048
AR17_CONTRASTS = (("F3", "N3"), ("G2", "N3"), ("G2", "F3"))
TRIAL_OPTION_PREFIX = "EVENTOPT:TRIAL."
TRIAL_INITIAL_KEYS = {TRIAL_OPTION_PREFIX+"pages.INITIAL.options."+name for name in ("ACCEPT", "REJECT")}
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


class EpisodeCombatCount:
    def __init__(self, obs, count):
        self._obs = obs
        self.header = obs.header.copy()
        self.header[COMBATS_WON] = count
        self.combats_won = count

    def __getattr__(self, name):
        return getattr(self._obs, name)


def counter_calls(original, header_columns, check_visible, fresh, capture=None):
    seeds, starts, latest, traces, last_counts = {}, {}, {}, {}, {}

    def observed(engine, commands):
        for lane, cmd in commands.items():
            if cmd["op"] == "reset":
                seed = cmd["seed"]
                seeds[lane] = seed
                if seed in traces:
                    raise ValueError(f"Duplicate counter-check seed: {seed}")
                traces[seed] = []
                latest.pop(lane, None)
            elif cmd["op"] == "step":
                seed, obs = seeds[lane], latest[lane]
                if capture is not None:
                    capture(seed, len(traces[seed]), obs)
                traces[seed].append(frame_record(obs, int(cmd["action"]), header_columns))
            else:
                raise ValueError(f"Unexpected counter-check operation: {cmd['op']}")

        replies = original(engine, commands)
        for lane, (obs, error) in replies.items():
            if error is not None:
                raise RuntimeError(f"Counter check engine error for {seeds[lane]}: {error}")
            if obs.done or obs.stuck or obs.num_actions <= 0:
                continue
            check_visible(obs)
            seed = seeds[lane]
            raw = int(obs.header[COMBATS_WON])
            if raw != obs.combats_won or raw < 0:
                raise ValueError(f"Unexpected format-28 combat count for {seed}: {raw}")
            if commands[lane]["op"] == "reset":
                if fresh and raw != 0:
                    raise ValueError(f"Fresh engine start count is {raw} for {seed}")
                starts[seed] = last_counts[seed] = raw
            if raw < last_counts[seed]:
                raise ValueError(f"Combat count decreased during {seed}")
            last_counts[seed] = raw
            if starts[seed]:
                obs = EpisodeCombatCount(obs, raw - starts[seed])
                replies[lane] = (obs, None)
            latest[lane] = obs
        return replies

    return observed, starts, traces, last_counts


def replay_counter_arm(args, offsets, name, fresh, rollout, engines_type, model, seeds,
                       header_columns, check_visible, write_json, capture=None, dll=None):
    from scripts.study_teacher_guidance import check_budget

    hook, starts, traces, last_counts = counter_calls(engines_type.call, header_columns, check_visible, fresh, capture)
    rows = {}
    groups = [[offset] for offset in offsets] if fresh else [offsets]
    with patch.object(engines_type, "call", hook):
        for group in groups:
            env_args = copy(args)
            env_args.out = Path(mkdtemp(prefix=f"{name}-engine-", dir=args.out))
            instance = engines_type(env_args, "eval-G2", 4)
            if dll is not None:
                instance.engine_type = partial(instance.engine_type, dll=dll)
            with instance as engines:
                if dll is not None and any(Path(env._proc.p.args[1]).resolve(strict=True)!=dll for env in engines.envs):
                    raise RuntimeError("Trial qualification launched an unexpected DLL")
                for offset in group:
                    check_budget(args)
                    write_json(args.out/"progress.json", dict(status="running", phase=name,
                               completed=len(rows), planned=4*len(offsets)))
                    block = seeds[offset:offset+4]
                    batch, _ = rollout(engines, block, None, model, False, args.combat_stride)
                    if [row["seed"] for row in batch] != block:
                        raise ValueError("Frozen rollout returned an unexpected seed order")
                    rows.update((row["seed"], row) for row in batch)
    write_json(args.out/f"{name}-trace.json", dict(runs=rows, starts=starts, traces=traces))
    return rows, starts, traces, last_counts


def run_counter_check(args, probe, rollout, engines_type, model, seeds, header_columns, check_visible, write_json):
    source = args.input_trace_source
    archived = read(source/"summary.json")
    dll = args.upstream/ENGINE_DLL
    if digest(dll) != ENGINE_SHA or COMBATS_WON not in header_columns:
        raise ValueError("Counter check requires the AR15 engine and observed combat-count column")
    if archived["status"] != "complete" or archived["probe"] != probe:
        raise ValueError("Counter check requires the completed input trace for this probe")
    offsets = probe["dense_offsets"]
    target = probe["seed"]
    traces_by_arm, rows_by_arm, arms = {}, {}, {}
    for name, fresh in (("fresh", True), ("reused-normalized", False)):
        rows, starts, traces, last_counts = replay_counter_arm(
            args, offsets, name, fresh, rollout, engines_type, model, seeds, header_columns, check_visible, write_json)
        traces_by_arm[name], rows_by_arm[name] = traces, rows
        arms[name] = dict(target=rows[target], games=len(rows), start_counts=starts,
                          wins_at_last_live_frame={seed: last_counts[seed]-value for seed, value in starts.items()})

    pairs = {}
    for seed, left in rows_by_arm["fresh"].items():
        right = rows_by_arm["reused-normalized"][seed]
        left_trace, right_trace = (traces_by_arm[name][seed] for name in arms)
        comparison = compare_trace(left_trace, right_trace)
        complete = left["outcome"] in ("won", "lost") and right["outcome"] in ("won", "lost")
        exact = all(left.get(k) == right.get(k) for k in TERMINAL)
        pairs[seed] = dict(complete=complete, exact_terminal=exact, **comparison)
    failures = {seed: row for seed, row in pairs.items()
                if not (row["complete"] and row["exact_terminal"] and row["status"] == "identical")}
    target_control = compare_trace(read(source/"sparse-trace.json")["target_trace"], traces_by_arm["fresh"][target])
    qualification = (not failures and target_control["status"] == "identical"
                     and arms["fresh"]["target"] == archived["runs"]["sparse"]["target"]
                     and arms["reused-normalized"]["start_counts"][target] > 0)
    write_json(args.out/"paired-traces.json", pairs)
    return dict(status="complete", probe=probe, engine_sha256=ENGINE_SHA, arms=arms,
                matched_pairs=len(pairs)-len(failures), mismatches=failures, target_pair=pairs[target],
                target_vs_archived_sparse=target_control, qualification_passed=qualification)


def action_stream(trace):
    return [(row["action"], row["candidate"]) for row in trace]


def token_feature_delta(left, right, vocab, token_kind):
    import numpy as np

    left_ids, a = left
    right_ids, b = right
    if not np.array_equal(left_ids, right_ids) or a.shape != b.shape or a.dtype != b.dtype:
        return dict(status="different_token_layout", left_shape=list(a.shape), right_shape=list(b.shape))
    bytes_shape = (*a.shape, a.itemsize)
    raw_a = np.ascontiguousarray(a).view(np.uint8).reshape(bytes_shape)
    raw_b = np.ascontiguousarray(b).view(np.uint8).reshape(bytes_shape)
    changed = np.argwhere((raw_a != raw_b).any(axis=-1))
    cells = []
    for row, feature in changed[:24]:
        token = [int(x) for x in left_ids[row]]
        before, after = float(a[row, feature]), float(b[row, feature])
        cells.append(dict(row=int(row), feature=int(feature), token=token, kind=token_kind(token[0]),
                          key=vocab_key(vocab, token[1]), before=before if math.isfinite(before) else str(before),
                          after=after if math.isfinite(after) else str(after),
                          before_bytes=raw_a[row, feature].tobytes().hex(), after_bytes=raw_b[row, feature].tobytes().hex()))
    return dict(status="different" if len(changed) else "identical", changed_cells=len(changed), cells=cells)


def run_token_check(args, probe, rollout, engines_type, model, seeds, header_columns, check_visible, vocab_path, write_json):
    from sts2env.protocol import TokenKind

    source = args.counter_source
    archived = read(source/"summary.json")
    dll = args.upstream/ENGINE_DLL
    if archived["status"] != "complete" or archived["probe"] != probe or archived["engine_sha256"] != digest(dll):
        raise ValueError("Token check requires the completed counter probe and its engine")
    anchors = {seed: row["step"] for seed, row in archived["mismatches"].items()
               if row.get("changed_policy_fields") == ["tok_feats"]}
    if not anchors:
        raise ValueError("No token-feature mismatch in the counter probe")
    old = {name: read(source/f"{name}-trace.json") for name in ("fresh", "reused-normalized")}
    vocab = vocabulary_keys(vocab_path)
    kinds = {value:name for name,value in vars(TokenKind).items() if name.isupper() and isinstance(value,int)}

    snapshots, traces, runs = {}, {}, {}
    for name, fresh in (("fresh-a", True), ("fresh-b", True), ("reused-normalized", False)):
        captured = {}

        def capture(seed, step, obs):
            if step == anchors.get(seed):
                captured[seed] = (obs.tok_ints.copy(), obs.tok_feats.copy())

        runs[name], _, traces[name], _ = replay_counter_arm(
            args, probe["dense_offsets"], name, fresh, rollout, engines_type, model, seeds, header_columns,
            check_visible, write_json, capture)
        snapshots[name] = captured

    comparisons = {}
    for left, right in (("fresh-a", "fresh-b"), ("fresh-a", "reused-normalized"), ("fresh-b", "reused-normalized")):
        pairs = {}
        for seed, left_trace in traces[left].items():
            right_trace = traces[right][seed]
            pairs[seed] = dict(**compare_trace(left_trace, right_trace),
                               same_action_stream=action_stream(left_trace) == action_stream(right_trace),
                               complete=all(runs[arm][seed]["outcome"] in ("won", "lost") for arm in (left,right)),
                               same_terminal=all(runs[left][seed].get(k) == runs[right][seed].get(k) for k in TERMINAL))
        anchor_diffs = {seed: dict(step=step, **token_feature_delta(snapshots[left][seed], snapshots[right][seed], vocab, kinds.get))
                        if seed in snapshots[left] and seed in snapshots[right] else dict(step=step, status="frame_missing")
                        for seed, step in anchors.items()}
        comparisons[f"{left}_vs_{right}"] = dict(
            games=len(pairs), complete_pairs=sum(p["complete"] for p in pairs.values()),
            same_action_streams=sum(p["same_action_stream"] for p in pairs.values()),
            same_terminals=sum(p["same_terminal"] for p in pairs.values()),
            exact_policy_traces=sum(p["status"] == "identical" for p in pairs.values()),
            differences={seed:p for seed,p in pairs.items() if p["status"] != "identical" or not p["same_terminal"]},
            anchor_deltas=anchor_diffs,
        )
    archive_pair_streams = sum(action_stream(trace) == action_stream(old["reused-normalized"]["traces"][seed])
                               for seed, trace in old["fresh"]["traces"].items())
    return dict(status="complete", probe=probe, engine_sha256=archived["engine_sha256"],
                archived_counter_pair_same_action_streams=archive_pair_streams, comparisons=comparisons)


def trial_option_patch(code):
    old = ('if (V29 && em is MegaCrit.Sts2.Core.Models.Events.Trial && dv.Name == "EntrantNumber") continue;\n'
           '                    _f[j < 4 ? 8 + j : 12 + j] = (float)dv.BaseValue; j++;')
    new = ('bool trialEntrant = em is MegaCrit.Sts2.Core.Models.Events.Trial && dv.Name == "EntrantNumber";\n'
           '                    if (V29 && trialEntrant) continue;\n'
           '                    _f[j < 4 ? 8 + j : 12 + j] = trialEntrant ? 0f : (float)dv.BaseValue; j++;')
    if code.count(old) != 1:
        raise ValueError("Expected audited Trial feature projection is absent or ambiguous")
    return code.replace(old, new)


def build_trial_engine(args, write_json):
    original = args.upstream/ENGINE_DLL
    if digest(original) != ENGINE_SHA:
        raise ValueError("Trial qualification needs the original AR15 DLL")
    source = args.upstream/"engine/Sts2Headless/Engine/Obs/Events.cs"
    before = digest(source)
    patched = trial_option_patch(source.read_text(encoding="utf-8-sig"))
    target = Path(mkdtemp(prefix="trial-build-", dir=args.out))
    host = target/"engine/Sts2Headless"
    copytree(args.upstream/"engine", target/"engine", ignore=ignore_patterns("bin", "obj", ".git", "target"))
    for filename in ("Directory.Build.props", "Directory.Build.targets", "global.json", "NuGet.Config"):
        p = args.upstream/filename
        if p.is_file():
            copy2(p, target/filename)
    patched_source = host/"Engine/Obs/Events.cs"
    patched_source.write_text(patched, encoding="utf-8")
    dll = target/ENGINE_DLL
    write_json(args.out/"progress.json", dict(status="running", phase="build-trial-engine"))
    subprocess.run([str(args.dotnet), "build", str(host/"Sts2Headless.csproj"), "-c", "Release",
                    "-p:Sts2GameVersion=v0.114.0", f"-p:Sts2GameDir={args.game_bin}",
                    "-p:RestoreIgnoreFailedSources=true", "-o", str(dll.parent)], cwd=host, check=True, timeout=300)
    if digest(original) != ENGINE_SHA or digest(source) != before:
        raise RuntimeError("Original Trial encoder or engine changed during isolated build")
    return dll.resolve(strict=True), dict(path=str(dll), sha256=digest(dll),
                                          original_events_sha256=before, events_sha256=digest(patched_source))


def trial_reference_pair(reference, current, trial_steps):
    changes = []
    for step, (a, b) in enumerate(zip(reference, current)):
        different = {k for k, value in a["policy_fields"].items() if value != b["policy_fields"][k]}
        if different and (step not in trial_steps or different!={"tok_feats"}):
            changes.append(dict(step=step, fields=sorted(different)))
    return dict(same_action_stream=action_stream(reference)==action_stream(current),
                unexpected_frames=len(changes), first_unexpected=changes[:3])


def run_trial_check(args, probe, rollout, engines_type, model, seeds, header_columns, check_visible, vocab_path, write_json):
    from sts2env.protocol import TokenKind

    archived = read(args.token_source/"summary.json")
    if archived["status"] != "complete" or archived["probe"] != probe or archived["engine_sha256"] != ENGINE_SHA:
        raise ValueError("Trial qualification needs the completed token probe for the original DLL")
    archived_pair = archived["comparisons"]["fresh-a_vs_fresh-b"]
    anchors = {seed: row["step"] for seed, row in archived_pair["anchor_deltas"].items()
               if row.get("changed_cells")==2 and {c["key"] for c in row["cells"]}==TRIAL_INITIAL_KEYS
               and all(c["kind"]=="OPTION" and c["feature"]==8 for c in row["cells"])}
    if not anchors or set(anchors)!=set(archived_pair["differences"]):
        raise ValueError("Expected only the observed Trial entry-number mismatches")
    old = read(args.token_source/"fresh-a-trace.json")
    vocab = vocabulary_keys(vocab_path)
    trial_keys = {i:key for i,key in enumerate(vocab) if key.startswith(TRIAL_OPTION_PREFIX)}
    dll, build = build_trial_engine(args, write_json)
    runs, traces, reference, observed_anchors, starts_by_arm = {}, {}, {}, {}, {}
    for name, fresh in (("fresh-a", True), ("fresh-b", True), ("reused-normalized", False)):
        trial_steps, entries = {}, {}

        def capture(seed, step, obs):
            options = [(i,trial_keys[int(row[1])]) for i,row in enumerate(obs.tok_ints)
                       if int(row[0])==TokenKind.OPTION and int(row[1]) in trial_keys]
            if options:
                trial_steps.setdefault(seed, set()).add(step)
            if step == anchors.get(seed):
                entries[seed] = {key:float(obs.tok_feats[i,8]) for i,key in options if key in TRIAL_INITIAL_KEYS}

        runs[name], starts_by_arm[name], traces[name], _ = replay_counter_arm(
            args, probe["dense_offsets"], name, fresh, rollout, engines_type, model, seeds, header_columns,
            check_visible, write_json, capture, dll)
        observed_anchors[name] = entries
        reference[name] = {
            seed: dict(**trial_reference_pair(old["traces"][seed], trace, trial_steps.get(seed, set())),
                       same_terminal=all(runs[name][seed].get(k)==old["runs"][seed].get(k) for k in TERMINAL))
            for seed,trace in traces[name].items()
        }
    comparisons = {}
    for left,right in (("fresh-a", "fresh-b"), ("fresh-a", "reused-normalized"), ("fresh-b", "reused-normalized")):
        pairs = {seed: dict(**compare_trace(trace,traces[right][seed]),
                            same_terminal=all(runs[left][seed].get(k)==runs[right][seed].get(k) for k in TERMINAL),
                            complete=all(runs[arm][seed]["outcome"] in ("won","lost") for arm in (left,right)))
                 for seed,trace in traces[left].items()}
        mismatches = {s:p for s,p in pairs.items() if p["status"]!="identical" or not p["same_terminal"] or not p["complete"]}
        comparisons[f"{left}_vs_{right}"] = dict(matched_pairs=len(pairs)-len(mismatches), games=len(pairs), mismatches=mismatches)
    anchors_zeroed = all(set(rows)==set(anchors) and all(cells==dict.fromkeys(TRIAL_INITIAL_KEYS,0.) for cells in rows.values())
                         for rows in observed_anchors.values())
    reference_mismatches = {name:{s:r for s,r in rows.items()
                                  if r["unexpected_frames"] or not r["same_terminal"] or not r["same_action_stream"]}
                            for name,rows in reference.items()}
    target = probe["seed"]
    passed = (anchors_zeroed and not any(reference_mismatches.values()) and starts_by_arm["reused-normalized"][target]>0
              and all(not row["mismatches"] for row in comparisons.values()))
    return dict(status="complete", probe=probe, original_engine_sha256=ENGINE_SHA, isolated_engine=build,
                comparisons=comparisons, reference_mismatches=reference_mismatches,
                trial_anchors=observed_anchors, anchors_zeroed=anchors_zeroed,
                reused_target_start_count=starts_by_arm["reused-normalized"][target],
                target=runs["fresh-a"][target], qualification_passed=passed)


def qualified_trial_dll(source, probe):
    summary_path = source/"summary.json"
    report = read(summary_path)
    comparisons = report["comparisons"]
    expected = {"fresh-a_vs_fresh-b", "fresh-a_vs_reused-normalized", "fresh-b_vs_reused-normalized"}
    if (report["status"]!="complete" or report["probe"]!=probe or report["original_engine_sha256"]!=ENGINE_SHA
            or not report["qualification_passed"] or not report["anchors_zeroed"]
            or set(comparisons)!=expected or any(r!=dict(matched_pairs=12,games=12,mismatches={}) for r in comparisons.values())
            or any(report["reference_mismatches"].values())):
        raise ValueError("Trial qualification does not match the verified 12-pair result")
    receipt = report["isolated_engine"]
    dll = Path(receipt["path"]).resolve(strict=True)
    build = dll.parents[len(ENGINE_DLL.parts)-1]
    if (build.parent!=source or not build.name.startswith("trial-build-") or dll!=build/ENGINE_DLL
            or receipt["sha256"]!=TRIAL_ENGINE_SHA or digest(dll)!=TRIAL_ENGINE_SHA):
        raise ValueError("Trial qualification DLL differs from the tested isolated build")
    return dll, digest(summary_path)


def fresh_engine_batch(args, arm, offset, seeds, model, rollout, engines_type, dll):
    env_args = copy(args)
    log_dir = args.out/"batches"/arm
    log_dir.mkdir(parents=True, exist_ok=True)
    env_args.out = Path(mkdtemp(prefix=f"{offset:06d}-",dir=log_dir))
    instance = engines_type(env_args, "eval-"+arm, len(seeds))
    instance.engine_type = partial(instance.engine_type, dll=dll)
    with instance as engines:
        if any(Path(env._proc.p.args[1]).resolve(strict=True)!=dll for env in engines.envs):
            raise RuntimeError("Frozen evaluation launched an unexpected DLL")
        original = engines.call

        def call(commands):
            replies = original(commands)
            for lane,(obs,error) in replies.items():
                if commands[lane]["op"]=="reset" and error is None and obs.combats_won!=0:
                    raise RuntimeError(f"Fresh engine emitted a nonzero combat count for {seeds[lane]}")
            return replies

        with patch.object(engines,"call",call):
            rows, _ = rollout(engines,seeds,None,model,False,args.combat_stride)
    return rows


def stable_evaluation_rows(args, seeds, models, rollout, engines_type, dll, write_json):
    from scripts.study_teacher_guidance import check_budget

    evaluated = {}
    for arm, model in models.items():
        model.to(args.student_device).eval()
        folder=args.out/f"eval-{arm}"
        folder.mkdir(exist_ok=True)
        rows=[]
        try:
            for offset in range(0,len(seeds),args.envs):
                block=seeds[offset:offset+args.envs]
                path=folder/f"{offset:06d}.json"
                if path.exists():
                    batch=read(path)["runs"]
                else:
                    write_json(args.out/"progress.json",dict(status="running",phase=f"eval-{arm}",
                               completed=offset,planned=len(seeds)))
                    check_budget(args)
                    batch=fresh_engine_batch(args,arm,offset,block,model,rollout,engines_type,dll)
                if [row["seed"] for row in batch]!=block:
                    raise ValueError(f"Stable evaluation seed mismatch for {arm} at {offset}")
                if not path.exists():
                    write_json(path,dict(runs=batch))
                rows.extend(batch)
        finally:
            model.cpu()
        evaluated[arm]=rows
    return evaluated


def verify_stable_reevaluation(source, plan, ar16, summarize):
    summary_path = source/"summary.json"
    report = read(summary_path)
    manifest = read(source/"manifest.json")
    expected = {k: plan[k] for k in ("evaluation", "envs", "engine_lifetime", "engine_sha256",
                                    "qualification_sha256", "original_ar15_summary_sha256",
                                    "checkpoint_sha256", "vocabulary_sha256", "primary_metric")}
    expected.update(schema="entity-ar17-stable-ar15-reevaluation-v1", seed_cohort="original_AR15E",
                    primary_comparison="N3_minus_F3", planned_seeds=len(ar16.SEEDS))
    if (report["status"]!="complete" or report["plan"]!=manifest
            or any(manifest.get(k)!=v for k,v in expected.items())):
        raise ValueError("AR17 archive does not match the holdout evaluation protocol")

    rows = {arm:[] for arm in ar16.ARMS}
    for arm in ar16.ARMS:
        for offset in range(0,len(ar16.SEEDS),manifest["envs"]):
            rows[arm].extend(read(source/f"eval-{arm}"/f"{offset:06d}.json")["runs"])
    evaluation, comparisons = summarize(rows,ar16.SEEDS,AR17_CONTRASTS)
    if evaluation!=report["evaluation"] or comparisons!=report["comparisons"]:
        raise ValueError("AR17 summary differs from its saved outcomes")
    return digest(summary_path)


def paired_win_intervals(comparisons):
    result = {}
    for name,row in comparisons.items():
        metric = row["wins"]
        n,gain,loss = (metric[k] for k in ("complete_pairs","gained","lost"))
        if n<2 or gain+loss==0:
            result[name] = None
            continue
        mean = (gain-loss)/n
        width = 1.96*math.sqrt(max(0.,(gain+loss-n*mean**2)/(n-1)/n))
        result[name] = [100*(mean-width),100*(mean+width)]
    return result


def run_stable_evaluation(args, ar16, probe, driver, rollout, engines_type, models, joined, vocab, write_json):
    if digest(args.upstream/ENGINE_DLL)!=ENGINE_SHA:
        raise ValueError("Original AR15 engine differs from the Trial qualification")
    dll, qualification = qualified_trial_dll(args.trial_source, probe)
    summarize = driver.summarize
    plan = dict(driver_sha256=digest(Path(__file__)), evaluation="greedy", envs=args.envs,
                engine_lifetime="fresh_process_per_slot_per_batch", engine_sha256=TRIAL_ENGINE_SHA,
                qualification_sha256=qualification, original_ar15_summary_sha256=digest(args.ar15_compare/"summary.json"),
                checkpoint_sha256=ar16.CHECKPOINTS, vocabulary_sha256=vocab, primary_metric="whole_run_wins")
    if args.stable_source is None:
        seeds = ar16.SEEDS
        contrasts = AR17_CONTRASTS
        plan.update(schema="entity-ar17-stable-ar15-reevaluation-v1", seed_cohort="original_AR15E",
                    planned_seeds=len(seeds), primary_comparison="N3_minus_F3")
    else:
        seeds = [f"{HOLDOUT_PREFIX}{i:06X}" for i in range(HOLDOUT_COUNT)]
        if set(seeds).intersection(ar16.SEEDS):
            raise ValueError("AR18 and AR15 evaluation seeds overlap")
        contrasts = (("N3","G2"), ("F3","G2"), ("F3","N3"))
        plan.update(schema="entity-ar18-stable-holdout-v1", seed_cohort=HOLDOUT_PREFIX,
                    planned_seeds=len(seeds), primary_comparison="G2_minus_N3",
                    ar17_summary_sha256=verify_stable_reevaluation(args.stable_source,plan,ar16,summarize))

    plan_path=args.out/"manifest.json"
    if plan_path.exists():
        if read(plan_path)!=plan:
            raise ValueError("Stable evaluation plan differs on resume")
    else:
        write_json(plan_path, plan)
    evaluated = stable_evaluation_rows(args,seeds,{arm:models[arm] for arm in ar16.ARMS},
                                       rollout,engines_type,dll,write_json)
    evaluation, comparisons=summarize(evaluated,seeds,contrasts)
    result = dict(status="complete",plan=plan,primary_comparison=plan["primary_comparison"],
                  planned_seeds=len(seeds),evaluation=evaluation,comparisons=comparisons)
    if args.stable_source is not None:
        return dict(result, eval_prefix=HOLDOUT_PREFIX, approx_complete_pair_95ci_pp=paired_win_intervals(comparisons))

    old={arm:[joined[seed][arm] for seed in seeds] for arm in ar16.ARMS}
    original_evaluation,original_comparisons=summarize(old,seeds,contrasts)
    legacy={f"legacy_{arm}":rows for arm,rows in old.items()}
    stable={f"stable_{arm}":rows for arm,rows in evaluated.items()}
    _,effects=summarize(legacy|stable,seeds,[(f"legacy_{arm}",f"stable_{arm}") for arm in ar16.ARMS])
    return dict(result, original_evaluation=original_evaluation,original_comparisons=original_comparisons,
                same_checkpoint_stable_vs_legacy=effects)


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
    p.add_argument("--input-trace-source",type=Path)
    p.add_argument("--counter-source",type=Path)
    p.add_argument("--token-source",type=Path)
    p.add_argument("--trial-source",type=Path)
    p.add_argument("--stable-source",type=Path)
    p.add_argument("--max-hours",type=float,default=1.)
    args = p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:
        p.error("Invalid time budget")
    for k in (*PRIOR,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_")
        setattr(args,name,getattr(args,name).resolve(strict=True))
    args.out=args.out.resolve()
    protected_paths = list(PRIOR)
    sources=("context-source", "input-trace-source", "counter-source", "token-source", "trial-source")
    if sum(getattr(args,name.replace("-","_")) is not None for name in sources)>1:
        p.error("Choose one context probe source")
    if args.stable_source is not None and args.trial_source is None:
        p.error("Stable holdout requires the Trial qualification source")
    for name in (*sources,"stable-source"):
        attr = name.replace("-", "_")
        if getattr(args, attr) is not None:
            setattr(args, attr, getattr(args, attr).resolve(strict=True))
            protected_paths.append(name)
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
            args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
            if args.trial_source is not None:
                report=run_stable_evaluation(args,ar16,probe,driver,rollout,engines_type,models,joined,vocab,write_json)
                write_json(args.out/"summary.json",report)
                write_json(progress,dict(status="complete"))
                print(json.dumps(report,indent=2,allow_nan=False),flush=True)
                return
            models["G2"].to(args.student_device).eval()
            if any(x is not None for x in (args.input_trace_source,args.counter_source,args.token_source)):
                params=(args, probe, rollout, engines_type, models["G2"], ar16.SEEDS, HEADER_NUM+HEADER_IDS, check_visible)
                if args.token_source is not None:
                    report = run_trial_check(*params, vocab_path, write_json)
                elif args.counter_source is not None:
                    report = run_token_check(*params, vocab_path, write_json)
                else:
                    report = run_counter_check(*params, write_json)
                write_json(args.out/"summary.json", report)
                write_json(progress, dict(status="complete"))
                print(json.dumps(report, indent=2, allow_nan=False), flush=True)
                return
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
            if args.trial_source is not None:
                write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
                print("Stable evaluation budget reached. Resume with the same plan.",flush=True)
            else:
                write_json(progress,dict(status="paused"))
                print("Probe budget reached. Completed schedules are saved as diagnostic traces.",flush=True)
        except BaseException:
            write_json(progress,dict(status="failed"))
            raise


if __name__=="__main__":
    main()
