"""Use the verified in-place diagnostic DLL for mutation tests only.

Normal rollout and evaluation keep the frozen AR1 engine. Qualify unmodified
observations and raw audit anchors before applying the unchanged teacher audit.
"""

from functools import partial
from hashlib import sha256
from pathlib import Path
from contextlib import contextmanager
import json
import os

import numpy as np
import torch

import scripts.study_teacher_guidance as _qualified_guidance
from scripts.study_teacher_guidance import check_budget, progress
from scripts.study_entity_architecture import public_position, to_batch
from scripts.train_alphadefect_ppo import Engines as _QualifiedEngines, request, outcome, write_json


_DIAG_ENGINE_SHA = "b5acf53db717ff244741ee1b45e9fd49033ecf9ed1e65cb178607d4ca69da5e5"
_ORIG_ENGINE_SHA = "09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5"
_DIAG_PATCH_SHA = "3124b686f45a9d2f5775de629860e0fab9ed8ad0d1a2ca353cfbfce835781b48"
_REL_DLL = Path("engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
_REL_CODE = Path("Engine/RunSession.cs")
_QUAL_PROTOCOL = "isolated-inplace-audit-v1"


def _q_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _q_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_inplace_probe(report):
    if (report.get("status") != "complete" or not report.get("diagnostic_only")
            or not report.get("original_path_reproduced") or not report.get("inplace_candidate_passed")
            or report.get("errors") != {} or report.get("original_engine_sha256") != _ORIG_ENGINE_SHA
            or report.get("diagnostic_engine_sha256") != _DIAG_ENGINE_SHA):
        raise ValueError("Diagnostic summary does not describe the verified in-place candidate")
    rows = report["results"]["inplace"]
    if len(rows) != 2 or {r["prefix"] for r in rows} != {6, 7}:
        raise ValueError("Both failing anchors are required")
    combinations = {(s, r) for s in (173, 941, 2027) for r in (False, True)}
    for row in rows:
        trials = row["mutations"]
        if (len(trials) != 6 or {(m["salt"], m["rewards"]) for m in trials} != combinations
                or any(m["public_differences"] or m["changed_cells"] or not m["hidden_changed"]
                       or m["probability_delta"] != 0.0 for m in trials)):
            raise ValueError("The twelve diagnostic in-place trials must all pass")


def _verify_diagnostic_source(original_root, copy_root, patch):
    original = original_root / "engine/Sts2Headless"
    copied = copy_root / "engine/Sts2Headless"

    def files(root):
        return {p.relative_to(root) for p in root.rglob("*") if p.is_file()
                and p.suffix.lower() in (".cs", ".csproj", ".props", ".targets")
                and not {"bin", "obj"}.intersection(p.relative_to(root).parts)}

    paths = files(original)
    if not paths or paths != files(copied) or _REL_CODE not in paths:
        raise ValueError("Diagnostic project source inventory differs")
    changed = {p for p in paths if _q_digest(original / p) != _q_digest(copied / p)}
    if changed != {_REL_CODE}:
        raise ValueError(f"Diagnostic project has unexpected source changes: {changed}")
    text = (original / _REL_CODE).read_text(encoding="utf-8-sig")
    marker = "    internal static void Reseed(uint seed, bool keepTop = false)\n    {"
    if text.count(marker) != 1:
        raise ValueError("Unexpected original Reseed implementation")
    start = text.index(marker)
    end = text.index("\n    }", start) + len("\n    }")
    expected = text[:start] + patch.rstrip() + text[end:]
    if (copied / _REL_CODE).read_text(encoding="utf-8") != expected:
        raise ValueError("Diagnostic Reseed source differs from the tested patch")
    return len(paths)


def verify_qualified_engine(args, source_manifest):
    summary_path = args.audit_diagnostic_summary.resolve(strict=True)
    report = _q_read(summary_path)
    _verify_inplace_probe(report)
    if source_manifest.get("engine_sha256") != _ORIG_ENGINE_SHA:
        raise ValueError("AR1 was not trained with this original engine")
    original = args.upstream.resolve(strict=True)
    copy_path = Path(report["copy"])
    if copy_path.is_symlink():
        raise ValueError("Diagnostic copy root is a symlink")
    copied = copy_path.resolve(strict=True)
    if copied == original or copied.parent != original.parent or not copied.name.startswith(original.name + "-reseed-diag-"):
        raise ValueError("Not a separate diagnostic engine")
    if _q_digest(original / _REL_DLL) != _ORIG_ENGINE_SHA or _q_digest(copied / _REL_DLL) != _DIAG_ENGINE_SHA:
        raise ValueError("Original or diagnostic engine digest differs")
    patch_path = summary_path.parent / "reseed-method.cs"
    if _q_digest(patch_path) != _DIAG_PATCH_SHA:
        raise ValueError("Diagnostic source patch differs")
    source_count = _verify_diagnostic_source(original, copied, patch_path.read_text(encoding="utf-8"))
    from sts2_rl.student import vocabulary_hash
    if vocabulary_hash(copied / "engine/catalog/vocab.txt") != source_manifest["vocab_sha256"]:
        raise ValueError("Diagnostic engine vocabulary differs")
    args.audit_dll = (copied / _REL_DLL).resolve(strict=True)
    return dict(protocol=_QUAL_PROTOCOL, training_engine_sha256=_ORIG_ENGINE_SHA,
                audit_engine_sha256=_DIAG_ENGINE_SHA, diagnostic_summary_sha256=_q_digest(summary_path),
                diagnostic_patch_sha256=_DIAG_PATCH_SHA, source_files_checked=source_count,
                audit_reseed_mode="inplace", qualification_seeds=args.qualification_seeds)


def _q_engines(args, name, count, dll):
    engine = _QualifiedEngines(args, name, count)
    engine.engine_type = partial(engine.engine_type, dll=dll)
    return engine


def _q_check_engine(engines, expected):
    for env in engines.envs:
        command = env._proc.p.args
        if Path(command[1]).resolve(strict=True) != expected.resolve(strict=True):
            raise RuntimeError("Qualification launched an unexpected engine DLL")


def _q_public_diff(a, b):
    fields = _qualified_guidance.public_differences(a, b)
    if not np.array_equal(a.tok_priv, b.tok_priv):
        fields.append("tok_priv")
    for field in ("done", "stuck", "victory", "num_actions", "hp", "floor", "act", "decision", "extra"):
        if getattr(a, field) != getattr(b, field):
            fields.append(field)
    return fields


@contextmanager
def _q_reseed_mode():
    original = os.environ.get("STS2_RESEED_DIAG_MODE")
    os.environ["STS2_RESEED_DIAG_MODE"] = "inplace"
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("STS2_RESEED_DIAG_MODE", None)
        else:
            os.environ["STS2_RESEED_DIAG_MODE"] = original


def _q_paired_observation(original, diagnostic, command, seed, step):
    a, err_a = original.call({0: command})[0]
    b, err_b = diagnostic.call({0: command})[0]
    if err_a is not None or err_b is not None or a is None or b is None:
        raise RuntimeError(f"Qualification engine error {seed} step {step}: {err_a} / {err_b}")
    diff = _q_public_diff(a, b)
    if diff:
        raise RuntimeError(f"Normal-engine qualification mismatch {seed} step {step}: {diff}")
    return a, b


@torch.inference_mode()
def qualify_normal_runs(args, model):
    """Same frozen student, same action tape, no mutation, full paired games."""
    results = []
    model.cpu().eval()
    original_dll = (args.upstream / _REL_DLL).resolve(strict=True)
    with _q_engines(args, "qualify-original", 1, original_dll) as original, _q_engines(
            args, "qualify-diagnostic", 1, args.audit_dll) as diagnostic:
        _q_check_engine(original, original_dll)
        _q_check_engine(diagnostic, args.audit_dll)
        for i in range(args.qualification_seeds):
            seed = f"AR3Q{i:06X}"
            command = request(seed)
            frames = 0
            for step in range(6001):
                check_budget(args)
                a, b = _q_paired_observation(original, diagnostic, command, seed, step)
                frames += 1
                end, reason = outcome(a, None, step, 6000)
                if end is not None:
                    if end not in ("won", "lost"):
                        raise RuntimeError(f"Qualification {seed}: {end}, {reason}")
                    results.append(dict(seed=seed, outcome=end, frames=frames, decisions=step))
                    break
                _qualified_guidance.check_visible(a)
                _qualified_guidance.check_visible(b)
                action = int(model(*to_batch([public_position(a)], model, "cpu")).argmax(-1).item())
                command = dict(op="step", action=action)
            progress(args, "qualify-normal-runs", i + 1, args.qualification_seeds)
            print(f"qualified normal run {seed}: {frames} identical frames", flush=True)
    return results


def qualify_raw_anchors(args, cpu_teacher):
    g = _qualified_guidance
    original_dll = (args.upstream / _REL_DLL).resolve(strict=True)
    checks = []
    with _q_engines(args, "qualify-anchors-original", 1, original_dll) as original, _q_engines(
            args, "qualify-anchors-diagnostic", 1, args.audit_dll) as diagnostic:
        _q_check_engine(original, original_dll)
        _q_check_engine(diagnostic, args.audit_dll)
        for i in range(args.audit_count):
            check_budget(args)
            seed = f"{args.prefix}A{i:06X}"
            left = g.find_anchors(original, seed, cpu_teacher)
            right = g.find_anchors(diagnostic, seed, cpu_teacher)
            if set(left) != {"strategy", "combat"} or set(right) != set(left):
                raise RuntimeError(f"Missing qualification anchors: {seed}")
            for kind in ("strategy", "combat"):
                tape, a = left[kind]
                rtape, b = right[kind]
                if tape != rtape or _q_public_diff(a, b):
                    raise RuntimeError(f"Audit anchor mismatch: {seed} / {kind}")
                base = dict(request(seed), replay=tape)
                a2, b2 = _q_paired_observation(original, diagnostic, base, seed, len(tape))
                g.check_visible(a2)
                g.check_visible(b2)
                if _q_public_diff(a, a2) or _q_public_diff(b, b2):
                    raise RuntimeError(f"Audit anchor replay mismatch: {seed} / {kind}")
                private = dict(base, privileged=True, future_content=True)
                pa, pb = g.frame(original, private), g.frame(diagnostic, private)
                if g.hidden_signature(pa, kind) != g.hidden_signature(pb, kind):
                    raise RuntimeError(f"Unperturbed hidden audit anchor differs: {seed} / {kind}")
                checks.append(dict(seed=seed, category=kind, prefix_length=len(tape), passed=True))
            progress(args, "qualify-raw-anchors", i + 1, args.audit_count)
    return checks


def qualified_audit(args, cpu_teacher, runtime_teacher, initial):
    qualification = args.out / "engine-qualification.json"
    progress(args, "qualify-normal-runs", 0, args.qualification_seeds)
    with _q_reseed_mode():
        normal = qualify_normal_runs(args, initial)
        anchors = qualify_raw_anchors(args, cpu_teacher)
        write_json(qualification, dict(status="passed", provenance=args.audit_engine_info,
                                       normal_runs=normal, raw_audit_anchors=anchors))
        g = _qualified_guidance
        original_factory = g.Engines

        @contextmanager
        def diagnostic_factory(a, name, count):
            with _q_engines(a, name + "-inplace", count, args.audit_dll) as engines:
                _q_check_engine(engines, args.audit_dll)
                yield engines

        try:
            g.Engines = diagnostic_factory
            # Unchanged audit predicate, salts, seed prefix, and CPU/CUDA tolerances.
            report = g.audit(args, cpu_teacher, runtime_teacher)
        finally:
            g.Engines = original_factory
    report.update(protocol=_QUAL_PROTOCOL, audit_engine_info=args.audit_engine_info,
                  qualification_sha256=_q_digest(qualification),
                  scope="original raw anchors qualified against isolated in-place DLL; unchanged sampled teacher audit; training remains on original DLL; not exhaustive")
    return report


def validate_qualified_report(args, report):
    path = args.out / "engine-qualification.json"
    if (report.get("protocol") != _QUAL_PROTOCOL or report.get("audit_engine_info") != args.audit_engine_info
            or report.get("qualification_sha256") != _q_digest(path)):
        raise RuntimeError("Qualified audit provenance mismatch")
    qualification = _q_read(path)
    if (qualification.get("status") != "passed" or qualification.get("provenance") != args.audit_engine_info
            or len(qualification.get("normal_runs", [])) != args.qualification_seeds
            or len(qualification.get("raw_audit_anchors", [])) != 2 * args.audit_count
            or not all(c["passed"] for c in qualification["raw_audit_anchors"])
            or len(report.get("checks", [])) != 2 * args.audit_count):
        raise RuntimeError("Incomplete engine qualification or audit")
