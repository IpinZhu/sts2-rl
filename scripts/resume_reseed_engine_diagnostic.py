"""Resume the isolated AR3 engine diagnosis after a missing-MSBuild-properties failure.

Run on the Linux server. No change to the original engine or prior experiments.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


FROZEN_FILES = {
    "controller.py": "46241c883a10e775d1154bb45b08e929d491a8d7eea16565b196f8e232f22c9e",
    "probe.py": "fe3e03839a903688f5559d6a31b238f4032ab9a44e6d60e26d464940af6b669d",
    "reseed-method.cs": "3124b686f45a9d2f5775de629860e0fab9ed8ad0d1a2ca353cfbfce835781b48",
}
COPY_BEGIN = "    progress('copy-engine')\n"
COPY_END = "    progress('build-diagnostic-engine',copy=str(copy))\n"
OLD_BUILD = "    result=run([dotnet,'build',project,'-c','Release','--no-restore','-o',dll.parent],cwd=project.parent,env=env)"
OLD_BASELINE = "    probe(upstream,'baseline',payload)\n    baseline=read(job/'probe-baseline.json')"

REUSE_COPY = """    progress('reuse-diagnostic-copy')
    record=read(job/'copy.json')
    if (record['original']!=str(upstream) or record['original_dll_sha256']!=orig_dll_hash
            or record['original_source_sha256']!=orig_cs_hash):
        raise RuntimeError('Original engine or source differs from the saved copy record')
    copy_path=Path(record['path'])
    if copy_path.is_symlink():
        raise RuntimeError('Diagnostic copy root is a symlink')
    copy=copy_path.resolve(strict=True)
    if copy==upstream or copy.parent!=upstream.parent or not copy.name.startswith(upstream.name+'-reseed-diag-'):
        raise RuntimeError('Refusing to build outside the isolated diagnostic copy')
    cs=copy/'engine/Sts2Headless/Engine/RunSession.cs'
    dll=copy/relative
    project=copy/'engine/Sts2Headless/Sts2Headless.csproj'
    for p in (cs,dll,project,project.parent/'obj'):
        if not p.resolve().is_relative_to(copy):
            raise RuntimeError('Diagnostic build path points out of the copy: '+str(p))
    patch=(job/'reseed-method.cs').read_text(encoding='utf-8')
    if cs.read_text(encoding='utf-8')!=replacement(orig_cs.read_text(encoding='utf-8-sig'),patch):
        raise RuntimeError('Diagnostic source does not match the previously verified instrumentation')
"""
NEW_BUILD = """    game_bin=(home/'game-bin/game-bin').resolve(strict=True)
    if not (game_bin/'sts2.dll').is_file():
        raise RuntimeError('Game assembly missing from the documented server game-bin directory')
    # Same required MSBuild properties as the original repository build guide.
    result=run([dotnet,'build',project,'-c','Release',
                '-p:Sts2GameVersion=v0.114.0', '-p:Sts2GameDir='+str(game_bin),
                '-o',dll.parent, '-p:RestoreIgnoreFailedSources=true'],
               cwd=project.parent,env=env,timeout=300)"""
NEW_BASELINE = """    # Preserve the real-engine probe from the preceding successful phase.
    baseline=read(job/'probe-baseline.json')
    if baseline.get('mode')!='baseline' or baseline.get('engine_sha256')!=orig_dll_hash:
        raise RuntimeError('Saved baseline probe does not match the frozen original engine')"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def revise_controller(text):
    for marker in (COPY_BEGIN, COPY_END, OLD_BUILD, OLD_BASELINE):
        if text.count(marker) != 1:
            raise ValueError(f"Controller marker missing or ambiguous: {marker!r}")
    start, end = text.index(COPY_BEGIN), text.index(COPY_END)
    if start >= end:
        raise ValueError("Unexpected controller phase order")
    revised = text[:start] + REUSE_COPY + text[end:]
    revised = revised.replace(OLD_BASELINE, NEW_BASELINE).replace(OLD_BUILD, NEW_BUILD)
    compile(revised, "<reseed-diagnostic-resume>", "exec")
    return revised


def active(path):
    import fcntl
    if not path.exists():
        return False
    with path.open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def status(job):
    running = active(job / "worker.lock")
    print("Engine diagnosis running" if running else "Engine diagnosis inactive")
    if (job / "progress.json").exists():
        print((job / "progress.json").read_text(encoding="utf-8"))
    if (job / "summary.json").exists():
        report = read(job / "summary.json")
        # Keep all individual tests in the on-disk summary; print concise values.
        print(json.dumps({k: v for k, v in report.items() if k not in ("results", "trace")},
                         indent=2, ensure_ascii=False))
        for arm, rows in report.get("results", {}).items():
            for row in rows:
                for mutation in row["mutations"]:
                    print(json.dumps(dict(arm=arm, prefix=row["prefix"], **mutation), ensure_ascii=False))
        for arm, traces in report.get("trace", {}).items():
            print("TRACE", arm)
            print("\n".join(traces[:18]))
        print("Full report:", job / "summary.json")
    elif (job / "run.log").exists():
        print("\n".join((job / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-45:]))


def launch(base, job):
    import fcntl
    for name in ("entity-dagger-ar3-v1", "entity-dagger-ar3-v2", "entity-dagger-ar3-v3"):
        if active(base / name / "worker.lock"):
            raise RuntimeError(f"Training still running: {name}")
    if not job.is_dir():
        raise RuntimeError("The original diagnostic job is missing")
    with (job / "launch.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active(job / "worker.lock") or (job / "summary.json").exists():
            status(job)
            return
        if (job / "resume-launch.json").exists():
            print("A resume was already attempted; preserving its results.")
            status(job)
            return
        stage = read(job / "progress.json")
        if (stage.get("status") != "failed" or stage.get("phase") != "build-diagnostic-engine"
                or not stage.get("original_preserved")):
            raise RuntimeError("Expected the original isolated-build failure with original preserved")
        for name, expected in FROZEN_FILES.items():
            if digest(job / name) != expected:
                raise RuntimeError(f"Original diagnostic file SHA256 mismatch: {name}")
        revision = job / "controller-resume-v2.py"
        code = revise_controller((job / "controller.py").read_text(encoding="utf-8"))
        if revision.exists() and revision.read_text(encoding="utf-8") != code:
            raise RuntimeError("Existing resume controller differs")
        if not revision.exists():
            revision.write_text(code, encoding="utf-8")
        # Preserve the status of the failed original build separately.
        archived = job / "progress-v1-build-failed.json"
        if not archived.exists():
            archived.write_bytes((job / "progress.json").read_bytes())
        python = Path.home() / "Desktop/sts2-rl/.venv-ppo/bin/python"
        with (job / "run.log").open("ab") as log:
            process = subprocess.Popen(
                ["flock", "-n", str(job / "worker.lock"), str(python), "-u", str(revision), str(job)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        (job / "worker.pid").write_text(str(process.pid) + "\n", encoding="utf-8")
        (job / "resume-launch.json").write_text(json.dumps({
            "pid": process.pid, "controller_sha256": digest(revision),
            "reuses_existing_copy": True, "build_properties": ["Sts2GameVersion=v0.114.0", "Sts2GameDir"],
        }, indent=2) + "\n", encoding="utf-8")
        print("Engine diagnosis resumed. Existing copy and original failure preserved. PID:", process.pid, flush=True)
        time.sleep(2)
        if process.poll() is not None:
            status(job)
            if process.returncode:
                raise SystemExit(process.returncode)


def main():
    base = Path.home() / "Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
    job = base / "entity-reseed-engine-diagnostic-v1"
    if len(sys.argv) != 2 or sys.argv[1] not in ("Launch", "Status"):
        raise SystemExit("Usage: python -u - Launch|Status")
    if sys.argv[1] == "Status":
        status(job)
    else:
        launch(base, job)


if __name__ == "__main__":
    main()
