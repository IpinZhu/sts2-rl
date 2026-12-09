"""Build and checksum the standalone server payload."""

from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ACT3 = HERE.parent / "ppo-act3-specialist-overnight-20261129"
PREVIOUS = HERE.parent / "ppo-parallel-50m"
FILES = {
    "launch.sh": HERE / "launch.sh",
    "picker.py": HERE / "picker.py",
    "ablation_report.py": HERE / "ablation_report.py",
    "train_boss_ppo.py": HERE.parent / "ppo-boss-curriculum-1h/train_boss_ppo.py",
    "student-00000016.pt": ACT3 / "package/student-00000016.pt",
    "student-00001536.pt": ACT3 / "train/policies/student-00001536.pt",
    "reward-teacher-warm.pt": PREVIOUS / "replay-d8ff88a3b81c/reward-teacher-warm.pt",
}
for name in ("scripts/train_alphadefect_ppo.py", "sts2_rl/__init__.py", "sts2_rl/client.py",
             "sts2_rl/env.py", "sts2_rl/legal_actions.py", "sts2_rl/online_ppo.py", "sts2_rl/student.py",
             "sts2_rl/teacher_replay.py"):
    FILES[name] = REPO / name


def main():
    dual = "--dual-clock" in sys.argv[1:]
    entity = "--entity-architecture" in sys.argv[1:]
    guidance = "--teacher-guidance" in sys.argv[1:] or entity
    archive = HERE / ("entity-architecture.zip" if entity else "teacher-guidance.zip" if guidance else "dual-clock-suite.zip" if dual else
                      "picker-6h-ablations.zip" if "--ablations" in sys.argv[1:] else "picker-6h.zip")
    files = FILES
    if dual or guidance:
        files = {name: path for name, path in FILES.items()
                 if name.startswith(("scripts/", "sts2_rl/")) or name == "student-00000016.pt"}
        files["scripts/study_dual_clock_ppo.py"] = REPO / "scripts/study_dual_clock_ppo.py"
        if sha256(files["student-00000016.pt"].read_bytes()).hexdigest() != (
            "eab242cf635c5aa18cab8276b67aae9b33153da7f35e625b1019fee2a620598a"
        ):
            raise ValueError("The frozen #16 checkpoint differs")
    if guidance:
        if "--teacher-checkpoint" not in sys.argv[1:]:
            raise ValueError("Specify the frozen teacher with --teacher-checkpoint PATH")
        teacher = Path(sys.argv[sys.argv.index("--teacher-checkpoint") + 1]).resolve(strict=True)
        if sha256(teacher.read_bytes()).hexdigest() != (
            "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"
        ):
            raise ValueError("The frozen teacher checkpoint differs")
        files["ironclad_ema_v24782.pt"] = teacher
        files["scripts/study_teacher_guidance.py"] = REPO / "scripts/study_teacher_guidance.py"
    if entity:
        files["scripts/study_entity_architecture.py"] = REPO / "scripts/study_entity_architecture.py"
        files["sts2_rl/entity_student.py"] = REPO / "sts2_rl/entity_student.py"
    partial = archive.with_suffix(".part")
    checksums = []
    with ZipFile(partial, "w", compression=ZIP_DEFLATED) as bundle:
        for name, path in files.items():
            data = path.read_bytes()
            if path.suffix != ".pt":
                data.decode("utf-8")
                if b"\0" in data:
                    raise ValueError(f"NUL in {path}")
                data = data.replace(b"\r\n", b"\n").rstrip() + b"\n"
            bundle.writestr(name, data)
            checksums.append(f"{sha256(data).hexdigest()}  {name}\n")
        bundle.writestr("SHA256SUMS", "".join(checksums))
    partial.replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
