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
             "sts2_rl/env.py", "sts2_rl/legal_actions.py", "sts2_rl/online_ppo.py", "sts2_rl/student.py"):
    FILES[name] = REPO / name


def main():
    archive = HERE / ("picker-6h-ablations.zip" if "--ablations" in sys.argv[1:] else "picker-6h.zip")
    partial = archive.with_suffix(".part")
    checksums = []
    with ZipFile(partial, "w", compression=ZIP_DEFLATED) as bundle:
        for name, path in FILES.items():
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
