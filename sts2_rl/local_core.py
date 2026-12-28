"""Decoupled v0.115.0 local runtime, model I/O, stable inference, and paired stats.

Preserves all frozen historical scripts and archives untouched while giving new
experiments a clean, self-contained core under `sts2_rl/`.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .entity_student import EntityStudent, PublicPosition, RAW_SCHEMA, collate_public, public_position
from .stall_guard import CombatStallGuard


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "data/runs"
RUNTIME = RUNS / "local-runtime"
UPSTREAM = RUNTIME / "upstream/game-v0.115.0"
GAME_BIN = RUNTIME / "game-bin"
PAYLOAD = RUNS / "ppo-picker-6h-20261129/local-entity-architecture-payload-v1"
TEACHER_PATH = PAYLOAD / "ironclad_ema_v24782.pt"
VOCAB_PATH = UPSTREAM / "engine/catalog/vocab.txt"
OLD_VOCAB_PATH = RUNTIME / "upstream/game-v0.114.0/engine/catalog/vocab.txt"
A3_SOURCE = RUNS / "local-a3-v115-train-gpu"

G2_PATH = RUNS / "ppo-picker-6h-20261129/entity-project-ar13-v1/run/G2.pt"
ACT1_BOSS_PATH = RUNS / "local-g2-v115-act1-boss-distill-v1/training/Act1Boss.pt"
ACT2_BOSS_PATH = RUNS / "local-g2-v115-act2-boss-distill-v1/training/Act2Boss.pt"
ACT3_BOSS_PATH = RUNS / "local-g2-v115-boss-distill-v1/training/Boss.pt"
ELITE_PATH = RUNS / "local-g2-v115-elite-distill-v1/training/Elite.pt"
UNIFIED_MODEL_PATH = RUNS / "local-unified-v115-v1/training-128x4/Unified-128x4.pt"

V115_GAME_SHA = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
V115_ENGINE_SHA = "61c6db95c03d5e450fd48f7f4e10439372e22d9450b1602f69dfce57df031535"
V115_VOCAB_SHA = "8be1a9926206798344896d5830ff55dc54200ca1d67a7c9794dd6119a5890903"
UNIFIED_MODEL_SHA = "8237a1649dbc85c62625db7bfa0d93bddfc09c281a10fe9583ecb12d5c347155"

OLD_VOCAB_SHA = "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a"
TEACHER_SHA = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"
G2_SHA = "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce"
ACT1_BOSS_SHA = "dd825d4bc8194913d20946c26236edab3d3706cc9a72765372f82e714c1fe280"
ACT2_BOSS_SHA = "14b8c4494fe795464a60c26dae493a484b55040892e819136e22df1e11b74d60"
ACT3_BOSS_SHA = "93f014bc76032788e01cfc4cdab7a82c563278b52120bcfd61dc0a2c1a37e478"
ELITE_SHA = "937fbe74287a9676631a74a909fa30e79c60b76f651974fee7aa07c1bce32eb2"
NEW_POWER_NAME = "POWER.MOCK_AFTER_CARD_DRAWN_POWER"

NORMAL_OUTCOMES = {"won", "lost"}
TOLERANCE = 1e-4


def file_sha256(path: Path) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_bytes(path: Path, write_fn) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write_fn(tmp)
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                import time
                time.sleep(0.01 * (2 ** attempt))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_json(path: Path, payload) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, lambda p: p.write_text(text, encoding="utf-8"))


def save_pt(path: Path, blob) -> None:
    atomic_write_bytes(path, lambda p: torch.save(blob, p))


def bind_manifest(out_dir: Path, plan: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.json"
    normalized = json.loads(json.dumps(plan))
    if manifest.exists():
        if read_json(manifest) != normalized:
            raise ValueError(
                f"Manifest mismatch in {out_dir}. Preserve existing archive and use a new directory."
            )
    elif any(p.name != ".training.lock" for p in out_dir.iterdir()):
        raise ValueError(f"Unidentified files already present in {out_dir}")
    else:
        write_json(manifest, normalized)


@contextmanager
def run_lock(out_dir: Path):
    """Cross-process exclusive lock on `<out_dir>/.training.lock` (byte 0 on Windows)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".training.lock"
    f = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            if f.tell() == 0 and lock_path.stat().st_size == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()


@contextmanager
def managed_run(out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(out_dir):
        try:
            yield
        except BaseException as exc:
            prog = out_dir / "progress.json"
            if prog.exists() and not (out_dir / "summary.json").exists():
                status = "paused" if isinstance(exc, KeyboardInterrupt) else "failed"
                write_json(prog, dict(read_json(prog), status=status))
            raise


def write_progress(out_dir: Path, phase: str, completed: int, planned: int, status: str = "running") -> None:
    write_json(
        out_dir / "progress.json",
        dict(status=status, phase=phase, completed=int(completed), planned=int(planned)),
    )


def verify_gpu() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/HIP GPU available")
    x = torch.full((64, 64), 0.125, device="cuda", requires_grad=True)
    y = x @ x
    y.sum().backward()
    if not (torch.all(y == 1).item() and torch.all(x.grad == 16).item()):
        raise RuntimeError("GPU matrix product or gradient verification failed")
    return f"{torch.cuda.get_device_name(0)} / torch {torch.__version__}"


def _find_dotnet() -> str:
    env_dotnet = os.environ.get("ALPHADEFECT_DOTNET")
    if env_dotnet and Path(env_dotnet).is_file():
        return str(Path(env_dotnet).resolve(strict=True))
    found = shutil.which("dotnet") or shutil.which("dotnet.exe")
    if found:
        return str(Path(found).resolve(strict=True))
    for cand in (Path.home() / ".dotnet/dotnet", Path.home() / ".dotnet/dotnet.exe"):
        if cand.is_file():
            return str(cand.resolve(strict=True))
    raise FileNotFoundError("Could not locate dotnet executable (checked ALPHADEFECT_DOTNET, PATH, ~/.dotnet/dotnet)")


def _sync_runtimeconfig(engine_dll: Path) -> None:
    """Rewrite baked Windows/host paths in Sts2Headless.runtimeconfig.json when relocated."""
    rc_path = engine_dll.with_suffix(".runtimeconfig.json")
    if not rc_path.exists():
        return
    cfg = read_json(rc_path)
    props = cfg.get("runtimeOptions", {}).get("configProperties")
    if not isinstance(props, dict):
        return
    desired = {
        "Sts2GameDir": str(GAME_BIN.resolve()),
        "Sts2Vocab": str(VOCAB_PATH.resolve()),
        "Sts2NoDownsideRelics": str((UPSTREAM / "engine/catalog/no_downside_relics.txt").resolve()),
    }
    changed = False
    for key, target in desired.items():
        cur = props.get(key)
        if not isinstance(cur, str) or not Path(cur).exists():
            props[key] = target
            changed = True
    if changed:
        write_json(rc_path, cfg)


def setup_v115_runtime(
    device: str = "cuda",
    *,
    engine_timeout: int = 45,
    envs: int = 32,
    require_exact_engine_sha: bool = True,
) -> tuple[SimpleNamespace, dict]:
    """Configure environment for the verified v0.115.0 headless runtime (Windows or Linux)."""
    a3_manifest_path = A3_SOURCE / "manifest.json"
    if a3_manifest_path.exists():
        manifest = read_json(a3_manifest_path)
        exp_game = manifest["game_sha256"]
        exp_engine = manifest["engine_sha256"]
        exp_vocab = manifest["vocab_sha256"]
    else:
        exp_game, exp_engine, exp_vocab = V115_GAME_SHA, V115_ENGINE_SHA, V115_VOCAB_SHA

    dll = GAME_BIN / "sts2.dll"
    engine_dll = UPSTREAM / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    actual_game = file_sha256(dll)
    actual_engine = file_sha256(engine_dll)
    actual_vocab = file_sha256(VOCAB_PATH)
    if (
        (UPSTREAM / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.115.0"
        or actual_game != exp_game
        or actual_vocab != exp_vocab
        or (require_exact_engine_sha and actual_engine != exp_engine)
    ):
        raise ValueError("v0.115.0 runtime differs from verified baseline")
    _sync_runtimeconfig(engine_dll)
    dotnet = _find_dotnet()
    os.environ.update(
        STS2_GAME_DIR=str(GAME_BIN),
        ALPHADEFECT_DOTNET=dotnet,
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
    )
    if os.name == "nt":
        tmp = RUNTIME / "tmp"
        tmp.mkdir(exist_ok=True)
        os.environ.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    for path in (str(UPSTREAM / "tools"), str(UPSTREAM / "python")):
        if path not in sys.path:
            sys.path.insert(0, path)
    torch.set_num_threads(4)
    gpu_info = verify_gpu() if device == "cuda" else "cpu"
    args = SimpleNamespace(
        upstream=UPSTREAM,
        game_bin=GAME_BIN,
        dotnet=Path(dotnet),
        teacher=TEACHER_PATH,
        student_device=device,
        teacher_device=device,
        engine_timeout=engine_timeout,
        envs=envs,
        audit_count=4,
        deadline=None,
    )
    info = dict(
        game="v0.115.0",
        vocab_sha256=actual_vocab,
        game_sha256=actual_game,
        engine_sha256=actual_engine,
        protocol_sha256=file_sha256(UPSTREAM / "python/sts2env/protocol.py"),
        torch_version=str(torch.__version__),
        device=device,
        gpu_info=gpu_info,
    )
    return args, info


def migrate_v114_vocab_row(model: EntityStudent) -> int:
    text = OLD_VOCAB_PATH.read_text(encoding="utf-8")
    old_hash = sha256(text.replace("\n", "\r\n").encode()).hexdigest()
    keys = text.splitlines()
    new_keys = VOCAB_PATH.read_text(encoding="utf-8").splitlines()
    if old_hash != OLD_VOCAB_SHA or new_keys != keys + [NEW_POWER_NAME] or len(keys) >= model.id_emb.num_embeddings:
        raise ValueError("Unexpected format-28 vocabulary migration")
    with torch.no_grad():
        model.id_emb.weight[len(keys)].zero_()
    return len(keys)


def load_entity_checkpoint(
    path: Path,
    *,
    expected_sha: str | None = None,
    vocab_sha: str | None = None,
    expected_arm: str | None = None,
) -> tuple[EntityStudent, dict]:
    """Load an EntityStudent checkpoint of arbitrary width and layer count."""
    path = Path(path)
    if expected_sha is not None and file_sha256(path) != expected_sha:
        raise ValueError(f"SHA256 mismatch for {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("schema") != RAW_SCHEMA:
        raise ValueError(f"Unsupported schema in {path}: {ck.get('schema')}")
    if expected_arm is not None and ck.get("arm") != expected_arm:
        raise ValueError(f"Unexpected arm in {path}: {ck.get('arm')}")
    if vocab_sha is not None and ck.get("vocab_sha256") != vocab_sha:
        raise ValueError(f"Vocabulary mismatch in {path}")
    model = EntityStudent(
        ck["architecture"],
        width=int(ck["width"]),
        layers=int(ck["layers"]),
    )
    model.load_state_dict(ck["state"], strict=True)
    model.eval().requires_grad_(False)
    return model, ck


def save_entity_checkpoint(path: Path, model: EntityStudent, meta: dict) -> str:
    payload = dict(
        schema=RAW_SCHEMA,
        architecture=model.architecture,
        width=int(model.width),
        layers=int(model.layers),
        parameters=int(sum(p.numel() for p in model.parameters())),
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        **meta,
    )
    save_pt(path, payload)
    return file_sha256(path)


def decide_band(values: np.ndarray, tolerance: float = TOLERANCE) -> tuple[np.ndarray, np.ndarray]:
    """Stable band-greedy selection matching `scripts/stable_g2.py`."""
    gap = values.max(axis=1, keepdims=True) - values
    if np.isnan(gap).any():
        raise ValueError("Nonfinite greedy scores or empty legal set")
    choices = (gap <= tolerance).argmax(axis=1)
    borderline = ((gap >= tolerance / 2) & (gap <= 1.5 * tolerance)).any(axis=1)
    return choices, borderline


@torch.inference_mode()
def score_positions(model: EntityStudent, positions: list[PublicPosition], device: str | torch.device) -> np.ndarray:
    batch = tuple(t.to(device) for t in collate_public(positions))
    return model(*batch).cpu().numpy()


@torch.inference_mode()
def stable_greedy_select(
    model: EntityStudent,
    positions: list[PublicPosition],
    *,
    obs_list: list | None = None,
    guards: list[CombatStallGuard | None] | None = None,
    tolerance: float = TOLERANCE,
    counters: Counter | None = None,
) -> tuple[list[int], list[int], list[str | None]]:
    """Run batch-invariant greedy selection with optional per-lane StallGuard.

    Returns `(chosen_actions, raw_actions, triggers)`.
    """
    device = next(model.parameters()).device
    scores = score_positions(model, positions, device)
    raw_choices, borderline = decide_band(scores, tolerance)
    for i in np.flatnonzero(borderline):
        one = score_positions(model, [positions[i]], device)
        scores[i, : one.shape[1]] = one[0]
        raw_choices[i] = decide_band(one, tolerance)[0][0]
    if counters is not None:
        counters["rescored"] += int(borderline.sum())

    chosen = raw_choices.tolist()
    raw = raw_choices.tolist()
    triggers: list[str | None] = [None] * len(positions)
    if guards is not None:
        if obs_list is None or len(obs_list) != len(positions) or len(guards) != len(positions):
            raise ValueError("obs_list and guards must match positions length")
        for i, (obs, guard) in enumerate(zip(obs_list, guards, strict=True)):
            if guard is None:
                continue
            n = int(obs.num_actions)
            row = scores[i, :n]
            adjusted, mode = guard.filter_scores(obs, row)
            if mode is not None:
                c, border = decide_band(adjusted[None, :], tolerance)
                if border[0]:
                    one = score_positions(model, [positions[i]], device)[0, :n]
                    adjusted, mode = guard.filter_scores(obs, one)
                    c, _ = decide_band(adjusted[None, :], tolerance)
                chosen[i] = int(c[0])
                triggers[i] = mode
    return chosen, raw, triggers


def is_boss_combat(obs) -> bool:
    return bool(obs.in_combat) and int(obs.tok_feats[0, 14]) == 3


def is_elite_combat(obs) -> bool:
    return bool(obs.in_combat) and int(obs.tok_feats[0, 14]) == 2


def load_frozen_three_boss_baseline(device: str = "cuda", *, include_elite: bool = False) -> tuple[list[EntityStudent], dict]:
    """Load the verified frozen G2 + 3 Act Boss students (and optional Elite)."""
    vocab_sha = file_sha256(VOCAB_PATH)
    g2, g2_ck = load_entity_checkpoint(G2_PATH, expected_sha=G2_SHA, vocab_sha=OLD_VOCAB_SHA, expected_arm="G2")
    migrate_v114_vocab_row(g2)
    act1, a1_ck = load_entity_checkpoint(ACT1_BOSS_PATH, expected_sha=ACT1_BOSS_SHA, vocab_sha=vocab_sha, expected_arm="Act1Boss")
    act2, a2_ck = load_entity_checkpoint(ACT2_BOSS_PATH, expected_sha=ACT2_BOSS_SHA, vocab_sha=vocab_sha, expected_arm="Act2Boss")
    act3, a3_ck = load_entity_checkpoint(ACT3_BOSS_PATH, expected_sha=ACT3_BOSS_SHA, vocab_sha=vocab_sha, expected_arm="Boss")
    models = [m.to(device).eval().requires_grad_(False) for m in (g2, act1, act2, act3)]
    meta = dict(
        weights=dict(G2=G2_SHA, Act1Boss=ACT1_BOSS_SHA, Act2Boss=ACT2_BOSS_SHA, Boss=ACT3_BOSS_SHA),
        checkpoints=dict(G2=g2_ck, Act1Boss=a1_ck, Act2Boss=a2_ck, Boss=a3_ck),
    )
    if include_elite:
        elite, el_ck = load_entity_checkpoint(ELITE_PATH, expected_sha=ELITE_SHA, vocab_sha=vocab_sha, expected_arm="Elite")
        models.append(elite.to(device).eval().requires_grad_(False))
        meta["weights"]["Elite"] = ELITE_SHA
        meta["checkpoints"]["Elite"] = el_ck
    return models, meta


def route_three_boss(obs, *, use_elite: bool = False) -> int:
    """Return index into `[G2, Act1Boss, Act2Boss, Act3Boss (, Elite)]`."""
    if is_boss_combat(obs):
        return int(obs.act) + 1
    if use_elite and is_elite_combat(obs) and int(obs.act) in (0, 1):
        return 4
    return 0


def exact_two_sided_sign_p(gained: int, lost: int) -> float:
    """Exact two-sided binomial (McNemar) p-value on discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    # Sum binomial probabilities in log-space for numerical stability at large n.
    log_half = -n * math.log(2.0)
    log_fact = math.lgamma(n + 1)
    tail = sum(
        math.exp(log_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def paired_effect(diffs: list[int], total_pairs: int) -> dict:
    """Paired binary outcome statistics with approx 95% CI and exact McNemar p."""
    n = len(diffs)
    unknown = total_pairs - n
    gained = sum(1 for d in diffs if d > 0)
    lost = sum(1 for d in diffs if d < 0)
    if n == 0:
        return dict(
            complete_pairs=0,
            unknown_pairs=unknown,
            gained=0,
            lost=0,
            net=0,
            delta_pp=0.0,
            ci95_pp=[0.0, 0.0],
            exact_p_two_sided=1.0,
        )
    mean_d = (gained - lost) / n
    var = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return dict(
        complete_pairs=n,
        unknown_pairs=unknown,
        gained=gained,
        lost=lost,
        net=gained - lost,
        delta_pp=100.0 * mean_d,
        ci95_pp=[100.0 * (mean_d - 1.96 * se), 100.0 * (mean_d + 1.96 * se)],
        exact_p_two_sided=exact_two_sided_sign_p(gained, lost),
    )


def paired_win_summary(rows: list[dict], control: str, treatment: str) -> dict:
    """Compute paired win stats + sensitivity bounds for truncated/failed pairs."""
    valid = [r for r in rows if r[control] in NORMAL_OUTCOMES and r[treatment] in NORMAL_OUTCOMES]
    diffs = [int(r[treatment] == "won") - int(r[control] == "won") for r in valid]
    out = paired_effect(diffs, len(rows))
    out["control"] = sum(r[control] == "won" for r in valid)
    out["treatment"] = sum(r[treatment] == "won" for r in valid)
    out["control_rate_pp"] = 100.0 * out["control"] / len(valid) if valid else 0.0
    out["treatment_rate_pp"] = 100.0 * out["treatment"] / len(valid) if valid else 0.0
    # Worst/best net-win sensitivity bounds over incomplete pairs.
    min_net = out["net"]
    max_net = out["net"]
    for r in rows:
        c_ok = r[control] in NORMAL_OUTCOMES
        t_ok = r[treatment] in NORMAL_OUTCOMES
        if c_ok and t_ok:
            continue
        c_vals = [int(r[control] == "won")] if c_ok else [0, 1]
        t_vals = [int(r[treatment] == "won")] if t_ok else [0, 1]
        pair_diffs = [t - c for t in t_vals for c in c_vals]
        min_net += min(pair_diffs)
        max_net += max(pair_diffs)
    out["net_bounds"] = [min_net, max_net]
    return out


def historical_seed_set() -> set[str]:
    """Gather all seeds ever used across G2, A3, and local v0.115.0 studies."""
    seeds: set[str] = set()
    # Checkpoint seed histories (includes AR1..AR13 + Boss/Elite train/val seeds).
    for path in (G2_PATH, ACT1_BOSS_PATH, ACT2_BOSS_PATH, ACT3_BOSS_PATH, ELITE_PATH):
        if path.exists():
            ck = torch.load(path, map_location="cpu", weights_only=True)
            seeds.update(ck.get("train_seeds", ()))
            seeds.update(ck.get("validation_seeds", ()))
    a3_ds = A3_SOURCE / "dataset.json"
    if a3_ds.exists():
        ds = read_json(a3_ds)
        seeds.update(ds.get("train_seeds", ()))
        seeds.update(ds.get("validation_seeds", ()))
    # Known local v0.115.0 evaluation / training / confirmation prefixes.
    prefix_counts = (
        ("ARLTE", 256),
        ("LGPT", 64),
        ("LGRA", 4), ("LGRC", 128), ("LGRT", 384), ("LGRE", 512),
        ("LGCE", 2048),
        ("LGAT", 512), ("LGAE", 512), ("LGSN", 512),
        ("LGBC", 1024), ("LGBE", 2048), ("LGDE", 512), ("LGVE", 4096),
        ("LZBT", 2048), ("LZBV", 256), ("LZBE", 2048), ("LZCE", 4096),
        ("LZPE", 4096), ("LZHE", 2048),
        ("LZDT", 2048), ("LZDV", 256), ("LZDE", 2048), ("LZEC", 4096),
        ("LZFT", 2048), ("LZFV", 256), ("LZFE", 2048), ("LZFC", 4096),
        ("LZQE", 2048),
        ("LZJT", 1024), ("LZJV", 128), ("LZJE", 2048), ("LZJC", 4096),
    )
    for prefix, count in prefix_counts:
        seeds.update(f"{prefix}{i:06X}" for i in range(count))
    return seeds


def assert_disjoint_seeds(*groups: list[str] | set[str]) -> None:
    seen: set[str] = set()
    for group in groups:
        g = set(group)
        overlap = seen & g
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(f"Seed overlap detected ({len(overlap)} seeds), e.g. {sample}")
        seen |= g


def verify_utf8_no_nul(path: Path) -> None:
    raw = Path(path).read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"NUL byte found in {path}")
    raw.decode("utf-8")
