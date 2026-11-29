param(
    [ValidateSet('Start', 'Status', 'Fetch')]
    [string]$Mode = 'Start'
)

$ErrorActionPreference = 'Stop'
$server = 'user@server.example'
$port = 22
$job = 'Desktop/sts2-rl/data/runs/ppo-parallel-50m'
$run = 'picker-holdout-w1f6-1024'
$options = @('-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12',
             '-o', 'BatchMode=no', '-o', 'PubkeyAuthentication=no',
             '-o', 'PreferredAuthentications=keyboard-interactive,password')

if ($Mode -eq 'Fetch') {
    $destination = Join-Path $PSScriptRoot $run
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    & scp -P $port @options "${server}:$job/$run/summary.json" "${server}:$job/$run/rows.json" $destination
    if ($LASTEXITCODE -ne 0) { throw "Download failed. Check -Mode Status (exit $LASTEXITCODE)." }
    Write-Output "Results saved to $destination"
    return
}

if ($Mode -eq 'Status') {
    $remote = @'
set -euo pipefail
out="$HOME/__JOB__/__RUN__"
if [[ -s "$out/summary.json" ]]; then
  cat "$out/summary.json"
elif [[ -f "$out/run.log" ]]; then
  if [[ -s "$out/worker.pid" ]] && kill -0 "$(cat "$out/worker.pid")" 2>/dev/null; then
    echo "Running"
  else
    echo "Incomplete; start the script again to resume at the last saved batch."
  fi
  tail -n 12 "$out/run.log"
else
  echo "Holdout has not started."
fi
'@
    $remote = $remote.Replace('__JOB__', $job).Replace('__RUN__', $run).Replace("`r`n", "`n")
    & ssh -p $port @options $server "bash -c '$remote'"
    if ($LASTEXITCODE -ne 0) { throw "Status check failed (exit $LASTEXITCODE)." }
    return
}

$driver = @'
"""Independent, paired whole-run check of the three frozen picker policies."""
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from train_reward_ppo import Engines, load_policy, rollout, write_json


COUNT, LANES = 1024, 4
PREFIX = "W1F6"
ARMS = ("baseline", "teacher_warm", "reward_ppo")
EXPECTED = {
    "act1_act2": "eab242cf635c5aa18cab8276b67aae9b33153da7f35e625b1019fee2a620598a",
    "act3": "cac90850797de69f0d89e5d460e0c6e6db49d75f41ccc79109de31e2fc6c2242",
    "teacher_warm": "c36bc2f2bc166293411c8b718c4a3ab11a5be9834ebe16e6fad5b3774dd5360a",
    "reward_ppo": "09d565fa230d5af35c43c8a5f83dda8996a30ae96c7090fcbdb3cff3657d904c",
}
ENDPOINTS = {
    "wins": lambda row: row["outcome"] == "won",
    "act2": lambda row: row["act"] >= 1,
    "act3": lambda row: row["act"] >= 2,
    "boss_entries": lambda row: row["boss_entry"] is not None,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_batch(batch, seeds):
    if set(batch) != set(ARMS):
        raise ValueError("Batch is missing a policy arm")
    for rows in batch.values():
        if [row["seed"] for row in rows] != seeds:
            raise ValueError("Batch seeds do not match the holdout")
        if any(row["outcome"] not in ("won", "lost") for row in rows):
            raise ValueError("Incomplete game in a saved batch")


def paired(rows, a, b, endpoint):
    gained = lost = 0
    for left, right in zip(rows[a], rows[b], strict=True):
        if left["seed"] != right["seed"]:
            raise ValueError("Paired seeds differ")
        before, after = endpoint(left), endpoint(right)
        gained += after and not before
        lost += before and not after
    discordant = gained + lost
    p = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(gained, lost) + 1)) / (1 << discordant))
    return dict(gained=gained, lost=lost, delta_pp=round(100 * (gained - lost) / len(rows[a]), 4),
                exact_p_two_sided=p)


def main():
    job, out, upstream, game_bin, dotnet = map(Path, sys.argv[1:])
    package = Path.cwd()
    paths = {
        "act1_act2": package / "student-00000016.pt",
        "act3": package / "student-00001536.pt",
        "teacher_warm": job / "replay-d8ff88a3b81c/reward-teacher-warm.pt",
        "reward_ppo": job / "reward/student.pt",
    }
    seeds = [f"{PREFIX}{i:05X}" for i in range(COUNT)]
    for name, path in paths.items():
        if file_hash(path) != EXPECTED[name]:
            raise ValueError(f"{name} checkpoint did not match the frozen experiment: {path}")

    if (upstream / "engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise ValueError("Expected the original v0.114.0 engine")
    os.environ["STS2_GAME_DIR"] = str(game_bin.resolve(strict=True))
    os.environ["ALPHADEFECT_DOTNET"] = str(dotnet.resolve(strict=True))
    sys.path.insert(0, str(upstream / "python"))
    vocab_path = upstream / "engine/catalog/vocab.txt"
    vocab = file_hash(vocab_path)
    labels = list(dict.fromkeys(line for line in vocab_path.read_text(encoding="utf-8-sig").splitlines() if line))
    engine = upstream / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    torch.set_num_threads(1)
    device = torch.device("cuda")
    manifest = dict(seeds=seeds, checkpoints=EXPECTED, vocab_sha256=vocab,
                    engine_sha256=file_hash(engine), game_version="v0.114.0",
                    device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                    engine_lanes=LANES, decoding="greedy", main_endpoint="whole_run_win",
                    main_comparison="reward_ppo_minus_teacher_warm")
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if manifest != read_json(manifest_path):
            raise ValueError("The seed list or replay configuration changed since the saved batches")
    else:
        write_json(manifest_path, manifest)

    frozen, specialist, warm, reward = [load_policy(path, vocab).to(device).eval() for path in paths.values()]
    policies = dict(zip(ARMS, (None, warm, reward), strict=True))
    all_rows = {arm: [] for arm in ARMS}
    batches = out / "batches"
    batches.mkdir(exist_ok=True)
    with Engines(SimpleNamespace(out=out, engine_timeout=45), "holdout", LANES) as engines:
        for offset in range(0, COUNT, LANES):
            group = seeds[offset:offset + LANES]
            path = batches / f"{offset:04d}.json"
            if path.exists():
                batch = read_json(path)
            else:
                batch = {}
                for arm, picker in policies.items():
                    try:
                        _, batch[arm] = rollout(engines, group, frozen, specialist, picker, None, labels, device, None)
                    except Exception as error:
                        raise RuntimeError(f"{arm}, batch {offset}, seeds {group}") from error
            validate_batch(batch, group)
            if not path.exists():
                write_json(path, batch)
            for arm in ARMS:
                all_rows[arm].extend(batch[arm])
            if (offset + len(group)) % 64 == 0:
                print(f"PROGRESS {offset + len(group)}/{COUNT} paired seeds", flush=True)

    comparisons = {}
    for a, b in (("baseline", "teacher_warm"), ("baseline", "reward_ppo"), ("teacher_warm", "reward_ppo")):
        comparisons[f"{b}_minus_{a}"] = {
            name: paired(all_rows, a, b, ENDPOINTS[name]) for name in ("wins", "boss_entries")
        }
    arms = {arm: {name: sum(map(endpoint, rows)) for name, endpoint in ENDPOINTS.items()}
            for arm, rows in all_rows.items()}
    summary = dict(paired_seeds=COUNT, primary="reward_ppo_minus_teacher_warm.wins", arms=arms, comparisons=comparisons)
    write_json(out / "rows.json", dict(manifest=manifest, arms=all_rows))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
'@

$id = [Guid]::NewGuid().ToString('N').Substring(0, 12)
$file = "holdout-driver-$id.py"
$local = Join-Path ([System.IO.Path]::GetTempPath()) $file
[System.IO.File]::WriteAllText($local, $driver, [System.Text.UTF8Encoding]::new($false))
try {
    & scp -P $port @options $local "${server}:$job/$file"
    if ($LASTEXITCODE -ne 0) { throw "Upload failed (exit $LASTEXITCODE)." }
} finally {
    Remove-Item -LiteralPath $local -ErrorAction SilentlyContinue
}

$remote = @'
set -euo pipefail
repo="$HOME/Desktop/sts2-rl"
job="$HOME/__JOB__"
out="$job/__RUN__"
upstream="$HOME/game-bin/game-v0.114.0"
game_bin="$HOME/game-bin/game-bin"
dotnet="$HOME/.dotnet/dotnet"
py="$repo/.venv-ppo/bin/python"
for candidate in "$job"/payload-*; do
  if [[ -f "$candidate/train_reward_ppo.py" ]] && (cd "$candidate" && sha256sum --check --status SHA256SUMS); then
    payload="$candidate"
    break
  fi
done
test -n "${payload:-}"
test -f "$job/replay-d8ff88a3b81c/reward-teacher-warm.pt"
test -f "$job/reward/student.pt"
test -x "$py"
test -x "$dotnet"
mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9
if [[ -s "$out/summary.json" ]]; then
  echo "Holdout is already complete."
  exit 0
fi
if [[ -s "$out/worker.pid" ]] && kill -0 "$(cat "$out/worker.pid")" 2>/dev/null; then
  echo "Holdout is already running."
  exit 0
fi
cd "$payload"
export PYTHONPATH="$payload" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup flock -n "$out/worker.lock" "$py" -u "$job/__FILE__" "$job" "$out" "$upstream" "$game_bin" "$dotnet" \
  9>&- </dev/null >>"$out/run.log" 2>&1 &
printf "%s\n" "$!" > "$out/worker.pid"
printf "Holdout started. PID %s, log %s\n" "$!" "$out/run.log"
'@
$remote = $remote.Replace('__JOB__', $job).Replace('__RUN__', $run).Replace('__FILE__', $file).Replace("`r`n", "`n")
& ssh -p $port @options $server "bash -c '$remote'"
if ($LASTEXITCODE -ne 0) { throw "Holdout launch failed (exit $LASTEXITCODE)." }
