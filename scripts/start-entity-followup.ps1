param(
    [ValidateSet('Confirm','ConfirmStatus','ConfirmPackage','Dagger','DaggerStatus','DaggerPackage','DaggerQualified','DaggerQualifiedStatus','DaggerQualifiedPackage','DaggerConfirm','DaggerConfirmStatus','DaggerConfirmPackage')]
    [string]$Mode = 'Confirm',
    [switch]$Password,
    [ValidateRange(1,24)][int]$MaxHours = 6,
    [ValidateRange(1,8)][int]$Envs = 4,
    [ValidateRange(1,32768)][int]$ConfirmSeeds = 2048,
    [ValidateRange(1,32768)][int]$DaggerEvalSeeds = 512,
    [ValidateRange(1,4096)][int]$CollectSeeds = 128,
    [ValidateRange(1,1024)][int]$ValidationSeeds = 32,
    [ValidateRange(1,100000)][int]$FitUpdates = 4096,
    [ValidateRange(4,256)][int]$BatchSize = 64
)

$ErrorActionPreference = 'Stop'
if ($BatchSize % 4) { throw 'BatchSize must be divisible by four.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$server = 'user@server.example'
$port = 22
$dagger = $Mode -like 'Dagger*'
$qualified = $Mode -like 'DaggerQualified*'
$daggerConfirm = $Mode -like 'DaggerConfirm*'
$phase = if ($daggerConfirm) { 'dagger-confirm' } elseif ($dagger) { 'dagger' } else { 'confirm' }
$jobName = if ($daggerConfirm) { 'entity-dagger-confirm-ar4-v1' } elseif ($qualified) { 'entity-dagger-ar3-v4' } elseif ($dagger) { 'entity-dagger-ar3-v1' } else { 'entity-confirm-ar2-v1' }
$count = if ($dagger -and -not $daggerConfirm) { $DaggerEvalSeeds } else { $ConfirmSeeds }
$options = @('-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12')
if ($Password) {
    $options += @('-o', 'BatchMode=no', '-o', 'PubkeyAuthentication=no',
                  '-o', 'PreferredAuthentications=keyboard-interactive,password')
} else {
    $options += @('-i', (Join-Path $env:USERPROFILE '.ssh/id_ed25519'),
                  '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes')
}

if ($Mode -like '*Status') {
    $remote = @'
set -euo pipefail
job="$HOME/Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129/__JOB__"
if [[ ! -d "$job" ]]; then echo "Experiment has not started."; exit 0; fi
if [[ -f "$job/worker.lock" ]] && ! flock -n "$job/worker.lock" true; then
    echo "Experiment running"
    [[ ! -s "$job/run/progress.json" ]] || cat "$job/run/progress.json"
    [[ ! -s "$job/run.log" ]] || tail -n 12 "$job/run.log"
else
    echo "Experiment inactive"
    [[ ! -s "$job/run/progress.json" ]] || cat "$job/run/progress.json"
    if [[ -s "$job/run/summary.json" ]]; then cat "$job/run/summary.json"
    elif [[ -s "$job/run.log" ]]; then tail -n 40 "$job/run.log"; fi
fi
'@
    $remote = $remote.Replace('__JOB__', $jobName)
    $remote | & ssh -T -p $port @options $server "tr -d '\015' | bash -s"
    if ($LASTEXITCODE -ne 0) { throw "Reading $phase status failed ($LASTEXITCODE)." }
    return
}

$driverPath = Join-Path $repo 'scripts/study_entity_followup.py'
if ($daggerConfirm) {
    $driverPath = Join-Path $repo 'scripts/study_entity_dagger_confirm.py'
} elseif ($qualified) {
    $driverPath = Join-Path $repo 'data/runs/ppo-picker-6h-20261129/qualified-entity-driver.py'
    & (Join-Path $repo '.venv/Scripts/python.exe') (Join-Path $PSScriptRoot 'build_qualified_entity_driver.py') --out $driverPath
    if ($LASTEXITCODE -ne 0) { throw 'Building qualified entity driver failed.' }
}
$source = [Convert]::ToBase64String([IO.File]::ReadAllBytes($driverPath))
$hash = (Get-FileHash -LiteralPath $driverPath -Algorithm SHA256).Hash.ToLowerInvariant()
$remote = @'
#!/usr/bin/env bash
set -euo pipefail
base="$HOME/Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
source="$base/entity-architecture-ar1-v1/run"
job="$base/__JOB__"
python="$HOME/Desktop/sts2-rl/.venv-ppo/bin/python"
upstream="$HOME/game-bin/game-v0.114.0"
game_bin="$HOME/game-bin/game-bin"
dotnet="$HOME/.dotnet/dotnet"
[[ -x "$python" && -x "$dotnet" && -f "$game_bin/sts2.dll" && -s "$source/manifest.json" && -s "$source/summary.json" ]]
mkdir -p "$job"
exec 9>"$job/launch.lock"
flock -n 9 || { echo "Launch already in progress."; exit 0; }
if [[ "__QUALIFIED__" == yes ]]; then
    for prior in entity-dagger-ar3-v1 entity-dagger-ar3-v2 entity-dagger-ar3-v3 entity-reseed-engine-diagnostic-v1; do
        if [[ -f "$base/$prior/worker.lock" ]] && ! flock -n "$base/$prior/worker.lock" true; then
            echo "Refusing concurrent experiment: $prior" >&2
            exit 1
        fi
    done
    [[ -s "$base/entity-reseed-engine-diagnostic-v1/summary.json" ]]
fi
if [[ "__DAGGER_CONFIRM__" == yes ]]; then
    prior="$base/entity-dagger-ar3-v4"
    [[ -s "$prior/run/summary.json" ]] || { echo "AR3 v4 result missing." >&2; exit 1; }
    if [[ -f "$prior/worker.lock" ]] && ! flock -n "$prior/worker.lock" true; then
        echo "Wait for AR3 v4 to finish." >&2
        exit 1
    fi
fi
if ! flock -n "$job/worker.lock" true; then
    echo "Experiment already running."
    exit 0
fi
if [[ -s "$job/run/summary.json" ]] && grep -q '^  "status": "complete"' "$job/run/summary.json"; then
    echo "Experiment already complete."
    cat "$job/run/summary.json"
    exit 0
fi
payload=""
for candidate in "$base"/entity-architecture-ar1-v1/payload-*; do
    [[ -f "$candidate/SHA256SUMS" ]] || continue
    if "$python" -c 'import hashlib,json,pathlib,sys; m=json.load(open(sys.argv[1])); p=pathlib.Path(sys.argv[2]); sys.exit(0 if all((p/n).is_file() and hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in m["code_hashes"].items()) else 1)' "$source/manifest.json" "$candidate" && (cd "$candidate" && sha256sum --check --strict --status SHA256SUMS); then
        payload="$candidate"
        break
    fi
done
[[ -n "$payload" ]] || { echo "Verified AR1 payload not found." >&2; exit 1; }
driver="$job/driver-__HASH__.py"
if [[ ! -f "$driver" ]]; then
    printf '%s' '__SOURCE__' | base64 -d > "$driver.partial"
    printf '%s  %s\n' '__HASH__' "$driver.partial" | sha256sum --check --strict --status
    mv -- "$driver.partial" "$driver"
fi
printf '%s  %s\n' '__HASH__' "$driver" | sha256sum --check --strict --status
cd "$payload"
export PYTHONPATH="$payload" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" -c 'import torch; print(torch.cuda.get_device_name()); torch.zeros(1, device="cuda"); torch.cuda.synchronize()'
if [[ "__DAGGER_CONFIRM__" == yes ]]; then
    driver_args=(
        --source "$source" --dagger-source "$base/entity-dagger-ar3-v4/run" --payload "$payload"
        --upstream "$upstream" --game-bin "$game_bin" --dotnet "$dotnet"
        --out "$job/run" --student-device cuda --envs __ENVS__ --eval-count __COUNT__ --max-hours __HOURS__
    )
else
    driver_args=(
        --mode __PHASE__ --source "$source" --payload "$payload"
        --upstream "$upstream" --game-bin "$game_bin" --dotnet "$dotnet"
        --out "$job/run" --student-device cuda --envs __ENVS__ --eval-count __COUNT__
        --collect-count __COLLECT__ --validation-count __VALIDATION__
        --fit-updates __UPDATES__ --batch-size __BATCH__ --max-hours __HOURS__
    )
    if [[ "__QUALIFIED__" == yes ]]; then
        driver_args+=(--audit-diagnostic-summary "$base/entity-reseed-engine-diagnostic-v1/summary.json" --qualification-seeds 8)
    fi
fi
nohup flock -n "$job/worker.lock" "$python" -u "$driver" "${driver_args[@]}" 9>&- </dev/null >>"$job/run.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$job/worker.pid"
for ((i=0; i<20; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 40 "$job/run.log"; exit 1; fi
    if [[ -s "$job/run/manifest.json" ]] && ! flock -n "$job/worker.lock" true; then
        echo "Experiment running (PID $pid)."; exit 0
    fi
    sleep 1
done
echo "Experiment launched (PID $pid); initialization in progress."
'@
$remote = $remote.Replace('__JOB__', $jobName).Replace('__PHASE__', $phase).
    Replace('__QUALIFIED__', $(if ($qualified) { 'yes' } else { 'no' })).
    Replace('__DAGGER_CONFIRM__', $(if ($daggerConfirm) { 'yes' } else { 'no' })).
    Replace('__HASH__', $hash).Replace('__SOURCE__', $source).
    Replace('__ENVS__', [string]$Envs).Replace('__COUNT__', [string]$count).
    Replace('__COLLECT__', [string]$CollectSeeds).Replace('__VALIDATION__', [string]$ValidationSeeds).
    Replace('__UPDATES__', [string]$FitUpdates).Replace('__BATCH__', [string]$BatchSize).
    Replace('__HOURS__', [string]$MaxHours)
$launchPhase = if ($qualified) { 'dagger-qualified' } else { $phase }
$launchFile = Join-Path $repo "data/runs/ppo-picker-6h-20261129/entity-$launchPhase-launch.sh"
if ($remote -match '(?m)[ \t]\+[ \t]' -or $remote -match '__[A-Z_]+__') {
    throw 'Generated launch script contains stray patch tokens or unresolved placeholders.'
}
[IO.File]::WriteAllText($launchFile, ($remote -replace "`r`n", "`n") + "`n", [Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $launchFile"
if ($Mode -like '*Package') { return }
# A single SSH session: no SCP and no re-upload of the 44 MB model archive.
$remote | & ssh -T -p $port @options $server "tr -d '\015' | bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "Launching $phase failed ($LASTEXITCODE). Reuse $launchFile from the server desktop if SSH is blocked."
}
