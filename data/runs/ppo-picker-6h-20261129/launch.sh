#!/usr/bin/env bash
set -euo pipefail

payload=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
job=$(dirname -- "$payload")
if [[ -n "${2:-}" ]]; then job="$2"; fi
variant="${3:-reference}"
repo="$HOME/Desktop/sts2-rl"
python="$repo/.venv-ppo/bin/python"
upstream="$HOME/game-bin/game-v0.114.0"
game_bin="$HOME/game-bin/game-bin"
dotnet="$HOME/.dotnet/dotnet"

case "${1:-}" in
  launch-ablations)
    bash "$payload/launch.sh" launch "$job/no-adv-floor" no-adv-floor &
    floor_pid=$!
    bash "$payload/launch.sh" launch "$job/lower-kl" lower-kl &
    kl_pid=$!
    result=0
    wait "$floor_pid" || result=1
    wait "$kl_pid" || result=1
    exit "$result"
    ;;
  launch)
    mkdir -p "$job"
    exec 9>"$job/launch.lock"
    flock -n 9
    if [[ -s "$job/worker.pid" ]] && kill -0 "$(cat "$job/worker.pid")" 2>/dev/null; then
      echo "$variant worker is already active."
      exit 0
    fi
    if [[ -e "$job/run" ]]; then
      echo "$variant already has a formal run at $job/run."
      exit 0
    fi
    printf 'starting\n' > "$job/status"
    nohup bash "$payload/launch.sh" worker "$job" "$variant" 9>&- </dev/null > "$job/run.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$job/worker.pid"
    echo "Started $variant worker $pid. Waiting for a formal CUDA update."
    for ((check=0; check<45; check++)); do
      if grep -qm1 '^UPDATE ' "$job/run.log"; then
        printf '%s ' "$variant"
        grep -m1 '^UPDATE ' "$job/run.log"
        exit 0
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        tail -n 40 "$job/run.log"
        exit 1
      fi
      sleep 2
    done
    tail -n 20 "$job/run.log"
    echo "$variant worker remains active. First update has not yet been verified."
    ;;
  worker)
    exec 9>"$job/worker.lock"
    flock -n 9
    trap 'result=$?; printf "exit %s\n" "$result" > "$job/status"' EXIT
    printf 'preflight\n' > "$job/status"
    cd "$payload"
    sha256sum --check --strict SHA256SUMS
    [[ -x "$python" && -x "$dotnet" && -f "$game_bin/sts2.dll" ]]
    export PYTHONPATH="$payload" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$python" -c 'import torch; print(torch.cuda.get_device_name()); torch.zeros(1, device="cuda"); torch.cuda.synchronize()'
    common=(--upstream "$upstream" --game-bin "$game_bin" --dotnet "$dotnet" --device cuda --envs 4)
    printf 'running\n' > "$job/status"
    priority=5
    if [[ "$variant" != reference ]]; then priority=10; fi
    nice -n "$priority" "$python" -u picker.py "${common[@]}" --out "$job/run" --variant "$variant" \
      --train-seconds 16200 --total-seconds 21600 --eval-count 1024 --step-limit 6000
    ;;
  *) exit 2 ;;
esac
