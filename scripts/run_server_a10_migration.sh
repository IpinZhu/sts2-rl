#!/usr/bin/env bash
# Remote Linux server runner for v0.115.0 Ironclad A10 Cross-Ascension Migration (`Unified-A0A10-128x4`).
#
# Usage (on server, inside repo root ~/Desktop/sts2-rl):
#   ./scripts/run_server_a10_migration.sh smoke          # Quick ~1 min end-to-end verification (4 envs)
#   ./scripts/run_server_a10_migration.sh start [ENVS]   # Background full pipeline (default ENVS=16, safe for 16 GB RAM)
#   ./scripts/run_server_a10_migration.sh fg [ENVS]      # Foreground full pipeline (e.g. inside tmux/screen)
#   ./scripts/run_server_a10_migration.sh status         # Inspect live lock, progress.json, and tail log
#   ./scripts/run_server_a10_migration.sh stop           # Gracefully stop background pipeline

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv-ppo/bin/python" ]]; then
    PY="$REPO_ROOT/.venv-ppo/bin/python"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PY="$REPO_ROOT/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

if [[ -x "$HOME/.dotnet/dotnet" ]]; then
    export ALPHADEFECT_DOTNET="$HOME/.dotnet/dotnet"
    export PATH="$HOME/.dotnet:$PATH"
fi

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

OUT_DIR="$REPO_ROOT/data/runs/local-a10-unified-v1"
mkdir -p "$OUT_DIR"
LOCK_FILE="$OUT_DIR/pipeline.lock"
PID_FILE="$OUT_DIR/pipeline.pid"
LOG_FILE="$OUT_DIR/pipeline.log"

CMD="${1:-status}"
ENVS="${2:-16}"
EXTRA_ARGS=()
if [[ "${ALLOW_REBUILT_ENGINE:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-rebuilt-engine)
fi

run_pipeline() {
    local mode="$1"
    local envs="$2"
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting A10 cross-ascension migration (mode=$mode, envs=$envs)"
    echo "  repo=$REPO_ROOT"
    echo "  python=$PY"
    echo "  dotnet=${ALPHADEFECT_DOTNET:-$(command -v dotnet || echo missing)}"
    echo "============================================================"

    if [[ "$mode" == "smoke" ]]; then
        "$PY" -X utf8 -u -m scripts.collect_a10_migration_corpus --smoke --envs 4 "${EXTRA_ARGS[@]}"
        "$PY" -X utf8 -u -m scripts.train_a10_unified --smoke "${EXTRA_ARGS[@]}"
        "$PY" -X utf8 -u -m scripts.eval_a10_unified --smoke --mode both --envs 4 --repeat "${EXTRA_ARGS[@]}"
        echo "[$(date '+%F %T')] SMOKE COMPLETE!"
    else
        echo "[stage 1/3] Collecting A10 (768+96) + A0 anchor (256+64) dual-trajectory corpus..."
        "$PY" -X utf8 -u -m scripts.collect_a10_migration_corpus --envs "$envs" "${EXTRA_ARGS[@]}"

        echo "[stage 2/3] Training Unified-A0A10-128x4 (warm-started from Unified-128x4, 16,384 updates)..."
        "$PY" -X utf8 -u -m scripts.train_a10_unified "${EXTRA_ARGS[@]}"

        echo "[stage 3/3] Paired evaluation: 1,024 A10 + 1,024 A0 unseen seeds + 128-seed reverse repeat..."
        "$PY" -X utf8 -u -m scripts.eval_a10_unified --mode both --envs "$envs" --repeat "${EXTRA_ARGS[@]}"

        echo "[$(date '+%F %T')] FULL A10 CROSS-ASCENSION MIGRATION COMPLETE!"
        echo "  Trained weights: $OUT_DIR/training/Unified-A0A10-128x4.pt"
        echo "  A10 summary:     $OUT_DIR/eval-a10-1024/summary.json"
        echo "  A0 summary:      $OUT_DIR/eval-a0-1024/summary.json"
    fi
}

show_status() {
    if flock -n "$LOCK_FILE" true 2>/dev/null; then
        echo "Pipeline status: INACTIVE"
    else
        local pid="?"
        [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
        echo "Pipeline status: RUNNING (PID=$pid)"
    fi
    echo "--- Progress files ---"
    for f in \
        "$OUT_DIR/corpus/a10_part0/progress.json" \
        "$OUT_DIR/corpus/a10_part1/progress.json" \
        "$OUT_DIR/corpus/a10_part2/progress.json" \
        "$OUT_DIR/corpus/a0_part0/progress.json" \
        "$OUT_DIR/training/progress.json" \
        "$OUT_DIR/eval-a10-1024/part0/progress.json" \
        "$OUT_DIR/eval-a10-1024/part1/progress.json" \
        "$OUT_DIR/eval-a10-1024/part2/progress.json" \
        "$OUT_DIR/eval-a10-1024/part3/progress.json" \
        "$OUT_DIR/eval-a0-1024/part0/progress.json" \
        "$OUT_DIR/eval-a0-1024/part1/progress.json" \
        "$OUT_DIR/eval-a0-1024/part2/progress.json" \
        "$OUT_DIR/eval-a0-1024/part3/progress.json"; do
        if [[ -f "$f" ]]; then
            echo "  ${f#$OUT_DIR/}: $(tr -d '\n' < "$f")"
        fi
    done
    for s in "$OUT_DIR/eval-a10-1024/summary.json" "$OUT_DIR/eval-a0-1024/summary.json"; do
        if [[ -f "$s" ]]; then
            echo "--- Final summary: ${s#$OUT_DIR/} ---"
            "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d['paired'], indent=2))" "$s"
        fi
    done
    if [[ -f "$LOG_FILE" ]]; then
        echo "--- Tail of $LOG_FILE ---"
        tail -n 30 "$LOG_FILE"
    fi
}

case "$CMD" in
    smoke)
        flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_a10_migration.sh" _smoke 4
        ;;
    _smoke)
        run_pipeline smoke "${2:-4}"
        ;;
    fg)
        flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_a10_migration.sh" _worker "$ENVS" 2>&1 | tee -a "$LOG_FILE"
        ;;
    start)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline is already running!"
            show_status
            exit 0
        fi
        nohup flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_a10_migration.sh" _worker "$ENVS" >> "$LOG_FILE" 2>&1 < /dev/null &
        BG_PID=$!
        echo "$BG_PID" > "$PID_FILE"
        sleep 2
        echo "Launched in background (PID=$BG_PID). Log: $LOG_FILE"
        show_status
        ;;
    _worker)
        run_pipeline full "$ENVS"
        ;;
    status)
        show_status
        ;;
    stop)
        if [[ -f "$PID_FILE" ]]; then
            PID="$(cat "$PID_FILE")"
            echo "Sending SIGTERM to process group / PID $PID..."
            kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
            sleep 1
            show_status
        else
            echo "No PID file found at $PID_FILE"
        fi
        ;;
    *)
        echo "Usage: $0 {smoke|start [ENVS]|fg [ENVS]|status|stop}"
        exit 2
        ;;
esac
