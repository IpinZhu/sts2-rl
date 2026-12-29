#!/usr/bin/env bash
# Remote Linux server runner for Teacher-Free Online Self-Play RL v2 (`Unified-A0A10-RL2-128x4`).
#
# Method: Dedup Focused-Fork (`p_group < 0.65, min_p >= 0.20, Top-3`) + Soft-Target ReST-EM
#         + Exact-State First-Divergence DPO + Dual KL Anchor (ZERO teacher loaded or queried).
#   Stage 1: 16 iterative online self-play rounds (576 games/iter = 9,216 games) with per-iter
#            256 A10 + 256 A0 greedy validation and soft rollback guard
#   Stage 2: 1,024 A10 (`RL2E`) + 1,024 A0 (`RL2C`) blind paired eval (R2 vs RL2-best) + 128 reverse repeat
#
# Usage (on server, inside repo root ~/Desktop/sts2-rl):
#   ./scripts/run_server_teacher_free_rest.sh smoke          # Quick ~1-2 min end-to-end verification (4 envs)
#   ./scripts/run_server_teacher_free_rest.sh start [ENVS]   # Background full pipeline (default ENVS=16)
#   ./scripts/run_server_teacher_free_rest.sh fg [ENVS]      # Foreground full pipeline (e.g. inside tmux)
#   ./scripts/run_server_teacher_free_rest.sh status         # Live lock, per-iter validation curve, eval & log
#   ./scripts/run_server_teacher_free_rest.sh stop           # Gracefully stop (resumable via start)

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

OUT_DIR="$REPO_ROOT/data/runs/local-a10-teacher-free-rest-v2"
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
    echo "[$(date '+%F %T')] Starting Teacher-Free Online RL v2 (ReST-EM + Exact-Fork DPO, mode=$mode, envs=$envs)"
    echo "  repo=$REPO_ROOT"
    echo "  python=$PY"
    echo "  dotnet=${ALPHADEFECT_DOTNET:-$(command -v dotnet || echo missing)}"
    echo "============================================================"

    if [[ "$mode" == "smoke" ]]; then
        "$PY" -X utf8 -u -m scripts.train_a10_teacher_free_rest --smoke --envs 4 "${EXTRA_ARGS[@]}"
        "$PY" -X utf8 -u -m scripts.eval_a10_teacher_free_rest --smoke --mode both --envs 4 --repeat "${EXTRA_ARGS[@]}"
        echo "[$(date '+%F %T')] TEACHER-FREE RL V2 SMOKE COMPLETE!"
    else
        echo "[stage 1/2] Teacher-Free Online Self-Play RL v2 (16 iters x 576 games = 9,216 games)..."
        "$PY" -X utf8 -u -m scripts.train_a10_teacher_free_rest --envs "$envs" "${EXTRA_ARGS[@]}"

        echo "[stage 2/2] Blind paired eval: 1,024 A10 + 1,024 A0 (R2 vs RL2-best) + 128-seed reverse repeat..."
        "$PY" -X utf8 -u -m scripts.eval_a10_teacher_free_rest --mode both --candidate best --envs "$envs" --repeat "${EXTRA_ARGS[@]}"

        echo "[$(date '+%F %T')] FULL TEACHER-FREE RL V2 PIPELINE COMPLETE!"
        echo "  Best RL2 weights:  $OUT_DIR/training/Unified-A0A10-RL2-best.pt"
        echo "  Final RL2 weights: $OUT_DIR/training/Unified-A0A10-RL2-final.pt"
        echo "  A10 summary:       $OUT_DIR/eval-a10-1024/summary.json"
        echo "  A0 summary:        $OUT_DIR/eval-a0-1024/summary.json"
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
    if [[ -f "$OUT_DIR/training/history.json" ]]; then
        echo "--- Greedy Validation Trajectory (256 A10 / 256 A0) ---"
        "$PY" -c '
import json, sys
h = json.load(open(sys.argv[1]))
b = h.get("best") or {}
base10 = float(b.get("base_a10_pp", 0.0))
for v in h.get("validations", []):
    it, a10, a0 = v["iteration"], v["a10"], v["a0"]
    acc = "OK" if v.get("accepted", True) else "ROLLBACK"
    mark = "  <-- BEST" if b.get("iteration") == it else ""
    d10 = a10["win_rate_pp"] - base10
    print("  iter=%2d [%-8s]: A10=%3d/%3d (%5.2f%%, %+5.2f pp, Boss=%5.2f%%) | A0=%3d/%3d (%5.2f%%)%s" % (
        it, acc, a10["won"], a10["complete"], a10["win_rate_pp"], d10, a10["final_win_rate_pp"],
        a0["won"], a0["complete"], a0["win_rate_pp"], mark,
    ))
' "$OUT_DIR/training/history.json"
    fi
    for s in "$OUT_DIR/eval-a10-1024/summary.json" "$OUT_DIR/eval-a0-1024/summary.json"; do
        if [[ -f "$s" ]]; then
            echo "--- Final summary: ${s#$OUT_DIR/} ---"
            "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d['paired'], indent=2))" "$s"
        fi
    done
    if [[ -f "$LOG_FILE" ]]; then
        echo "--- Tail of $LOG_FILE ---"
        tail -n 25 "$LOG_FILE"
    fi
}

case "$CMD" in
    smoke)
        flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_teacher_free_rest.sh" _smoke 4
        ;;
    _smoke)
        run_pipeline smoke "${2:-4}"
        ;;
    fg)
        flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_teacher_free_rest.sh" _worker "$ENVS" 2>&1 | tee -a "$LOG_FILE"
        ;;
    start)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline is already running!"
            show_status
            exit 0
        fi
        nohup flock -n "$LOCK_FILE" "$REPO_ROOT/scripts/run_server_teacher_free_rest.sh" _worker "$ENVS" >> "$LOG_FILE" 2>&1 < /dev/null &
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
