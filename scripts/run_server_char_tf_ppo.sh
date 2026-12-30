#!/usr/bin/env bash
# Remote Linux server runner for Strictly-NoSL Teacher-Free Multi-Mode PPO on any character.
#
# Defaults to SILENT A0 Stage 1 (0% cold-start validation: 200 updates x (32 runs + 96 combats),
# starting combat curriculum at p=0.25 with strong macro exploration, followed automatically by
# 512-seed blind paired evaluation vs zero-shot R2 + 64-seed reverse-order exact repeat).
#
# Usage (on server, inside ~/Desktop/sts2-rl):
#   ./scripts/run_server_char_tf_ppo.sh start [CHAR] [ENVS]   # Background full pipeline (default SILENT 16)
#   ./scripts/run_server_char_tf_ppo.sh fg [CHAR] [ENVS]      # Foreground full pipeline (e.g. inside tmux)
#   ./scripts/run_server_char_tf_ppo.sh smoke [CHAR]          # Quick 3-update smoke check (4 envs)
#   ./scripts/run_server_char_tf_ppo.sh status [CHAR]         # Live lock, greedy val curve, blind summary & tail
#   ./scripts/run_server_char_tf_ppo.sh stop [CHAR]           # Gracefully stop (resumable via start)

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

CMD="${1:-status}"
CHAR="${2:-SILENT}"
CHAR_UP="$(echo "$CHAR" | tr '[:lower:]' '[:upper:]')"
CHAR_LO="$(echo "$CHAR" | tr '[:upper:]' '[:lower:]')"
CHAR_TITLE="$(echo "$CHAR_LO" | awk '{print toupper(substr($0,1,1)) substr($0,2)}')"
ENVS="${3:-16}"
ASC="${ASC:-0}"
UPDATES="${UPDATES:-200}"

OUT_DIR="$REPO_ROOT/data/runs/local-${CHAR_LO}-a${ASC}-tf-ppo-v1"
mkdir -p "$OUT_DIR"
LOCK_FILE="$OUT_DIR/pipeline.lock"
PID_FILE="$OUT_DIR/pipeline.pid"
LOG_FILE="$OUT_DIR/pipeline.log"

EXTRA_ARGS=(--allow-rebuilt-engine)

run_pipeline() {
    local mode="$1"
    local envs="$2"
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting Teacher-Free Multi-Mode PPO ($CHAR_UP A$ASC, mode=$mode, envs=$envs)"
    echo "  repo=$REPO_ROOT"
    echo "  python=$PY"
    echo "  dotnet=${ALPHADEFECT_DOTNET:-$(command -v dotnet || echo missing)}"
    echo "  out=$OUT_DIR"
    echo "============================================================"

    if [[ "$mode" == "smoke" ]]; then
        "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
            --character "$CHAR_UP" --ascension "$ASC" --smoke --envs 4 \
            --out "${OUT_DIR}-smoke" "${EXTRA_ARGS[@]}"
        echo "[$(date '+%F %T')] $CHAR_UP A$ASC SMOKE COMPLETE!"
    else
        echo "[stage 1/2] Teacher-Free Multi-Mode PPO ($CHAR_UP A$ASC, $UPDATES updates, 32 runs + 96 combats/upd)..."
        "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
            --character "$CHAR_UP" --ascension "$ASC" --init r2 \
            --out "$OUT_DIR" --envs "$envs" --updates "$UPDATES" \
            --warmup-updates 2 --run-episodes 32 --combat-episodes 96 \
            --combat-fraction 0.50 --combat-progress 0.25 \
            --boss-fraction 0.30 --boss-act-probs 0.35,0.40,0.25 --real-boss-share 0.35 \
            --policy-lr 1e-4 --critic-lr 5e-4 --minibatch 1024 --epochs 3 --target-kl 0.025 \
            --ent-coef-combat 0.010 --ent-coef-macro 0.040 \
            --val-seeds 128 --val-every 10 --resume "${EXTRA_ARGS[@]}"

        local best_ckpt="$OUT_DIR/training/${CHAR_TITLE}-A${ASC}-TF-PPO-best.pt"
        echo "[stage 2/2] Blind paired eval: 512 unseen $CHAR_UP A$ASC seeds (R2 zero-shot vs best) + 64 reverse repeat..."
        "$PY" -X utf8 -u scripts/eval_char_policy.py \
            --character "$CHAR_UP" --ascension "$ASC" \
            --treatment "$best_ckpt" \
            --out "$OUT_DIR/eval-a${ASC}-512" \
            --seeds 512 --repeat 64 --envs "$envs" "${EXTRA_ARGS[@]}"

        echo "[$(date '+%F %T')] FULL $CHAR_UP A$ASC TEACHER-FREE PPO PIPELINE COMPLETE!"
        echo "  Best weights: $best_ckpt"
        echo "  Blind eval:   $OUT_DIR/eval-a${ASC}-512/summary.json"
    fi
}

show_status() {
    if flock -n "$LOCK_FILE" true 2>/dev/null; then
        echo "Pipeline status ($CHAR_UP A$ASC): INACTIVE"
    else
        local pid="?"
        [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
        echo "Pipeline status ($CHAR_UP A$ASC): RUNNING (PID=$pid)"
    fi
    echo "--- Progress files ---"
    for f in "$OUT_DIR/training/progress.json" "$OUT_DIR/eval-a${ASC}-512/progress.json"; do
        if [[ -f "$f" ]]; then
            printf "  %s: %s\n" "${f#$OUT_DIR/}" "$(tr -d '\n' < "$f")"
        fi
    done
    if [[ -f "$OUT_DIR/training/val_history.jsonl" ]]; then
        echo "--- Greedy Validation Trajectory (128 $CHAR_UP A$ASC seeds) ---"
        "$PY" -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
for line in p.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    v = json.loads(line)
    mark = "  <-- BEST" if v.get("is_best") else ""
    u = v["update"]
    w = v["won"]
    c = v["complete"]
    wr = v["win_rate_pp"]
    d = v.get("delta_pp", 0.0)
    a2 = v["act2_rate_pp"]
    a3 = v["act3_rate_pp"]
    b3 = v["final_boss_rate_pp"]
    fl = v["avg_floor"]
    print(f"  upd={u:3d}: {w:3d}/{c:3d} ({wr:5.2f}%, {d:+6.2f} pp) act2={a2:5.1f}% act3={a3:5.1f}% Boss3={b3:5.1f}% flr={fl:4.1f}{mark}")
' "$OUT_DIR/training/val_history.jsonl"
    fi
    if [[ -f "$OUT_DIR/eval-a${ASC}-512/summary.json" ]]; then
        echo "--- Final blind summary: eval-a${ASC}-512/summary.json ---"
        cat "$OUT_DIR/eval-a${ASC}-512/summary.json"
    fi
    if [[ -f "$LOG_FILE" ]]; then
        echo "--- Tail of $LOG_FILE ---"
        tail -n 20 "$LOG_FILE"
    fi
}

stop_pipeline() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid="$(cat "$PID_FILE")"
        if kill -0 "$pid" 2>/dev/null; then
            echo "Stopping $CHAR_UP A$ASC pipeline PID=$pid (and children)..."
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
            sleep 2
            pkill -KILL -P "$pid" 2>/dev/null || true
            echo "Stopped. Safe to resume via: $0 start $CHAR_UP $ENVS"
        else
            echo "PID $pid is not running."
        fi
    else
        echo "No PID file found at $PID_FILE."
    fi
}

case "$CMD" in
    smoke)
        run_pipeline smoke 4
        ;;
    fg)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline full "$ENVS" 2>&1 | tee -a "$LOG_FILE"
        ;;
    _bg)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline full "$ENVS"
        ;;
    start)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline already running for $CHAR_UP A$ASC (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        nohup "$REPO_ROOT/scripts/run_server_char_tf_ppo.sh" _bg "$CHAR_UP" "$ENVS" \
            </dev/null >>"$LOG_FILE" 2>&1 &
        sleep 1
        echo "Started $CHAR_UP A$ASC teacher-free PPO in background (log: $LOG_FILE)"
        echo "Check progress: $0 status $CHAR_UP"
        ;;
    status)
        show_status
        ;;
    stop)
        stop_pipeline
        ;;
    *)
        echo "Usage: $0 {start|fg|smoke|status|stop} [CHARACTER] [ENVS]" >&2
        exit 2
        ;;
esac
