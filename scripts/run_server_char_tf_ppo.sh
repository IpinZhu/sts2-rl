#!/usr/bin/env bash
# Remote Linux server runner for Strictly-NoSL Teacher-Free Multi-Mode PPO on any character.
#
# Supports BOTH:
#   - Stage 1 (`start [CHAR] [ENVS]`): Cold-start / bootstrap from R2 with Shared Actor-Critic,
#     mixed combat curriculum + real-Boss snapshots, followed by 512-seed blind eval vs R2.
#   - Stage 2 (`stage2 [CHAR] [ENVS]`): Deepen a completed Stage 1 checkpoint with Shared
#     Actor-Critic + victory_reward=4.0 + 75% real-deck Boss practice + low entropy, followed
#     by 512-seed blind eval vs Stage 1 best.
#
# Usage (on server, inside ~/Desktop/sts2-rl):
#   ./scripts/run_server_char_tf_ppo.sh start REGENT 16        # Stage 1 for REGENT/NECROBINDER/FOOL/SILENT
#   ./scripts/run_server_char_tf_ppo.sh stage2 SILENT 16       # Stage 2 deepening for SILENT (from Stage 1 best)
#   ./scripts/run_server_char_tf_ppo.sh status REGENT          # Check Stage 1 status
#   ./scripts/run_server_char_tf_ppo.sh status2 SILENT         # Check Stage 2 status
#   ./scripts/run_server_char_tf_ppo.sh stop REGENT            # Stop Stage 1 (resumable)
#   ./scripts/run_server_char_tf_ppo.sh stop2 SILENT           # Stop Stage 2 (resumable)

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
CHAR="${2:-REGENT}"
CHAR_UP="$(echo "$CHAR" | tr '[:lower:]' '[:upper:]')"
CHAR_LO="$(echo "$CHAR" | tr '[:upper:]' '[:lower:]')"
CHAR_TITLE="$(echo "$CHAR_LO" | awk '{print toupper(substr($0,1,1)) substr($0,2)}')"
ENVS="${3:-16}"
ASC="${ASC:-0}"
UPDATES="${UPDATES:-200}"

S1_DIR="$REPO_ROOT/data/runs/local-${CHAR_LO}-a${ASC}-tf-ppo-v1"
S2_DIR="$REPO_ROOT/data/runs/local-${CHAR_LO}-a${ASC}-tf-ppo-s2"

if [[ "$CMD" == "stage2" || "$CMD" == "fg2" || "$CMD" == "_bg2" || "$CMD" == "status2" || "$CMD" == "stop2" ]]; then
    STAGE="s2"
    OUT_DIR="$S2_DIR"
else
    STAGE="s1"
    OUT_DIR="$S1_DIR"
fi

mkdir -p "$OUT_DIR"
LOCK_FILE="$OUT_DIR/pipeline.lock"
PID_FILE="$OUT_DIR/pipeline.pid"
LOG_FILE="$OUT_DIR/pipeline.log"

EXTRA_ARGS=(--allow-rebuilt-engine)

run_pipeline_s1() {
    local mode="$1"
    local envs="$2"
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting Teacher-Free Multi-Mode PPO Stage 1 ($CHAR_UP A$ASC, mode=$mode, envs=$envs)"
    echo "  repo=$REPO_ROOT | python=$PY | out=$OUT_DIR"
    echo "============================================================"

    if [[ "$mode" == "smoke" ]]; then
        "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
            --character "$CHAR_UP" --ascension "$ASC" --smoke --shared-critic \
            --value-loss-coef 0.25 --victory-reward 3.0 --envs 4 \
            --out "${OUT_DIR}-smoke" "${EXTRA_ARGS[@]}"
        echo "[$(date '+%F %T')] $CHAR_UP A$ASC SMOKE COMPLETE!"
    else
        echo "[stage 1/2] Shared-Critic Teacher-Free PPO ($CHAR_UP A$ASC, $UPDATES updates, 32 runs + 96 combats/upd)..."
        "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
            --character "$CHAR_UP" --ascension "$ASC" --init r2 \
            --out "$OUT_DIR" --envs "$envs" --updates "$UPDATES" \
            --warmup-updates 3 --run-episodes 32 --combat-episodes 96 \
            --combat-fraction 0.50 --combat-progress 0.25 \
            --boss-fraction 0.30 --boss-act-probs 0.35,0.40,0.25 --real-boss-share 0.35 \
            --shaping-scale-init 1.0 --victory-reward 3.0 \
            --shared-critic --value-loss-coef 0.25 \
            --policy-lr 8e-5 --critic-lr 4e-4 --minibatch 1024 --epochs 3 --target-kl 0.025 \
            --ent-coef-combat 0.008 --ent-coef-macro 0.035 \
            --val-seeds 128 --val-every 10 --resume "${EXTRA_ARGS[@]}"

        local best_ckpt="$OUT_DIR/training/${CHAR_TITLE}-A${ASC}-TF-PPO-best.pt"
        echo "[stage 2/2] Blind paired eval: 512 unseen $CHAR_UP A$ASC seeds (R2 zero-shot vs best) + 64 reverse repeat..."
        "$PY" -X utf8 -u scripts/eval_char_policy.py \
            --character "$CHAR_UP" --ascension "$ASC" \
            --treatment "$best_ckpt" \
            --out "$OUT_DIR/eval-a${ASC}-512" \
            --seeds 512 --repeat 64 --envs "$envs" "${EXTRA_ARGS[@]}"

        echo "[$(date '+%F %T')] FULL $CHAR_UP A$ASC STAGE 1 PIPELINE COMPLETE!"
        echo "  Best weights: $best_ckpt"
        echo "  Blind eval:   $OUT_DIR/eval-a${ASC}-512/summary.json"
    fi
}

run_pipeline_s2() {
    local envs="$1"
    local s1_best="$S1_DIR/training/${CHAR_TITLE}-A${ASC}-TF-PPO-best.pt"
    if [[ ! -f "$s1_best" ]]; then
        echo "Missing Stage 1 checkpoint: $s1_best" >&2
        exit 1
    fi
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting Teacher-Free Multi-Mode PPO Stage 2 ($CHAR_UP A$ASC, envs=$envs)"
    echo "  init=$s1_best | out=$OUT_DIR"
    echo "============================================================"

    echo "[stage 1/2] Shared-Critic Stage 2 ($CHAR_UP A$ASC, $UPDATES updates, 48 runs + 48 Boss-focused combats/upd)..."
    "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
        --character "$CHAR_UP" --ascension "$ASC" --init "$s1_best" \
        --out "$OUT_DIR" --envs "$envs" --updates "$UPDATES" \
        --warmup-updates 3 --run-episodes 48 --combat-episodes 48 \
        --combat-fraction 0.30 --combat-progress 0.75 \
        --boss-fraction 0.70 --boss-act-probs 0.10,0.25,0.65 --real-boss-share 0.75 \
        --mix-fraction 0.15 --mix-elite-share 0.50 \
        --shaping-scale-init 1.0 --victory-reward 4.0 \
        --shared-critic --value-loss-coef 0.25 \
        --policy-lr 6e-5 --critic-lr 4e-4 --lr-min-scale 0.20 --minibatch 1024 --epochs 3 --target-kl 0.025 \
        --ent-coef-combat 0.002 --ent-coef-macro 0.015 \
        --seed-offset 1000 --val-seeds 128 --val-every 10 --resume "${EXTRA_ARGS[@]}"

    local best_ckpt="$OUT_DIR/training/${CHAR_TITLE}-A${ASC}-TF-PPO-best.pt"
    echo "[stage 2/2] Blind paired eval: 512 unseen $CHAR_UP A$ASC seeds (Stage 1 best vs Stage 2 best) + 64 reverse repeat..."
    "$PY" -X utf8 -u scripts/eval_char_policy.py \
        --character "$CHAR_UP" --ascension "$ASC" \
        --control "$s1_best" --treatment "$best_ckpt" \
        --out "$OUT_DIR/eval-a${ASC}-512" \
        --seeds 512 --repeat 64 --envs "$envs" "${EXTRA_ARGS[@]}"

    echo "[$(date '+%F %T')] FULL $CHAR_UP A$ASC STAGE 2 PIPELINE COMPLETE!"
    echo "  Best weights: $best_ckpt"
    echo "  Blind eval:   $OUT_DIR/eval-a${ASC}-512/summary.json"
}

show_status() {
    if flock -n "$LOCK_FILE" true 2>/dev/null; then
        echo "Pipeline status ($CHAR_UP A$ASC $STAGE): INACTIVE"
    else
        local pid="?"
        [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
        echo "Pipeline status ($CHAR_UP A$ASC $STAGE): RUNNING (PID=$pid)"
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
            echo "Stopping $CHAR_UP A$ASC $STAGE pipeline PID=$pid (and children)..."
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
            sleep 2
            pkill -KILL -P "$pid" 2>/dev/null || true
            echo "Stopped. Safe to resume."
        else
            echo "PID $pid is not running."
        fi
    else
        echo "No PID file found at $PID_FILE."
    fi
}

case "$CMD" in
    smoke)
        run_pipeline_s1 smoke 4
        ;;
    fg)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline_s1 full "$ENVS" 2>&1 | tee -a "$LOG_FILE"
        ;;
    _bg)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline_s1 full "$ENVS"
        ;;
    start)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        nohup "$REPO_ROOT/scripts/run_server_char_tf_ppo.sh" _bg "$CHAR_UP" "$ENVS" \
            </dev/null >>"$LOG_FILE" 2>&1 &
        sleep 1
        echo "Started $CHAR_UP A$ASC Stage 1 teacher-free PPO in background (log: $LOG_FILE)"
        echo "Check progress: $0 status $CHAR_UP"
        ;;
    fg2)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline_s2 "$ENVS" 2>&1 | tee -a "$LOG_FILE"
        ;;
    _bg2)
        exec 9>"$LOCK_FILE"
        if ! flock -n 9; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_pipeline_s2 "$ENVS"
        ;;
    stage2)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline already running for $CHAR_UP A$ASC $STAGE (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        nohup "$REPO_ROOT/scripts/run_server_char_tf_ppo.sh" _bg2 "$CHAR_UP" "$ENVS" \
            </dev/null >>"$LOG_FILE" 2>&1 &
        sleep 1
        echo "Started $CHAR_UP A$ASC Stage 2 teacher-free PPO in background (log: $LOG_FILE)"
        echo "Check progress: $0 status2 $CHAR_UP"
        ;;
    status|status2)
        show_status
        ;;
    stop|stop2)
        stop_pipeline
        ;;
    *)
        echo "Usage: $0 {start|stage2|fg|fg2|smoke|status|status2|stop|stop2} [CHARACTER] [ENVS]" >&2
        exit 2
        ;;
esac
