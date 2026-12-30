#!/usr/bin/env bash
# Overnight remote Linux server pipeline for Ironclad A10 breakthrough:
#   Phase 1: 1,024-seed blind paired eval (A10 LZXE + A0 LZXC + 128 reverse repeat)
#            comparing `Unified-A0A10-R2-128x4` vs scaled `Unified-A0A10-256x6` (6.58M).
#   Phase 2 (Plan 2): Pure Teacher-Free Shared Actor-Critic + Real Act 3 Double-Boss Chain PPO
#            starting from `Unified-A0A10-256x6` (160 updates x 48 A10 runs + 48 Double-Boss chains,
#            act3_boss1=+1.5, victory=+4.0, zero HP shaping bias, gentle reverse-KL anchor=0.015).
#   Phase 3: 1,024-seed blind paired eval (A10 LZYE + A0 LZYC + 128 reverse repeat)
#            comparing `Unified-A0A10-256x6` vs Plan 2 `Ironclad-A10-TF-PPO-best.pt`.
#
# Usage (on server, inside ~/Desktop/sts2-rl):
#   ./scripts/run_server_a10_256x6_chain.sh start [ENVS]
#   ./scripts/run_server_a10_256x6_chain.sh status
#   ./scripts/run_server_a10_256x6_chain.sh stop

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
ENVS="${2:-16}"
RL_UPDATES="${RL_UPDATES:-160}"

BASE_DIR="$REPO_ROOT/data/runs/local-a10-unified-256x6-v1"
RL_DIR="$REPO_ROOT/data/runs/local-ironclad-a10-256x6-chain-rl-v1"
CKPT_256="$BASE_DIR/training/Unified-A0A10-256x6.pt"
CKPT_R2="$REPO_ROOT/data/runs/local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"

mkdir -p "$BASE_DIR" "$RL_DIR"
LOCK_FILE="$RL_DIR/pipeline.lock"
PID_FILE="$RL_DIR/pipeline.pid"
LOG_FILE="$RL_DIR/pipeline.log"

run_all() {
    local envs="$1"
    if [[ ! -f "$CKPT_256" ]]; then
        echo "ERROR: Missing 256x6 checkpoint at $CKPT_256" >&2
        exit 1
    fi
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting Ironclad A10 256x6 Blind Eval + Plan 2 Double-Boss Chain PPO (envs=$envs)"
    echo "  256x6=$CKPT_256"
    echo "  R2=$CKPT_R2"
    echo "============================================================"

    echo "[Phase 1/3] 1,024-seed blind paired eval: R2 (128x4) vs Unified-A0A10-256x6 (A10 LZXE + A0 LZXC)..."
    "$PY" -X utf8 -u scripts/eval_a10_unified_256x6.py \
        --mode both --control "$CKPT_R2" --treatment "$CKPT_256" \
        --out-root "$BASE_DIR" --prefix-a10 LZXE --prefix-a0 LZXC \
        --seeds 1024 --repeat 128 --envs "$envs" --allow-rebuilt-engine

    local rl_init
    rl_init="$("$PY" -c '
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
p = d["paired"]
print(sys.argv[3] if p["net"] > 0 else sys.argv[2])
' "$BASE_DIR/eval-a10-1024/summary.json" "$CKPT_R2" "$CKPT_256")"
    echo "[Phase 2/3] Auto-selected Plan 2 base from Phase 1 A10 blind winner: $rl_init"
    echo "[Phase 2/3] Plan 2: Teacher-Free Ironclad A10 Shared-Critic + Act 3 Double-Boss Chain PPO ($RL_UPDATES updates)..."
    "$PY" -X utf8 -u scripts/train_char_teacher_free_ppo.py \
        --character IRONCLAD --ascension 10 --init "$rl_init" \
        --out "$RL_DIR" --envs "$envs" --updates "$RL_UPDATES" \
        --warmup-updates 3 --run-episodes 48 --combat-episodes 48 \
        --combat-fraction 0.30 --combat-progress 0.95 \
        --boss-fraction 0.85 --boss-act-probs 0.10,0.20,0.70 \
        --real-boss-share 0.90 --prefer-boss-chain --second-boss-share 0.30 --boss-pool-size 256 \
        --mix-fraction 0.10 --mix-elite-share 0.50 \
        --shaping-scale-init 1.0 --act1-boss-reward 0.10 --act2-boss-reward 0.50 \
        --act3-boss1-reward 1.50 --victory-reward 4.0 --combat-chain-partial 0.50 \
        --hp-potential-coef 0.0 --combat-dmg-coef 0.0 --relic-coef 0.0 \
        --shared-critic --value-loss-coef 0.25 --anchor-kl-coef 0.015 \
        --anneal-start 70.0 --anneal-end 90.0 --combat-decay-end 90.0 \
        --policy-lr 3e-5 --critic-lr 3e-4 --lr-min-scale 0.20 --minibatch 512 --epochs 3 --target-kl 0.020 \
        --ent-coef-combat 0.002 --ent-coef-macro 0.012 \
        --seed-offset 4000 --val-seeds 128 --val-every 10 --resume --allow-rebuilt-engine

    local rl_best="$RL_DIR/training/Ironclad-A10-TF-PPO-best.pt"
    echo "[Phase 3/3] 1,024-seed blind paired eval: Plan 2 base vs Double-Boss Chain PPO (A10 LZYE + A0 LZYC)..."
    "$PY" -X utf8 -u scripts/eval_a10_unified_256x6.py \
        --mode both --control "$rl_init" --treatment "$rl_best" \
        --out-root "$RL_DIR" --prefix-a10 LZYE --prefix-a0 LZYC \
        --seeds 1024 --repeat 128 --envs "$envs" --allow-rebuilt-engine

    echo "[$(date '+%F %T')] ALL 3 PHASES COMPLETE!"
    echo "  Phase 1 A10 summary: $BASE_DIR/eval-a10-1024/summary.json"
    echo "  Phase 1 A0 summary:  $BASE_DIR/eval-a0-1024/summary.json"
    echo "  Phase 2 RL best:     $rl_best"
    echo "  Phase 3 A10 summary: $RL_DIR/eval-a10-1024/summary.json"
    echo "  Phase 3 A0 summary:  $RL_DIR/eval-a0-1024/summary.json"
}

show_status() {
    if flock -n "$LOCK_FILE" true 2>/dev/null; then
        echo "Pipeline status (IRONCLAD A10 256x6 + Plan 2): INACTIVE"
    else
        local pid="?"
        [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
        echo "Pipeline status (IRONCLAD A10 256x6 + Plan 2): RUNNING (PID=$pid)"
    fi
    echo "--- Progress files ---"
    for f in \
        "$BASE_DIR/eval-a10-1024/progress.json" \
        "$BASE_DIR/eval-a0-1024/progress.json" \
        "$RL_DIR/training/progress.json" \
        "$RL_DIR/eval-a10-1024/progress.json" \
        "$RL_DIR/eval-a0-1024/progress.json"; do
        if [[ -f "$f" ]]; then
            printf "  %s: %s\n" "${f#$REPO_ROOT/data/runs/}" "$(tr -d '\n' < "$f")"
        fi
    done
    for s in "$BASE_DIR/eval-a10-1024/summary.json" "$BASE_DIR/eval-a0-1024/summary.json" "$RL_DIR/eval-a10-1024/summary.json" "$RL_DIR/eval-a0-1024/summary.json"; do
        if [[ -f "$s" ]]; then
            echo "--- Summary: ${s#$REPO_ROOT/data/runs/} ---"
            "$PY" -c '
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
p = d["paired"]
cs, ts = d["control_summary"], d["treatment_summary"]
md = d["mode"].upper()
c0, t0, n0 = p["control"], p["treatment"], p["complete_pairs"]
cr, tr = p["control_rate_pp"], p["treatment_rate_pp"]
cb, tb = cs["final_boss_rate_pp"], ts["final_boss_rate_pp"]
net, dp, pv = p["net"], p["delta_pp"], p["exact_p_two_sided"]
rm, rt = d["reverse_repeat_matches"], d["reverse_repeat_total"]
print(f"  {md}: {c0}/{n0} ({cr:.2f}%, Boss3={cb:.2f}%) -> {t0}/{n0} ({tr:.2f}%, Boss3={tb:.2f}%) | net={net:+d} ({dp:+.2f} pp, p={pv:.3e}) | repeat={rm}/{rt}")
' "$s" 2>/dev/null || cat "$s"
        fi
    done
    if [[ -f "$RL_DIR/training/val_history.jsonl" ]]; then
        echo "--- Plan 2 Greedy Validation (128 IRONCLAD A10 seeds) ---"
        "$PY" -c '
import json, pathlib, sys
for line in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line.strip(): continue
    v = json.loads(line)
    m = " <-- BEST" if v.get("is_best") else ""
    u, w, c, wr, d = v["update"], v["won"], v["complete"], v["win_rate_pp"], v.get("delta_pp", 0.0)
    a2, a3, b3, fl = v["act2_rate_pp"], v["act3_rate_pp"], v["final_boss_rate_pp"], v["avg_floor"]
    print(f"  upd={u:3d}: {w:3d}/{c:3d} ({wr:5.2f}%, {d:+6.2f} pp) act2={a2:5.1f}% act3={a3:5.1f}% Boss3={b3:5.1f}% flr={fl:4.1f}{m}")
' "$RL_DIR/training/val_history.jsonl"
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
            echo "Stopping pipeline PID=$pid..."
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
            sleep 2
            pkill -KILL -P "$pid" 2>/dev/null || true
            echo "Stopped."
        fi
    fi
}

case "$CMD" in
    _bg)
        exec 9>"$LOCK_FILE"
        flock -n 9 || exit 1
        echo $$ > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        run_all "$ENVS"
        ;;
    start)
        if ! flock -n "$LOCK_FILE" true 2>/dev/null; then
            echo "Pipeline already running (lock held: $LOCK_FILE)." >&2
            exit 1
        fi
        nohup "$REPO_ROOT/scripts/run_server_a10_256x6_chain.sh" _bg "$ENVS" \
            </dev/null >>"$LOG_FILE" 2>&1 &
        sleep 1
        echo "Started Ironclad A10 256x6 + Plan 2 overnight pipeline (log: $LOG_FILE)"
        ;;
    queue)
        WAIT_PID="${2:-}"
        Q_ENVS="${3:-16}"
        if [[ -z "$WAIT_PID" ]]; then
            echo "Usage: $0 queue <WAIT_PID> [ENVS]" >&2
            exit 2
        fi
        nohup bash -c '
            echo "[$(date "+%F %T")] Queued behind PID=$1; waiting for it to exit..." >> "$3"
            while kill -0 "$1" 2>/dev/null; do sleep 20; done
            echo "[$(date "+%F %T")] PID=$1 exited! Launching Ironclad A10 256x6 + Plan 2 pipeline..." >> "$3"
            sleep 5
            "$2" _bg "$4" >> "$3" 2>&1
        ' _ "$WAIT_PID" "$REPO_ROOT/scripts/run_server_a10_256x6_chain.sh" "$LOG_FILE" "$Q_ENVS" </dev/null >/dev/null 2>&1 &
        sleep 1
        echo "Queued Ironclad A10 256x6 + Plan 2 behind PID=$WAIT_PID (log: $LOG_FILE)"
        ;;
    status)
        show_status
        ;;
    stop)
        stop_pipeline
        ;;
    *)
        echo "Usage: $0 {start|status|stop} [ENVS]" >&2
        exit 2
        ;;
esac
