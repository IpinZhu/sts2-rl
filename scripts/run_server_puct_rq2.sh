#!/usr/bin/env bash
# Unattended remote Linux server pipeline for RQ2 Stage 2:
#   Strictly-NoSL Multi-Step PIMC-PUCT Combat Tree Search on frozen `Unified-A0A10-R2-128x4`
#   + teacher-free strictly-NoSL `PublicValue-128x4` leaf evaluation.
#
# Stages:
#   Stage 0: Real-engine 3-part strict-NoSL & reverse-order determinism audit.
#   Stage 1: 64-seed A10 calibration ablation across 5 PUCT presets (shared cached baseline):
#            boss3_pure, boss3_turn, boss3_deep, all_eb_pure, all_eb_turn.
#   Stage 2: Freeze best calibration preset (highest A10 net gain, tie-break lower overhead)
#            and run 512-seed blind A10 (LPPE) + 512-seed blind A0 (LPPC) + 64 reverse repeat.
#
# Usage (on server inside ~/Desktop/sts2-rl):
#   ./scripts/run_server_puct_rq2.sh start [ENVS]
#   ./scripts/run_server_puct_rq2.sh status
#   ./scripts/run_server_puct_rq2.sh stop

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
PRESETS=(boss3_pure boss3_turn boss3_deep all_eb_pure all_eb_turn)

OUT_ROOT="$REPO_ROOT/data/runs/local-puct-rq2-v1"
mkdir -p "$OUT_ROOT"
LOCK_FILE="$OUT_ROOT/pipeline.lock"
PID_FILE="$OUT_ROOT/pipeline.pid"
LOG_FILE="$OUT_ROOT/pipeline.log"

run_all() {
    local envs="$1"
    echo "============================================================"
    echo "[$(date '+%F %T')] Starting RQ2 Multi-Step PIMC-PUCT Pipeline (envs=$envs)"
    echo "  repo=$REPO_ROOT"
    echo "  python=$PY"
    echo "============================================================"

    echo "[Stage 0/3] Real-engine strict-NoSL & reverse-order determinism audit..."
    "$PY" -X utf8 -u scripts/audit_puct_search_nosl.py \
        --device cuda --envs 4 --allow-rebuilt-engine \
        --out "$OUT_ROOT/nosl-audit"

    echo "[Stage 1/3] 64-seed A10 calibration ablation (${PRESETS[*]})..."
    for p in "${PRESETS[@]}"; do
        echo "--- Calibrating preset=$p ---"
        "$PY" -X utf8 -u scripts/eval_puct_search.py \
            --mode calib --preset "$p" --envs "$envs" \
            --out-root "$OUT_ROOT" --allow-rebuilt-engine --heartbeat-s 45
    done

    local best_preset
    best_preset="$("$PY" -c '
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
presets = sys.argv[2:]
ranked = []
for p in presets:
    s = json.loads((root / f"puct-calib-{p}" / "summary.json").read_text(encoding="utf-8"))
    f = s["full"]
    c = s["cost"]
    ranked.append((f["net"], f["treatment_rate_pp"], -c["wall_overhead_ratio"], p))
ranked.sort(reverse=True)
chosen = ranked[0][3]
(root / "selected_preset.json").write_text(
    json.dumps({"selected": chosen, "ranking": [
        {"preset": r[3], "net": r[0], "win_rate_pp": r[1], "wall_overhead_ratio": -r[2]} for r in ranked
    ]}, indent=2) + "\n",
    encoding="utf-8",
)
print(chosen)
' "$OUT_ROOT" "${PRESETS[@]}")"

    echo "[Stage 2/3] Frozen calibration winner: preset=$best_preset"
    echo "[Stage 2/3] Running 512-seed blind A10 eval (LPPE + 64 reverse repeat)..."
    "$PY" -X utf8 -u scripts/eval_puct_search.py \
        --mode a10 --preset "$best_preset" --envs "$envs" \
        --out-root "$OUT_ROOT" --allow-rebuilt-engine --heartbeat-s 60

    echo "[Stage 3/3] Running 512-seed blind A0 eval (LPPC + 64 reverse repeat)..."
    "$PY" -X utf8 -u scripts/eval_puct_search.py \
        --mode a0 --preset "$best_preset" --envs "$envs" \
        --out-root "$OUT_ROOT" --allow-rebuilt-engine --heartbeat-s 60

    echo "[$(date '+%F %T')] ALL RQ2 PIMC-PUCT STAGES COMPLETE (winner=$best_preset)!"
}

show_status() {
    if flock -n "$LOCK_FILE" true 2>/dev/null; then
        echo "Pipeline status (RQ2 PIMC-PUCT): INACTIVE"
    else
        local pid="?"
        [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
        echo "Pipeline status (RQ2 PIMC-PUCT): RUNNING (PID=$pid)"
    fi
    if [[ -f "$OUT_ROOT/nosl-audit/summary.json" ]]; then
        echo "--- Stage 0: NoSL Audit ---"
        "$PY" -c '
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
st = d["status"]
z, p, t = d["zero_root_contamination"], d["pure_puct_determinism"], d["turn_puct_determinism"]
zm, zt, zd = z["matches"], z["total"], z["max_depth"]
pm, pt = p["matches"], p["total"]
tm, tt, td = t["matches"], t["total"], t["max_depth"]
print(f"  STATUS={st} | zero_root={zm}/{zt} (maxD={zd}) | pure_det={pm}/{pt} | turn_det={tm}/{tt} (maxD={td})")
' "$OUT_ROOT/nosl-audit/summary.json" 2>/dev/null || true
    fi
    echo "--- Calibration & Blind Summaries ---"
    for d in "$OUT_ROOT"/puct-*; do
        [[ -d "$d" ]] || continue
        local name
        name="$(basename "$d")"
        if [[ -f "$d/summary.json" ]]; then
            "$PY" -c '
import json, pathlib, sys
name = sys.argv[1]
s = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
f, fb, c = s["full"], s["final_boss"], s["cost"]
c0, t0, n0 = f["control"], f["treatment"], f["complete_pairs"]
cr, tr = f["control_rate_pp"], f["treatment_rate_pp"]
cb, tb = fb["Policy_rate_pp"], fb["PUCT_rate_pp"]
net, dp, pv = f["net"], f["delta_pp"], f["exact_p_two_sided"]
ovr, ovh = c["mean_overrides"], c["wall_overhead_ratio"]
rm, rt = s.get("reverse_repeat_matches", 0), s.get("reverse_repeat_total", 0)
rep = f" rep={rm}/{rt}" if rt else ""
print(f"  {name:24s}: {c0:3d}/{n0:3d} ({cr:5.2f}%, B3={cb:5.2f}%) -> {t0:3d}/{n0:3d} ({tr:5.2f}%, B3={tb:5.2f}%) | net={net:+3d} ({dp:+6.2f} pp, p={pv:.3e}) | ovr={ovr:.2f}/g {ovh:.1f}x{rep}")
' "$name" "$d/summary.json" 2>/dev/null || true
        elif [[ -f "$d/progress.json" ]]; then
            printf "  %-24s: %s\n" "$name" "$(tr -d '\n' < "$d/progress.json")"
        fi
    done
    if [[ -f "$OUT_ROOT/selected_preset.json" ]]; then
        echo "--- Selected Frozen Winner ---"
        cat "$OUT_ROOT/selected_preset.json"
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
            echo "Stopping RQ2 PIMC-PUCT pipeline PID=$pid..."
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
        nohup "$REPO_ROOT/scripts/run_server_puct_rq2.sh" _bg "$ENVS" \
            </dev/null >>"$LOG_FILE" 2>&1 &
        sleep 1
        echo "Started RQ2 Multi-Step PIMC-PUCT pipeline (log: $LOG_FILE)"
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
