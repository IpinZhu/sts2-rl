#!/usr/bin/env bash
# Stage 1 Combat AlphaZero Self-Bootstrap Flywheel Launcher (Linux GPU Server / RTX 3090 Ready).
#
# Full resumable pipeline (strictly NoSL, zero external teacher, zero privileged features):
#   Stage 0: 256-seed Boss-only PUCT Gate (`all_boss_turn` vs `all_boss_deep`, freezes best)
#   Stage 1: 1,024 A10 + 256 A0 Counterfactual Boss-PUCT Collection (4x256 resumable parts)
#   Stage 2A: Counterfactual-Filtered MPO Soft-Q Reverse Self-Distillation (pi_k -> pi_{k+1})
#   Stage 2B: Fast pi_{k+1} Self-Play + PublicValue Refit (V_k -> V_{k+1})
#   Stage 3: Strictly Unseen Blind Paired Eval:
#              * Test A: 1x Pure Forward (1,024 A10 + 512 A0 + reverse repeat)
#              * Test B: Search Compounding ((pi_k,V_k)+PUCT vs (pi_{k+1},V_{k+1})+PUCT, 512 A10)
#
# Usage:
#   ./scripts/run_server_puct_flywheel.sh envcheck
#   ./scripts/run_server_puct_flywheel.sh smoke [envs]
#   ./scripts/run_server_puct_flywheel.sh start [envs]
#   ./scripts/run_server_puct_flywheel.sh status
#   ./scripts/run_server_puct_flywheel.sh stop
#
# Optional env overrides (for multi-round self-bootstrap or custom paths):
#   ROUND=1 (default)  |  POLICY_PT=...  |  VALUE_PT=...  |  STS2_PYTHON=...  |  ALPHADEFECT_DOTNET=...

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROUND="${ROUND:-1}"
OUT_ROOT="${OUT_ROOT:-$REPO_DIR/data/runs/local-puct-flywheel-r${ROUND}}"
PID_FILE="$OUT_ROOT/pipeline.pid"
LOG_FILE="$OUT_ROOT/pipeline.log"

# Auto-detect Python binary.
if [ -n "${STS2_PYTHON:-}" ] && [ -x "$STS2_PYTHON" ]; then
    PYTHON_BIN="$STS2_PYTHON"
elif [ -x "$REPO_DIR/.venv-ppo/bin/python" ]; then
    PYTHON_BIN="$REPO_DIR/.venv-ppo/bin/python"
elif [ -x "$REPO_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_DIR/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Auto-detect dotnet binary.
if [ -n "${ALPHADEFECT_DOTNET:-}" ] && [ -x "$ALPHADEFECT_DOTNET" ]; then
    DOTNET_BIN="$ALPHADEFECT_DOTNET"
elif command -v dotnet >/dev/null 2>&1; then
    DOTNET_BIN="$(command -v dotnet)"
elif [ -x "$HOME/.dotnet/dotnet" ]; then
    DOTNET_BIN="$HOME/.dotnet/dotnet"
else
    DOTNET_BIN=""
fi

# Auto-detect frozen R2 policy and PublicValue checkpoints (supports both runs/ and models/releases/).
resolve_ckpt() {
    local override="$1"
    shift
    if [ -n "$override" ] && [ -f "$override" ]; then
        echo "$override"
        return 0
    fi
    for cand in "$@"; do
        if [ -f "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    echo ""
}

POLICY_PT="$(resolve_ckpt "${POLICY_PT:-}" \
    "$REPO_DIR/data/runs/local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt" \
    "$REPO_DIR/data/models/releases/Unified-A0A10-R2-128x4.pt" \
    "$REPO_DIR/data/models/release-v0.1.0/Unified-A0A10-R2-128x4.pt")"

VALUE_PT="$(resolve_ckpt "${VALUE_PT:-}" \
    "$REPO_DIR/data/runs/local-value-mpc-v1/training-v2/PublicValue-128x4.pt" \
    "$REPO_DIR/data/models/releases/PublicValue-128x4.pt" \
    "$REPO_DIR/data/models/release-v0.1.0/PublicValue-128x4.pt")"

detect_default_envs() {
    local cores mem_gib max_by_cpu max_by_ram
    cores="$(nproc 2>/dev/null || echo 16)"
    if [ "$cores" -ge 32 ]; then
        max_by_cpu=24
    elif [ "$cores" -ge 20 ]; then
        max_by_cpu=16
    elif [ "$cores" -ge 12 ]; then
        max_by_cpu=12
    else
        max_by_cpu=8
    fi
    # Respect container cgroup memory.max (each .NET Sts2Headless deep-PUCT worker uses ~0.6 GiB RSS).
    mem_gib=32
    if [ -r /sys/fs/cgroup/memory.max ]; then
        local raw
        raw="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)"
        if [ "$raw" != "max" ] && [ "$raw" -gt 0 ] 2>/dev/null; then
            mem_gib=$(( raw / 1073741824 ))
        fi
    fi
    if [ "$mem_gib" -le 18 ]; then
        max_by_ram=16
    elif [ "$mem_gib" -le 26 ]; then
        max_by_ram=20
    else
        max_by_ram=24
    fi
    if [ "$max_by_cpu" -lt "$max_by_ram" ]; then
        echo "$max_by_cpu"
    else
        echo "$max_by_ram"
    fi
}

# Auto-load local libicu (e.g. extracted without root into .local-lib/) before checking system libicu.
if [ -d "$REPO_DIR/.local-lib" ]; then
    export LD_LIBRARY_PATH="$REPO_DIR/.local-lib:${LD_LIBRARY_PATH:-}"
fi

# Auto-enable invariant globalization ONLY if neither .local-lib nor system has libicuuc.
if [ -z "${DOTNET_SYSTEM_GLOBALIZATION_INVARIANT:-}" ]; then
    if ! ls "$REPO_DIR/.local-lib"/libicuuc.so* >/dev/null 2>&1 && ! ldconfig -p 2>/dev/null | grep -qi "libicuuc"; then
        export DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1
        export DOTNET_SYSTEM_GLOBALIZATION_PREDEFINED_CULTURES_ONLY=false
    fi
fi

CMD="${1:-status}"
ENVS="${2:-$(detect_default_envs)}"

envcheck() {
    echo "============================================================"
    echo "STS2-RL Stage 1 PIMC-PUCT Flywheel Environment Check (Round $ROUND)"
    echo "============================================================"
    echo "  REPO_DIR   : $REPO_DIR"
    echo "  PYTHON_BIN : $PYTHON_BIN"
    echo "  DOTNET_BIN : ${DOTNET_BIN:-MISSING}"
    echo "  CPU cores  : $(nproc 2>/dev/null || echo unknown) (recommended envs=$ENVS)"
    echo "  POLICY_PT  : ${POLICY_PT:-MISSING}"
    echo "  VALUE_PT   : ${VALUE_PT:-MISSING}"
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "  GPU        : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
    fi
    if [ -z "$DOTNET_BIN" ]; then
        echo "[ERROR] dotnet (.NET 9) not found! Install .NET 9 or set ALPHADEFECT_DOTNET."
        exit 1
    fi
    if [ -z "$POLICY_PT" ] || [ -z "$VALUE_PT" ]; then
        echo "[ERROR] Missing frozen Policy or PublicValue checkpoint!"
        echo "        Place Unified-A0A10-R2-128x4.pt and PublicValue-128x4.pt in data/models/releases/ or set POLICY_PT/VALUE_PT."
        exit 1
    fi
    export ALPHADEFECT_DOTNET="$DOTNET_BIN"
    cd "$REPO_DIR"
    ENGINE_DLL="$REPO_DIR/data/runs/local-runtime/upstream/game-v0.115.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    "$PYTHON_BIN" -X utf8 -c "
import torch
from pathlib import Path
from sts2_rl.local_core import V115_VOCAB_SHA, file_sha256, load_entity_checkpoint, setup_v115_runtime
from sts2_rl.value_net import load_value_checkpoint
_, rt = setup_v115_runtime('cuda', envs=2, require_exact_engine_sha=False)
p_path = Path('$POLICY_PT')
v_path = Path('$VALUE_PT')
pol, _ = load_entity_checkpoint(p_path, vocab_sha=V115_VOCAB_SHA)
val, _ = load_value_checkpoint(v_path, vocab_sha=V115_VOCAB_SHA)
print('  CUDA GPU   :', rt['gpu_info'])
print('  Engine SHA :', rt['engine_sha256'][:16])
print('  Policy SHA :', file_sha256(p_path)[:16], 'params=', sum(p.numel() for p in pol.parameters()))
print('  Value  SHA :', file_sha256(v_path)[:16], 'params=', sum(p.numel() for p in val.parameters()))
"
    echo "  Engine test: running Sts2Headless selfcheck 1 (DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=${DOTNET_SYSTEM_GLOBALIZATION_INVARIANT:-0})..."
    STS2_GAME_DIR="$REPO_DIR/data/runs/local-runtime/game-bin" "$DOTNET_BIN" "$ENGINE_DLL" selfcheck 1
    echo "ENVCHECK PASS!"
}

run_pipeline_body() {
    local mode="$1"
    local run_root="$OUT_ROOT"
    local smoke_flag=""
    if [ "$mode" = "smoke" ]; then
        run_root="${OUT_ROOT}-smoke"
        smoke_flag="--smoke --force"
    fi
    mkdir -p "$run_root"
    export ALPHADEFECT_DOTNET="$DOTNET_BIN"
    export PYTHONUNBUFFERED=1
    cd "$REPO_DIR"

    echo "============================================================"
    echo "[$(date '+%F %T')] Starting Stage 1 PIMC-PUCT Flywheel (round=$ROUND, mode=$mode, envs=$ENVS)"
    echo "  repo=$REPO_DIR"
    echo "  out=$run_root"
    echo "  policy=$POLICY_PT"
    echo "  value=$VALUE_PT"
    echo "============================================================"

    echo "[Stage 0/4] Boss-only PUCT Gate (all_boss_turn vs all_boss_deep)..."
    "$PYTHON_BIN" -X utf8 -u scripts/collect_puct_flywheel.py \
        --mode gate --round "$ROUND" \
        --policy "$POLICY_PT" --value "$VALUE_PT" \
        --out-root "$run_root" --envs "$ENVS" --allow-rebuilt-engine $smoke_flag

    echo "[Stage 1/4] Counterfactual Boss-PUCT Collection (1,024 A10 + 256 A0 in 64-seed shards)..."
    "$PYTHON_BIN" -X utf8 -u scripts/collect_puct_flywheel.py \
        --mode collect --round "$ROUND" \
        --policy "$POLICY_PT" --value "$VALUE_PT" \
        --out-root "$run_root" --chunk-size 64 --envs "$ENVS" --allow-rebuilt-engine $smoke_flag

    echo "[Stage 2A/4] Counterfactual-Filtered MPO Soft-Q Reverse Self-Distillation..."
    "$PYTHON_BIN" -X utf8 -u scripts/train_puct_self_distill.py \
        --round "$ROUND" --policy "$POLICY_PT" \
        --out-root "$run_root" --envs "$ENVS" --allow-rebuilt-engine $smoke_flag

    echo "[Stage 2B/4] Fast Self-Play & PublicValue Refit..."
    "$PYTHON_BIN" -X utf8 -u scripts/train_puct_value_refit.py \
        --round "$ROUND" --init-value "$VALUE_PT" \
        --out-root "$run_root" --envs "$ENVS" --allow-rebuilt-engine $smoke_flag

    echo "[Stage 3/4] Strictly Unseen Blind Paired Eval (Pure 1x + Search Compounding)..."
    "$PYTHON_BIN" -X utf8 -u scripts/eval_puct_flywheel.py \
        --mode both --round "$ROUND" \
        --control-policy "$POLICY_PT" --control-value "$VALUE_PT" \
        --out-root "$run_root" --envs "$ENVS" --allow-rebuilt-engine $smoke_flag

    echo "[$(date '+%F %T')] STAGE 1 PIMC-PUCT FLYWHEEL ROUND $ROUND COMPLETE!"
    echo "  Upgraded policy : $run_root/distill/Unified-A0A10-SD${ROUND}-128x4.pt"
    echo "  Upgraded value  : $run_root/value-refit/PublicValue-SD${ROUND}-128x4.pt"
    echo "  Blind summaries : $run_root/blind-eval/*/summary.json"
}

show_status() {
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "Pipeline status (Flywheel Round $ROUND): RUNNING (PID=$(cat "$PID_FILE"))"
    else
        echo "Pipeline status (Flywheel Round $ROUND): INACTIVE"
    fi
    "$PYTHON_BIN" -X utf8 -c "
import json
from pathlib import Path
root = Path('$OUT_ROOT')
if not root.exists():
    print('  (No run directory yet:', root, ')')
    raise SystemExit(0)

sel = root / 'selected_boss_preset.json'
if sel.exists():
    d = json.loads(sel.read_text(encoding='utf-8'))
    print('--- Stage 0: Boss-Only Gate (selected=' + str(d.get('selected')) + ') ---')
    for r in d.get('ranking', []):
        p = r['preset']
        net = r['net']
        wr = r['win_rate_pp']
        b3 = r['boss3_rate_pp']
        ov = r['wall_overhead_ratio']
        print(f'  {p:16s}: win={wr:5.2f}% Boss3={b3:5.2f}% net={net:+d} wall={ov:5.1f}x')

corpus = root / 'corpus'
if corpus.exists():
    parts = sorted(corpus.glob('*/summary.json'))
    if parts:
        print(f'--- Stage 1: Counterfactual Corpus ({len(parts)}/20 shards complete) ---')
        a10_c, a10_t, a10_n, tot_fl, tot_cf, tot_an = 0, 0, 0, 0, 0, 0
        for sp in parts:
            d = json.loads(sp.read_text(encoding='utf-8'))
            part = d['part']
            st = d.get('stats', {})
            fl = st.get('stratum:a10_boss_flip', 0)
            cf = st.get('stratum:a10_boss_confirm', 0)
            an = st.get('stratum:a10_nonboss_anchor', 0) + st.get('stratum:a0_anchor', 0)
            tot_fl += fl
            tot_cf += cf
            tot_an += an
            pd = d.get('paired')
            if pd:
                a10_c += pd['control']
                a10_t += pd['treatment']
                a10_n += pd['complete_pairs']
                c_r = pd['control_rate_pp']
                t_r = pd['treatment_rate_pp']
                nt = pd['net']
                print(f'  {part:10s}: {c_r:5.2f}% -> {t_r:5.2f}% (net={nt:+d}) | flip={fl} conf={cf} anch={an}')
            else:
                vn = d.get('value_samples', 0)
                print(f'  {part:10s}: a0_anchor={an} val={vn}')
        if a10_n > 0:
            print(f'  A10 TOTAL : {a10_c}/{a10_n} ({100.0*a10_c/a10_n:.2f}%) -> {a10_t}/{a10_n} ({100.0*a10_t/a10_n:.2f}%) net={a10_t-a10_c:+d} | flip={tot_fl} conf={tot_cf} anch={tot_an}')

ds = root / 'distill' / 'summary.json'
if ds.exists():
    d = json.loads(ds.read_text(encoding='utf-8'))
    print('--- Stage 2A: Self-Distillation Trajectory (best_upd=' + str(d['best_update']) + ') ---')
    base_a10 = d['baseline']['a10']['win_rate_pp']
    for h in d.get('history', []):
        u = h['update']
        a10 = h['a10']
        a0 = h['a0']
        w10, n10, r10, b10 = a10['won'], a10['complete'], a10['win_rate_pp'], a10['boss3_rate_pp']
        w0, n0, r0 = a0['won'], a0['complete'], a0['win_rate_pp']
        akl = h.get('anchor_kl', 0.0)
        mark = ' <-- BEST' if u == d['best_update'] else ''
        print(f'  upd={u:4d}: A10={w10:3d}/{n10:3d} ({r10:5.2f}%, {r10-base_a10:+5.2f} pp, B3={b10:5.2f}%) | A0={w0:3d}/{n0:3d} ({r0:5.2f}%) aKL={akl:.4f}{mark}')

vs = root / 'value-refit' / 'summary.json'
if vs.exists():
    d = json.loads(vs.read_text(encoding='utf-8'))
    b = d['baseline']['a10_macro_bce']
    best_d = d['best']
    best = best_d['a10_macro_bce']
    b_au = best_d.get('boss3_auroc')
    b_ec = best_d.get('boss3_ece')
    bu = d['best_update']
    print(f'--- Stage 2B: Value Refit (best_upd={bu}) ---')
    print(f'  A10_macro_BCE: {b:.4f} -> {best:.4f} | Boss3_AUROC={b_au} ECE={b_ec}')

be = root / 'blind-eval'
if be.exists():
    sums = sorted(be.glob('*/summary.json'))
    if sums:
        print('--- Stage 3: Strictly Unseen Blind Paired Eval ---')
        for sp in sums:
            d = json.loads(sp.read_text(encoding='utf-8'))
            name = sp.parent.name
            f = d['full']
            fb = d['final_boss']
            rm = d.get('reverse_repeat_matches', 0)
            rt = d.get('reverse_repeat_total', 0)
            fc, fn, fcr = f['control'], f['complete_pairs'], f['control_rate_pp']
            ft, ftr, fnet, fdp, fp = f['treatment'], f['treatment_rate_pp'], f['net'], f['delta_pp'], f['exact_p_two_sided']
            bp, bq = fb['Policy_rate_pp'], fb['PUCT_rate_pp']
            print(f'  {name:24s}: {fc:4d}/{fn:4d} ({fcr:5.2f}%, B3={bp:5.2f}%) -> {ft:4d}/{fn:4d} ({ftr:5.2f}%, B3={bq:5.2f}%) | net={fnet:+d} ({fdp:+5.2f} pp, p={fp:.3e}) rep={rm}/{rt}')
"
    if [ -f "$LOG_FILE" ]; then
        echo "--- Tail of $LOG_FILE ---"
        tail -n 20 "$LOG_FILE"
    fi
}

case "$CMD" in
    envcheck)
        envcheck
        ;;
    smoke)
        envcheck
        run_pipeline_body smoke
        ;;
    start)
        envcheck
        if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            echo "Pipeline already running (PID=$(cat "$PID_FILE"))"
            exit 0
        fi
        mkdir -p "$OUT_ROOT"
        nohup bash "$0" _run_bg "$ENVS" >> "$LOG_FILE" 2>&1 < /dev/null &
        echo $! > "$PID_FILE"
        echo "Launched Stage 1 PIMC-PUCT Flywheel (Round $ROUND) in background: PID=$(cat "$PID_FILE")"
        echo "Log: $LOG_FILE"
        echo "Monitor with: ./scripts/run_server_puct_flywheel.sh status"
        ;;
    _run_bg)
        run_pipeline_body full
        ;;
    status)
        show_status
        ;;
    stop)
        if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
            PID="$(cat "$PID_FILE")"
            echo "Stopping Flywheel pipeline PID=$PID..."
            kill -INT "$PID" 2>/dev/null || true
            sleep 2
            kill -TERM "$PID" 2>/dev/null || true
            echo "Stopped."
        else
            echo "No active Flywheel pipeline."
        fi
        ;;
    *)
        echo "Usage: $0 {envcheck|smoke|start|status|stop} [envs]"
        exit 1
        ;;
esac
