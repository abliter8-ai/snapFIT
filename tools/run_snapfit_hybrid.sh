#!/usr/bin/env bash
# snapFIT Hybrid launcher: starts N Hexagon NPU coprocessor daemons (npud) on HTP0:0
# with per-process IOVA caps, runs the target command under MemorySwapMax=0 when
# systemd-run is available, shuts down npud gracefully via SIGTERM (never SIGKILL),
# and reports the /proc/meminfo unaccounted memory delta.
set -uo pipefail

NPROC="${SNAPFIT_NPU_PROCS:-4}"
export SNAPFIT_NPU_MAX_MB="${SNAPFIT_NPU_MAX_MB:-900,2050,2050,2050}"
NPU_MAX_MB_LIST="${NPUD_MAX_MB:-950,2150,2150,2150}"
export SNAPFIT_NPU_IO_MB="${SNAPFIT_NPU_IO_MB:-256}"

RUN_DIR="${SNAPFIT_NPU_RUN_DIR:-/tmp/snapfit_npu_run}"
LOG_DIR="${SNAPFIT_NPU_LOG_DIR:-$RUN_DIR/logs}"
BIN_DIR="${SNAPFIT_BIN_DIR:-$(pwd)/build/bin}"

if [[ -n "${SNAPFIT_NPU_LIB:-}" ]]; then
  NPU_LIB="${SNAPFIT_NPU_LIB}"
else
  NPU_LIB="/usr/lib/dsp/cdsp"
  for _cand in \
    "${BIN_DIR}" \
    "${HOME}/inference/q9b-handoff/npu-iq/lib" \
    "/usr/lib/dsp/cdsp"; do
    if compgen -G "${_cand}/libggml-htp-*.so*" >/dev/null 2>&1 || compgen -G "${_cand}/libggml-hexagon.so*" >/dev/null 2>&1; then
      NPU_LIB="${_cand}"
      break
    fi
  done
fi

if [[ -n "${SNAPFIT_FASTRPC_LIB:-}" ]]; then
  FASTRPC_LIB="${SNAPFIT_FASTRPC_LIB}"
else
  FASTRPC_LIB="/usr/lib/aarch64-linux-gnu"
  for _cand in \
    "${BIN_DIR}" \
    "${HOME}/inference/qwen4-lane/fastrpc" \
    "${HOME}/inference/ip549/fastrpc-lane" \
    "${HOME}/inference/fastrpc-runtime/lib" \
    "/usr/lib/aarch64-linux-gnu"; do
    if compgen -G "${_cand}/libcdsprpc.so*" >/dev/null 2>&1; then
      FASTRPC_LIB="${_cand}"
      break
    fi
  done
fi
if [ -n "${SNAPFIT_NPUD_BIN:-}" ]; then
    NPUD_BIN="$SNAPFIT_NPUD_BIN"
elif [ -x "$BIN_DIR/npud" ]; then
    NPUD_BIN="$BIN_DIR/npud"
else
    NPUD_BIN="npud"
fi

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <command...>" >&2
    exit 2
fi

read_unacc_kb() {
    awk '
        /^MemTotal:/    { total=$2 }
        /^MemFree:/     { free=$2 }
        /^Buffers:/     { buf=$2 }
        /^Cached:/      { cached=$2 }
        /^SwapCached:/  { swapc=$2 }
        /^Slab:/        { slab=$2 }
        /^AnonPages:/   { anon=$2 }
        /^KernelStack:/ { kstack=$2 }
        /^PageTables:/  { pt=$2 }
        END {
            printf "%.0f\n", total - free - buf - cached - swapc - slab - anon - kstack - pt
        }
    ' /proc/meminfo 2>/dev/null || echo 0
}

mkdir -p "$RUN_DIR" "$LOG_DIR"
rm -f "$RUN_DIR"/npud.*.sock
NPUD_PIDS=()
CHILD_PID=""
CLEANED=0
UNACC_BEFORE_KB="$(read_unacc_kb)"

cleanup() {
    local rc=$?
    [ "$CLEANED" -eq 1 ] && return "$rc"
    CLEANED=1
    if [ -n "${CHILD_PID:-}" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        pkill -TERM -P "$CHILD_PID" 2>/dev/null || true
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    for pid in "${NPUD_PIDS[@]:-}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    # Wait up to 30s cleanly for npud + CDSP session close (never kill -9)
    for _ in $(seq 1 150); do
        local alive=0
        for pid in "${NPUD_PIDS[@]:-}"; do
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
            fi
        done
        [ "$alive" -eq 0 ] && break
        sleep 0.2
    done
    rm -f "$RUN_DIR"/npud.*.sock
    sleep 2
    local unacc_after_kb="$UNACC_BEFORE_KB"
    for _ in $(seq 1 16); do
        unacc_after_kb="$(read_unacc_kb)"
        if [ $((unacc_after_kb - UNACC_BEFORE_KB)) -lt 32768 ]; then
            break
        fi
        sleep 0.5
    done
    local delta_kb=$((unacc_after_kb - UNACC_BEFORE_KB))
    echo "[snapfit-npu] Unacc before=${UNACC_BEFORE_KB} kB after=${unacc_after_kb} kB delta=${delta_kb} kB ($((delta_kb / 1024)) MiB)" >&2
    return "$rc"
}

on_sig() {
    if [ -n "${CHILD_PID:-}" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        pkill -TERM -P "$CHILD_PID" 2>/dev/null || true
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    exit 143
}

trap cleanup EXIT
trap on_sig INT TERM

for _ in $(seq 1 50); do
    pgrep -x npud >/dev/null || break
    sleep 0.2
done

IFS=',' read -ra CAP_ARR <<< "$NPU_MAX_MB_LIST"
SOCKS=""
if [ "$NPROC" -gt 0 ]; then
    if ! command -v "$NPUD_BIN" >/dev/null 2>&1 && [ ! -x "$NPUD_BIN" ]; then
        echo "[snapfit-npu] warning: npud binary not found ($NPUD_BIN); running CPU-only" >&2
        unset SNAPFIT_NPU || true
    else
        for i in $(seq 0 $((NPROC - 1))); do
            sock="$RUN_DIR/npud.$$.$i.sock"
            cap_idx="$i"
            [ "$cap_idx" -ge "${#CAP_ARR[@]}" ] && cap_idx=$((${#CAP_ARR[@]} - 1))
            cap_mb="${CAP_ARR[$cap_idx]}"
            (
                export LD_LIBRARY_PATH="${FASTRPC_LIB}:${NPU_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                export ADSP_LIBRARY_PATH="${NPU_LIB};/usr/lib/dsp/cdsp"
                export DSPQUEUE_QUEUE_MONITOR="async:1"
                export GGML_HEXAGON_POWER_MODE="${GGML_HEXAGON_POWER_MODE:-sustained_high_performance}"
                export GGML_HEXAGON_MBUF="${GGML_HEXAGON_MBUF:-256,256}"
                export GGML_HEXAGON_DEVICES="HTP0:0"
                export GGML_HEXAGON_MM_SELECT="${GGML_HEXAGON_MM_SELECT:-2}"
                export NPUD_MAX_MB="$cap_mb"
                exec "$NPUD_BIN" "$sock" HTP0:0
            ) >> "$LOG_DIR/npud.$$.$i.log" 2>&1 &
            NPUD_PIDS+=("$!")
            SOCKS="${SOCKS:+$SOCKS,}$sock"
        done

        up=1
        for sock in ${SOCKS//,/ }; do
            ready=0
            for _ in $(seq 1 150); do
                if [ -S "$sock" ]; then
                    ready=1
                    break
                fi
                sleep 0.1
            done
            [ "$ready" -eq 0 ] && up=0
        done
        if [ "$up" -eq 1 ]; then
            export SNAPFIT_NPU="$SOCKS"
        else
            echo "[snapfit-npu] warning: npud socket failed to appear; running CPU-only" >&2
            unset SNAPFIT_NPU || true
        fi
    fi
else
    unset SNAPFIT_NPU || true
fi

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -p MemorySwapMax=0 true >/dev/null 2>&1; then
    systemd-run --user --scope -p MemorySwapMax=0 -- "$@" &
else
    "$@" &
fi
CHILD_PID=$!
wait "$CHILD_PID"
