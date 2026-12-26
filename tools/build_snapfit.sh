#!/usr/bin/env bash
# Build snapFIT (build12-vk) on Linux aarch64 (Qualcomm Snapdragon X Oryon ARMv8.6-A + i8mm + dotprod).
# Clones ggml-org/llama.cpp at the pinned base commit, installs snapFIT kernels,
# applies patches/snapfit-build12-llama-cpp.patch, compiles llama-server + llama-bench + test-fitq2-arm,
# and runs the 16-case ARM FITQ 2.0 kernel parity suite.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT_DIR/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
BASE_COMMIT="075e6c75d97b12089026c8cfa78256ae3ba183da"
ENABLE_VULKAN="${SNAPFIT_ENABLE_VULKAN:-OFF}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[snapFIT] Cloning llama.cpp at $BASE_COMMIT..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
    git -C "$LLAMA_DIR" checkout "$BASE_COMMIT"
fi

echo "[snapFIT] Installing kernels into $LLAMA_DIR..."
cp "$ROOT_DIR/kernels/fitq2_swar.h" "$LLAMA_DIR/ggml/include/fitq2_swar.h"
cp "$ROOT_DIR/kernels/ggml_fitq2_arm_i8mm.h" \
   "$ROOT_DIR/kernels/ggml_fitq2_arm_i8mm.cpp" \
   "$ROOT_DIR/kernels/snapfit_repack.h" \
   "$ROOT_DIR/kernels/snapfit_repack.cpp" \
   "$ROOT_DIR/kernels/snapfit_npu.h" \
   "$ROOT_DIR/kernels/snapfit_npu.cpp" \
   "$ROOT_DIR/kernels/snapfit_profile.h" \
   "$ROOT_DIR/kernels/snapfit_profile.cpp" \
   "$LLAMA_DIR/ggml/src/ggml-cpu/"

if git -C "$LLAMA_DIR" apply --check "$ROOT_DIR/patches/snapfit-build12-llama-cpp.patch" 2>/dev/null; then
    echo "[snapFIT] Applying patches/snapfit-build12-llama-cpp.patch..."
    git -C "$LLAMA_DIR" apply "$ROOT_DIR/patches/snapfit-build12-llama-cpp.patch"
else
    echo "[snapFIT] Patch already applied (or tree dirty); continuing..."
fi

ARCH_FLAGS="-mcpu=oryon-1+rng+crc+dotprod+i8mm+nosve+nosme -U__ARM_FEATURE_SVE -U__ARM_FEATURE_SME"

cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$ARCH_FLAGS" \
    -DCMAKE_CXX_FLAGS="$ARCH_FLAGS" \
    -DGGML_NATIVE=ON \
    -DGGML_CPU_REPACK=ON \
    -DGGML_VULKAN="$ENABLE_VULKAN" \
    -DLLAMA_BUILD_MTMD=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TOOLS=ON

cmake --build "$BUILD_DIR" --target llama-server llama-bench -j "$JOBS"

echo "[snapFIT] Compiling test-fitq2-arm..."
c++ -O3 -DNDEBUG $ARCH_FLAGS -fno-schedule-insns \
    -I"$LLAMA_DIR/ggml/include" -I"$LLAMA_DIR/ggml/src" -I"$LLAMA_DIR/ggml/src/ggml-cpu" \
    "$ROOT_DIR/tests/test-fitq2-arm.cpp" \
    "$LLAMA_DIR/ggml/src/ggml-cpu/ggml_fitq2_arm_i8mm.cpp" \
    -L"$BUILD_DIR/bin" -Wl,-rpath,'$ORIGIN' -lggml -lggml-base -lggml-cpu -lpthread -lm \
    -o "$BUILD_DIR/bin/test-fitq2-arm"

echo "[snapFIT] Running kernel parity test..."
"$BUILD_DIR/bin/test-fitq2-arm"

if [ -n "${SNAPFIT_HEXAGON_DIR:-}" ] && [ -f "$SNAPFIT_HEXAGON_DIR/include/ggml.h" ]; then
    echo "[snapFIT] Building NPU coprocessor (npud) against $SNAPFIT_HEXAGON_DIR..."
    COPROC_BUILD_DIR="${COPROC_BUILD_DIR:-${BUILD_DIR}-coprocessor}"
    cmake -S "$ROOT_DIR/coprocessor" -B "$COPROC_BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DSNAPFIT_HEXAGON_DIR="$SNAPFIT_HEXAGON_DIR"
    cmake --build "$COPROC_BUILD_DIR" --target npud -j "$JOBS"
    install -m 0755 "$COPROC_BUILD_DIR/npud" "$BUILD_DIR/bin/npud"
    echo "[snapFIT] Coprocessor built: $BUILD_DIR/bin/npud"
else
    echo "[snapFIT] SNAPFIT_HEXAGON_DIR unset; skipping coprocessor npud build."
fi

echo "[snapFIT] Build complete: $BUILD_DIR/bin/llama-server"
