// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid: Bit-exact zero-error runtime repacking (PLAIN5 / PLAIN6 / PLAIN8)
// for FITQ 2.0 matrices on ARMv8.6 I8MM + DotProd (Snapdragon Oryon).
#pragma once

#include <stddef.h>
#include <stdint.h>

struct ggml_tensor;
struct Fitq2SnapMatrixView;

#ifdef __cplusplus
extern "C" {
#endif

// Scan loaded model tensors (FTQ2 dense slabs and optionally FTQG expert slabs)
// and repack eligible slow-SWAR slabs into bit-exact PLAIN5/PLAIN6/PLAIN8 tiles
// within SNAPFIT_REPACK_MB (default: auto = MemAvailable - 4500 MiB, capped at 8192 MiB; 0 disables).
// Returns number of repacked slabs.
size_t snapfit_repack_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count);

// Release all repacked slab buffers on model teardown.
void snapfit_repack_shutdown(void);

// Query repacked slab metadata (for Adreno Vulkan decode integration).
// Returns kind (0=none, 5=PLAIN5, 6=PLAIN6, 8=PLAIN8) and writes data pointer & byte size.
int snapfit_repack_lookup_raw(
    const void * tiles_u32,
    const uint8_t ** out_data,
    size_t * out_bytes);

#ifdef __cplusplus
} // extern "C"

namespace ggml_fitq2 {
struct Fitq2A8Activations;

// Fast bit-exact M=1 USDOT kernel on repacked slab (returns false if not repacked or M != 1).
bool snapfit_repack_try_usdot_range(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end);

// Fast bit-exact M>=2 USMMLA kernel on repacked slab (returns false if not repacked or M < 2).
bool snapfit_repack_try_usmmla_range(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end);

// Pack a single validated Fitq2SnapMatrixView into dst_buf (exact 0-error); used by init & unit tests.
// kind: 5 (160 B/tile), 6 (192 B/tile), or 8 (256 B/tile).
bool snapfit_repack_pack_view(
    const Fitq2SnapMatrixView & mat,
    int kind,
    uint8_t * dst_buf,
    int n_threads);

// Direct test helpers (bypassing global map) for standalone 0-error parity verification.
void snapfit_repack_run_m1_raw(
    const Fitq2SnapMatrixView & mat,
    int kind,
    const uint8_t * repacked_data,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end);

void snapfit_repack_run_usmmla_raw(
    const Fitq2SnapMatrixView & mat,
    int kind,
    const uint8_t * repacked_data,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end);

} // namespace ggml_fitq2
#endif
