// SPDX-License-Identifier: Apache-2.0
// IP-609 Snapdragon Oryon (ARMv8.6 FEAT_I8MM USMMLA + FEAT_DotProd USDOT) & Cross-ISA FITQ 2.0 Kernel Interface
// Zero L1D lookup-table gathers (pure 32-bit SWAR decode via fitq2_swar.h).
// Pre-swizzled O_DIRECT [N/16, K/16, W] slab reader + M=1 USDOT GEMV + M>=2 USMMLA GEMM + fused clamped_relu2 MoE FFN.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "ggml-cpu-impl.h"
#include "../include/fitq2_swar.h"

#ifdef __cplusplus
#include <vector>
extern "C" {
#endif

// Magic tags for O_DIRECT 4096-byte-aligned Snapdragon GGUF FITQ 2.0 slabs
static constexpr uint32_t FITQ2_SNAP_MATRIX_MAGIC = 0x32515446u; // "FTQ2" LE
static constexpr uint32_t FITQ2_SNAP_PAIR_MAGIC   = 0x50325146u; // "FQ2P" LE
static constexpr uint16_t FITQ2_SNAP_VERSION      = 2u;
static constexpr uint16_t FITQ2_SWIZZLE_ORYON_NT_KT_V1 = 1u;     // [N/16, K/16, W] output-tile-major u32
static constexpr uint32_t FITQ2_FLAG_REORDER_DELTANET_24x3 = 1u; // permute [24, 3, block] -> [3, 24, block] on output

// 64-byte cacheline-aligned header preceding each pre-swizzled FITQ 2.0 matrix slab
struct Fitq2SnapMatrixHeader {
    uint32_t magic;          // FITQ2_SNAP_MATRIX_MAGIC ("FTQ2")
    uint16_t version;        // FITQ2_SNAP_VERSION (2)
    uint16_t swizzle_kind;   // FITQ2_SWIZZLE_ORYON_NT_KT_V1 (1)
    int32_t  code_id;        // fitq2::CodeId (.fitq marker ID: 20150, 20175, 2020, 10325, ..., 8)
    uint32_t rows_n;         // N output rows (multiple of 16; multiple of 128 on NemoChonk)
    uint32_t cols_k;         // K input cols  (multiple of 16; multiple of 128 on NemoChonk)
    uint16_t words_per_tile; // u32 words per 16x16 tile (2 * k_x4; 64 for tiled plain8)
    int16_t  centre_x2;      // exact 2 * centre (integer for all 16 FITQ 2.0 codes)
    uint32_t unit_bits;      // IEEE-754 binary32 bits of canonical code unit (0x3F800000 for plain8)
    uint16_t rot_in;         // input Hadamard block size (128 standard; 1 = identity/already rotated)
    uint16_t rot_out;        // output Hadamard block size (128 standard; 1 = identity/rotated output)
    uint32_t off_suh_bits;   // byte offset from header start to packed 1-bit suh [ceil(K/32) u32] (bit=1 -> -1)
    uint32_t off_svh_bits;   // byte offset from header start to packed 1-bit svh [ceil(N/32) u32] (bit=1 -> -1)
    uint32_t off_svh_zero;   // byte offset from header start to dead-row bitmask [ceil(N/32) u32] (0 if none; bit=1 -> 0.0f)
    uint32_t off_srow_f32;   // byte offset from header start to FP32 s_row [N]
    uint32_t off_tiles_u32;  // byte offset from header start to [N/16, K/16, W] u32 tiles (64B aligned)
    uint32_t total_bytes;    // unpadded payload byte count
    uint32_t crc32_tag;      // CRC32 / integrity tag (0 if unset)
    uint32_t flags;          // bit 0: FITQ2_FLAG_REORDER_DELTANET_24x3 (pad to 64 bytes)
};
#ifdef __cplusplus
static_assert(sizeof(Fitq2SnapMatrixHeader) == 64, "Fitq2SnapMatrixHeader must be exactly 64 bytes");
#endif

// 64-byte cacheline-aligned header for a 4096-byte-aligned paired (w1, w2) routed expert O_DIRECT slab
struct Fitq2SnapExpertPairHeader {
    uint32_t magic;               // FITQ2_SNAP_PAIR_MAGIC ("FQ2P")
    uint16_t version;             // FITQ2_SNAP_VERSION (2)
    uint16_t flags;               // bit 0: 4096-byte O_DIRECT aligned
    uint32_t layer_id;            // Megatron / GGUF block index (0..39)
    uint32_t expert_id;           // Expert index (0..511)
    uint32_t latent_dim;          // K1 = N2 = 768 on NemoChonk-Nano
    uint32_t ffn_dim;             // N1 = K2 = 4096 on NemoChonk-Nano
    int32_t  w1_code_id;          // FITQ 2.0 code ID of w1 (up_proj [4096, 768])
    int32_t  w2_code_id;          // FITQ 2.0 code ID of w2 (down_proj [768, 4096])
    uint32_t w1_offset;           // byte offset from pair slab start to w1 Fitq2SnapMatrixHeader (64B aligned)
    uint32_t w1_bytes;            // byte size of w1 matrix payload
    uint32_t w2_offset;           // byte offset from pair slab start to w2 Fitq2SnapMatrixHeader (64B aligned)
    uint32_t w2_bytes;            // byte size of w2 matrix payload
    uint32_t total_aligned_bytes; // 4096-byte-aligned total pair slab size for single-pread O_DIRECT
    float    relu2_cap;           // NemoChonk clamped_relu2 softcap (16.0f)
    uint32_t reserved0;
    uint32_t reserved1;           // pad to 64 bytes (zero)
};
#ifdef __cplusplus
static_assert(sizeof(Fitq2SnapExpertPairHeader) == 64, "Fitq2SnapExpertPairHeader must be exactly 64 bytes");
#endif

// 32-byte index row stored in GGUF tensor `blk.<L>.ffn_exps.fitq2_idx` (I32 [512, 8])
struct Fitq2SnapExpertIndexEntry {
    uint32_t pair_offset_bytes; // 4096-byte aligned offset inside `blk.<L>.ffn_exps.fitq2_slab`
    uint32_t pair_aligned_bytes;// 4096-byte aligned length for single-pread O_DIRECT
    uint32_t w1_rel_offset;     // offset of w1 Fitq2SnapMatrixHeader relative to pair start
    uint32_t w1_bytes;          // unpadded w1 slab bytes
    uint32_t w2_rel_offset;     // offset of w2 Fitq2SnapMatrixHeader relative to pair start
    uint32_t w2_bytes;          // unpadded w2 slab bytes
    int32_t  w1_code_id;        // w1 FITQ 2.0 code ID
    int32_t  w2_code_id;        // w2 FITQ 2.0 code ID
};
#ifdef __cplusplus
static_assert(sizeof(Fitq2SnapExpertIndexEntry) == 32, "Fitq2SnapExpertIndexEntry must be 32 bytes");
#endif

// Validated zero-copy view over an in-memory or mmap/O_DIRECT matrix slab
struct Fitq2SnapMatrixView {
    int32_t         code_id;
    int             rows_n;
    int             cols_k;
    int             words_per_tile;
    int             centre_x2;
    float           unit;
    int             rot_in;
    int             rot_out;
    uint32_t        flags;
    const uint32_t* suh_bits;   // [ceil(cols_k / 32)] (may be nullptr if rot_in == 1 and all +1)
    const uint32_t* svh_bits;   // [ceil(rows_n / 32)] (may be nullptr if rot_out == 1 and all +1)
    const uint32_t* svh_zero;   // [ceil(rows_n / 32)] (nullptr when no dead rows exist)
    const float*    srow_f32;   // [rows_n]
    const uint32_t* tiles_u32;  // [rows_n / 16, cols_k / 16, words_per_tile]
};

// Runtime ISA capability queries
bool ggml_fitq2_cpu_has_i8mm(void);
bool ggml_fitq2_cpu_has_dotprod(void);
const char* ggml_fitq2_active_isa_name(void);

// Zero-copy slab validators (return true on valid bounds/magic/alignment)
bool fitq2_snap_validate_matrix_slab(const void* slab_data, size_t max_bytes, Fitq2SnapMatrixView* out_view);
bool fitq2_snap_validate_pair_slab(
    const void* slab_data,
    size_t max_bytes,
    Fitq2SnapMatrixView* out_w1,
    Fitq2SnapMatrixView* out_w2,
    float* out_relu2_cap);

// Dequantize one 128-row output group (rows [group128*128 .. +127]) of an FTQ2 slab to unrotated row-major FP32 [128, cols_k].
// Accounts for FITQ2 output Hadamard H_rot_out and svh/svh_zero signs; returns false on invalid slab or rot_out > 128.
bool ggml_fitq2_dequant_group128_f32(
    const void* ftq2_blob,
    size_t blob_bytes,
    int group128,
    float* dst_128xK);

bool ggml_fitq2_compute_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
} // extern "C"

namespace ggml_fitq2 {

// Pre-rotated & block-128 dynamically quantized A8 activation workspace.
// Holds both linear int8 rows [M, K] (for M=1 USDOT GEMV) and pre-zipped 2x8 int8 micro-tiles
// [ceil(M/2), K/a8_blk, a8_blk/8, 16] (for M>=2 single-load USMMLA GEMM).
struct Fitq2A8Activations {
    int M = 0;
    int K = 0;
    int a8_block = 128;
    int blocks_per_row = 0;
    int m_pairs = 0;
    std::vector<int8_t>  q8_linear; // [M, K]
    std::vector<int8_t>  q8_mm2x8;  // [m_pairs, blocks_per_row, a8_block / 8, 16] (8 bytes tok 2p | 8 bytes tok 2p+1)
    std::vector<float>   sx;        // [M, blocks_per_row]
    std::vector<int32_t> sum_a;     // [M, blocks_per_row]
};

// Fast 128-wide NEON/AVX2/scalar Walsh-Hadamard transform in-place
void fitq2_hadamard_inplace_f32(float* x, int block_size);

// Allocate/resize A8 workspace once on thread 0, then quantize & pack disjoint [m_begin, m_end) rows across threads.
void fitq2_prepare_activations_a8(
    int M,
    int K,
    int rot_in,
    Fitq2A8Activations& out_a8,
    bool build_mm2x8 = true);

void fitq2_quantize_activations_a8_rows(
    const float* x_f32,          // [M, x_stride_floats]
    size_t x_stride_floats,      // >= K
    int M,
    int K,
    int rot_in,
    const uint32_t* suh_bits,
    Fitq2A8Activations& out_a8,
    int m_begin,                 // must be even when build_mm2x8 && threading across pairs
    int m_end,
    bool build_mm2x8 = true);

// Apply suh 1-bit signs + block Hadamard (rot_in) + per-block symmetric int8 quantization + optional USMMLA 2x8 packing
void fitq2_quantize_activations_a8(
    const float* x_f32,          // [M, K]
    int M,
    int K,
    int rot_in,                  // 128 standard (or 64/32/16/1)
    const uint32_t* suh_bits,    // [ceil(K/32)] packed 1-bit signs (nullptr = all +1)
    Fitq2A8Activations& out_a8,
    bool build_mm2x8 = true);

// Pack already-quantized int8 activations [M, K] into Fitq2A8Activations (used by exact integer MAC oracle tests)
void fitq2_pack_raw_int8_activations(
    const int8_t* a_s8,          // [M, K]
    const float* sx_opt,         // [M, blocks_per_row] or nullptr (defaults to 1.0f)
    int M,
    int K,
    int a8_block,
    Fitq2A8Activations& out_a8);

// Exact integer u8 x s8 -> s32 raw MAC entrypoints (for bit-exact 0-error integer oracle verification):
// Computes raw_acc[m, n] = sum_{k=0..K-1} q_u8[n, k] * a_s8[m, k] in exact int32!
void fitq2_raw_mac_oracle_s32(
    const Fitq2SnapMatrixView& mat,
    const int8_t* a_s8,          // [M, K]
    int M,
    int32_t* out_acc_s32);       // [M, N]

void fitq2_raw_mac_usdot_s32(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    int32_t* out_acc_s32,        // [M, N]
    int ith = 0,
    int nth = 1);

void fitq2_raw_mac_usmmla_s32(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    int32_t* out_acc_s32,        // [M, N]
    int ith = 0,
    int nth = 1);

// Production M=1 Decode GEMV (USDOT on FEAT_I8MM, SDOT on ARMv8.4 DotProd, AVX2 on x86_64, scalar fallback)
void ggml_vec_dot_fitq2_q8_usdot(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,              // [M, N]
    int ith = 0,
    int nth = 1);

// Production M=1 Decode GEMV over an explicit [nt_begin, nt_end) 16-row tile slice (aligned to rot_out / 16)
void ggml_vec_dot_fitq2_q8_usdot_range(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,              // [M, N]
    int nt_begin,
    int nt_end);

// Production M>=2 Prompt Prefill GEMM (USMMLA 2x8 x 8x2 -> 2x2 on FEAT_I8MM, 2x throughput over USDOT; supports any M>=1)
void ggml_gemm_fitq2_q8_usmmla(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,              // [M, N]
    int ith = 0,
    int nth = 1);

// Production M>=2 Prompt Prefill GEMM over an explicit [nt_begin, nt_end) 16-row tile slice (aligned to rot_out / 16)
void ggml_gemm_fitq2_q8_usmmla_range(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,              // [M, N]
    int nt_begin,
    int nt_end);

// End-to-end linear projection y = W * x (auto-dispatches M==1 to USDOT and M>=2 to USMMLA)
void ggml_mul_mat_fitq2_f32(
    const Fitq2SnapMatrixView& mat,
    const float* x_f32,          // [M, K]
    int M,
    float* dst_f32,              // [M, N]
    Fitq2A8Activations* scratch = nullptr,
    int ith = 0,
    int nth = 1);

// Fused NemoChonk routed expert w1 [4096, 768] -> clamped_relu2(x) = max(0, cap*tanh(x/cap))^2 -> w2 [768, 4096]
// Fuses w1 output Hadamard + svh1 + clamped_relu2 + w2 suh2 + w2 input Hadamard + w2 A8 quantize/2x8 pack in L1D!
// If accumulate_into_dst == true, performs dst[m, j] += routing_scale * y2[m, j].
void ggml_fitq2_expert_ffn_clamped_relu2(
    const Fitq2SnapMatrixView& w1,
    const Fitq2SnapMatrixView& w2,
    const float* x_latent_f32,   // [M, K1] (K1 = 768)
    int M,
    float* dst_latent_f32,       // [M, N2] (N2 = 768)
    float relu2_cap = 16.0f,
    float routing_scale = 1.0f,
    bool accumulate_into_dst = false,
    int n_threads = 1);

// Reference FP64 dequantizer for pre-swizzled Fitq2SnapMatrixView -> full unrotated W_f64 [N, K]
void fitq2_dequantize_matrix_fp64(
    const Fitq2SnapMatrixView& mat,
    double* out_w_nk_f64);       // [rows_n, cols_k]

} // namespace ggml_fitq2
#endif
