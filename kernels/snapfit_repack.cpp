// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid: Bit-exact zero-error runtime repacking (PLAIN5 / PLAIN6 / PLAIN8)
// for FITQ 2.0 matrices on ARMv8.6 I8MM + DotProd (Snapdragon Oryon).
//
// Every FITQ 2.0 code decodes each 16x16 tile into small unsigned integers q in [0, Qmax]:
//   fq1p25/fq1p5/fq1p75 : q <= 30  -> PLAIN5 (160 B/tile = 5.0 bpw: 128B lo4 + 32B hi1)
//   fq2..fq4p5          : q <= 57  -> PLAIN6 (192 B/tile = 6.0 bpw: 128B lo4 + 64B hi2)
//   fq5/fq5p5/fq6       : q <= 240 -> PLAIN8 (256 B/tile = 8.0 bpw: 256B u8)
// Unpacking once at load time preserves exact 0-error FITQ 2.0 integer weights while pushing
// M=1 CPU decode from 20-58 GB/s to 103-112 GB/s (LPDDR5X bus saturation).

#include "snapfit_repack.h"
#include "ggml-backend.h"
#include "ggml_fitq2_arm_i8mm.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace {

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
#define SNAPFIT_REPACK_HAS_I8MM 1
#else
#define SNAPFIT_REPACK_HAS_I8MM 0
#endif

struct RepackedEntry {
    int        kind   = 0;        // 5, 6, or 8
    int        rows_n = 0;
    int        cols_k = 0;
    uint8_t *  data   = nullptr;  // 64B-aligned allocation
    size_t     bytes  = 0;
};

struct RepackState {
    std::mutex                                          mu;
    std::atomic<bool>                                   ready{false};
    std::unordered_map<const void *, RepackedEntry>     map;
    size_t                                              total_bytes = 0;
};

RepackState g_rp;

inline size_t bytes_per_tile_for_kind(int kind) {
    if (kind == 5) return 160;
    if (kind == 6) return 192;
    if (kind == 8) return 256;
    return 0;
}

// Return target bit-exact kind (0 = keep native FITQ2) and priority score (higher = pack first).
int choose_repack_kind(int32_t code_id, bool allow_fq2, double * out_priority) {
    (void)allow_fq2;
    switch (code_id) {
        // Priority = Cold-DRAM M=1 ms saved per extra byte (measured on Purwa Oryon build12)
        case fitq2::CODE_FQ4P5:  *out_priority = 12.0; return 6;
        case fitq2::CODE_FQ6:    *out_priority = 10.0; return 8; // 0.292 -> 0.210 ms (+33% B)
        case fitq2::CODE_FQ5P5:  *out_priority =  9.5; return 8;
        case fitq2::CODE_FQ5:    *out_priority =  8.5; return 8; // 0.323 -> 0.208 ms (+60% B)
        case fitq2::CODE_FQ4:    *out_priority =  8.0; return 6; // 0.269 -> 0.192 ms (+50% B)
        case fitq2::CODE_FQ3P5:  *out_priority =  7.5; return 6; // 0.258 -> 0.192 ms (+71% B)
        case fitq2::CODE_FQ2P5:  *out_priority =  5.5; return 6; // 0.262 -> 0.192 ms (+140% B)
        // Low-bpw codes stay native FITQ2 in build12 (within ~12-24% of repack while saving 2.0x-3.3x DRAM)
        case fitq2::CODE_FQ3:    // 0.220 -> 0.189 ms (2.00x DRAM saving)
        case fitq2::CODE_FQ2:    // 0.219 -> 0.190 ms (3.00x DRAM saving)
        case fitq2::CODE_FQ1P75: // 0.229 -> 0.185 ms (2.86x DRAM saving)
        case fitq2::CODE_FQ1P5:  // 0.216 -> 0.193 ms (3.33x DRAM saving)
        case fitq2::CODE_FQ1P25:
        default:
            *out_priority = 0.0;
            return 0;
    }
}

bool is_addr_file_backed_mmap(uintptr_t addr) {
#if defined(__linux__)
    FILE * f = std::fopen("/proc/self/maps", "r");
    if (!f) return false;
    char line[512];
    bool backed = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) == 3) {
            if (addr >= static_cast<uintptr_t>(lo) && addr < static_cast<uintptr_t>(hi)) {
                // File-backed mapping has a path starting with '/' after inode field
                const char * slash = std::strchr(line, '/');
                backed = (slash != nullptr);
                break;
            }
        }
    }
    std::fclose(f);
    return backed;
#else
    (void)addr;
    return false;
#endif
}

size_t read_mem_available_mb() {
#if defined(__linux__)
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            kb = static_cast<size_t>(std::strtoull(line + 13, nullptr, 10));
            break;
        }
    }
    std::fclose(f);
    return kb / 1024;
#else
    return 0;
#endif
}

inline void pack_one_tile_u8(const uint8_t * s, uint8_t * d, int kind) {
    if (kind == 8) {
        std::memcpy(d, s, 256);
        return;
    }
    for (int p = 0; p < 8; ++p) {
        const uint8_t * r0 = s + (2 * p + 0) * 16;
        const uint8_t * r1 = s + (2 * p + 1) * 16;
        for (int k = 0; k < 16; ++k) {
            d[p * 16 + k] = static_cast<uint8_t>((r0[k] & 0x0Fu) | ((r1[k] & 0x0Fu) << 4));
        }
    }
    if (kind == 6) {
        for (int q = 0; q < 4; ++q) {
            const uint8_t * r0 = s + (4 * q + 0) * 16;
            const uint8_t * r1 = s + (4 * q + 1) * 16;
            const uint8_t * r2 = s + (4 * q + 2) * 16;
            const uint8_t * r3 = s + (4 * q + 3) * 16;
            for (int k = 0; k < 16; ++k) {
                d[128 + q * 16 + k] = static_cast<uint8_t>(
                      ((r0[k] >> 4) & 3u)
                    | (((r1[k] >> 4) & 3u) << 2)
                    | (((r2[k] >> 4) & 3u) << 4)
                    | (((r3[k] >> 4) & 3u) << 6));
            }
        }
    } else if (kind == 5) {
        for (int o = 0; o < 2; ++o) {
            for (int k = 0; k < 16; ++k) {
                uint8_t b = 0;
                for (int j = 0; j < 8; ++j) {
                    b |= static_cast<uint8_t>(((s[(8 * o + j) * 16 + k] >> 4) & 1u) << j);
                }
                d[128 + o * 16 + k] = b;
            }
        }
    }
}

void shutdown_locked() {
    g_rp.ready.store(false, std::memory_order_release);
    for (auto & kv : g_rp.map) {
        std::free(kv.second.data);
    }
    g_rp.map.clear();
    g_rp.total_bytes = 0;
}

#if SNAPFIT_REPACK_HAS_I8MM

// Process one 16x16 tile into 8 row-pairs (16 rows) with zero stack spills.
// Note: caller supplies 2-pair (4-token) or 1-pair (2-token) activation vectors.
template <int Kind, bool TwoPairs>
__attribute__((always_inline)) inline void accum_tile_usmmla(
    const uint8_t * t,
    int8x16_t b0_h0, int8x16_t b0_h1,
    int8x16_t b1_h0, int8x16_t b1_h1,
    int32x4_t (&acc0)[8],
    int32x4_t (&acc1)[8]) {

    auto do_pair = [&](int rp, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
        const uint64x2_t vq0 = vreinterpretq_u64_u8(r0);
        const uint64x2_t vq1 = vreinterpretq_u64_u8(r1);
        const uint8x16_t va_h0 = vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1));
        const uint8x16_t va_h1 = vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1));
        acc0[rp] = vusmmlaq_s32(acc0[rp], va_h0, b0_h0);
        acc0[rp] = vusmmlaq_s32(acc0[rp], va_h1, b0_h1);
        if constexpr (TwoPairs) {
            acc1[rp] = vusmmlaq_s32(acc1[rp], va_h0, b1_h0);
            acc1[rp] = vusmmlaq_s32(acc1[rp], va_h1, b1_h1);
        }
    };

    if constexpr (Kind == 8) {
        for (int rp = 0; rp < 8; ++rp) {
            const uint8x16_t r0 = vld1q_u8(t + (2 * rp + 0) * 16);
            const uint8x16_t r1 = vld1q_u8(t + (2 * rp + 1) * 16);
            do_pair(rp, r0, r1);
        }
    } else if constexpr (Kind == 6) {
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t v30 = vdupq_n_u8(0x30u);
        for (int q = 0; q < 4; ++q) {
            const uint8x16_t hi = vld1q_u8(t + 128 + q * 16);
            {
                const uint8x16_t lo01 = vld1q_u8(t + (2 * q + 0) * 16);
                const uint8x16_t r0 = vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(vshlq_n_u8(hi, 4), v30));
                const uint8x16_t r1 = vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshlq_n_u8(hi, 2), v30));
                do_pair(2 * q + 0, r0, r1);
            }
            {
                const uint8x16_t lo23 = vld1q_u8(t + (2 * q + 1) * 16);
                const uint8x16_t r2 = vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(hi, v30));
                const uint8x16_t r3 = vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshrq_n_u8(hi, 2), v30));
                do_pair(2 * q + 1, r2, r3);
            }
        }
    } else { // Kind == 5
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t v10 = vdupq_n_u8(0x10u);
        for (int o = 0; o < 2; ++o) {
            const uint8x16_t hi = vld1q_u8(t + 128 + o * 16);
            {
                const uint8x16_t l0 = vld1q_u8(t + (4 * o + 0) * 16);
                const uint8x16_t r0 = vorrq_u8(vandq_u8(l0, v0f), vandq_u8(vshlq_n_u8(hi, 4), v10));
                const uint8x16_t r1 = vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(hi, 3), v10));
                do_pair(4 * o + 0, r0, r1);
            }
            {
                const uint8x16_t l1 = vld1q_u8(t + (4 * o + 1) * 16);
                const uint8x16_t r2 = vorrq_u8(vandq_u8(l1, v0f), vandq_u8(vshlq_n_u8(hi, 2), v10));
                const uint8x16_t r3 = vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshlq_n_u8(hi, 1), v10));
                do_pair(4 * o + 1, r2, r3);
            }
            {
                const uint8x16_t l2 = vld1q_u8(t + (4 * o + 2) * 16);
                const uint8x16_t r4 = vorrq_u8(vandq_u8(l2, v0f), vandq_u8(hi, v10));
                const uint8x16_t r5 = vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(hi, 1), v10));
                do_pair(4 * o + 2, r4, r5);
            }
            {
                const uint8x16_t l3 = vld1q_u8(t + (4 * o + 3) * 16);
                const uint8x16_t r6 = vorrq_u8(vandq_u8(l3, v0f), vandq_u8(vshrq_n_u8(hi, 2), v10));
                const uint8x16_t r7 = vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(hi, 3), v10));
                do_pair(4 * o + 3, r6, r7);
            }
        }
    }
}

template <int Kind>
__attribute__((noinline))
void kernel_repack_m1_neon(
    const Fitq2SnapMatrixView & mat,
    const uint8_t * repacked,
    const ggml_fitq2::Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {

    constexpr size_t BPT = (Kind == 8) ? 256 : (Kind == 6 ? 192 : 160);
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int32_t c2 = mat.centre_x2;
    const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);
    const int8_t * a_ptr = a8.q8_linear.data();

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint8_t * nt_base = repacked + static_cast<size_t>(nt) * kt_total * BPT;
        float32x4_t facc_v[4] = {
            vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
        };

        for (int kb = 0; kb < n_blk; ++kb) {
            int32x4_t acc[16];
            for (int r = 0; r < 16; ++r) acc[r] = vdupq_n_s32(0);

            const int kt_base = kb * tiles_per_blk;
            for (int sub = 0; sub < tiles_per_blk; ++sub) {
                const int kt = kt_base + sub;
                const uint8_t * t = nt_base + static_cast<size_t>(kt) * BPT;
                if (kt + 2 < kt_total) {
                    const uint8_t * pf = t + 2 * BPT;
                    __builtin_prefetch(pf, 0, 3);
                    __builtin_prefetch(pf + 64, 0, 3);
                    __builtin_prefetch(pf + 128, 0, 3);
                    if constexpr (BPT > 192) __builtin_prefetch(pf + 192, 0, 3);
                }
                const int8x16_t vx = vld1q_s8(a_ptr + kt * 16);
                if constexpr (Kind == 8) {
                    for (int r = 0; r < 16; ++r) {
                        acc[r] = vusdotq_s32(acc[r], vld1q_u8(t + r * 16), vx);
                    }
                } else if constexpr (Kind == 6) {
                    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                    const uint8x16_t v30 = vdupq_n_u8(0x30u);
                    for (int q = 0; q < 4; ++q) {
                        const uint8x16_t hi = vld1q_u8(t + 128 + q * 16);
                        {
                            const uint8x16_t lo01 = vld1q_u8(t + (2 * q + 0) * 16);
                            acc[4 * q + 0] = vusdotq_s32(acc[4 * q + 0], vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(vshlq_n_u8(hi, 4), v30)), vx);
                            acc[4 * q + 1] = vusdotq_s32(acc[4 * q + 1], vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshlq_n_u8(hi, 2), v30)), vx);
                        }
                        {
                            const uint8x16_t lo23 = vld1q_u8(t + (2 * q + 1) * 16);
                            acc[4 * q + 2] = vusdotq_s32(acc[4 * q + 2], vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(hi, v30)), vx);
                            acc[4 * q + 3] = vusdotq_s32(acc[4 * q + 3], vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshrq_n_u8(hi, 2), v30)), vx);
                        }
                    }
                } else {
                    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                    const uint8x16_t v10 = vdupq_n_u8(0x10u);
                    for (int o = 0; o < 2; ++o) {
                        const uint8x16_t hi = vld1q_u8(t + 128 + o * 16);
                        {
                            const uint8x16_t l0 = vld1q_u8(t + (4 * o + 0) * 16);
                            acc[8 * o + 0] = vusdotq_s32(acc[8 * o + 0], vorrq_u8(vandq_u8(l0, v0f), vandq_u8(vshlq_n_u8(hi, 4), v10)), vx);
                            acc[8 * o + 1] = vusdotq_s32(acc[8 * o + 1], vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(hi, 3), v10)), vx);
                        }
                        {
                            const uint8x16_t l1 = vld1q_u8(t + (4 * o + 1) * 16);
                            acc[8 * o + 2] = vusdotq_s32(acc[8 * o + 2], vorrq_u8(vandq_u8(l1, v0f), vandq_u8(vshlq_n_u8(hi, 2), v10)), vx);
                            acc[8 * o + 3] = vusdotq_s32(acc[8 * o + 3], vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshlq_n_u8(hi, 1), v10)), vx);
                        }
                        {
                            const uint8x16_t l2 = vld1q_u8(t + (4 * o + 2) * 16);
                            acc[8 * o + 4] = vusdotq_s32(acc[8 * o + 4], vorrq_u8(vandq_u8(l2, v0f), vandq_u8(hi, v10)), vx);
                            acc[8 * o + 5] = vusdotq_s32(acc[8 * o + 5], vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(hi, 1), v10)), vx);
                        }
                        {
                            const uint8x16_t l3 = vld1q_u8(t + (4 * o + 3) * 16);
                            acc[8 * o + 6] = vusdotq_s32(acc[8 * o + 6], vorrq_u8(vandq_u8(l3, v0f), vandq_u8(vshrq_n_u8(hi, 2), v10)), vx);
                            acc[8 * o + 7] = vusdotq_s32(acc[8 * o + 7], vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(hi, 3), v10)), vx);
                        }
                    }
                }
            }

            const int32x4_t vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
            const float32x4_t vsx = vdupq_n_f32(a8.sx[kb]);
            for (int g = 0; g < 4; ++g) {
                const int32x4_t p01 = vpaddq_s32(acc[4 * g + 0], acc[4 * g + 1]);
                const int32x4_t p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                const int32x4_t sum = vpaddq_s32(p01, p23);
                const int32x4_t vdiff = vsubq_s32(vshlq_n_s32(sum, 1), vbias);
                facc_v[g] = vfmaq_f32(facc_v[g], vcvtq_f32_s32(vdiff), vsx);
            }
        }

        float * out_row = dst_f32 + nt * 16;
        const float * srow_ptr = mat.srow_f32 + nt * 16;
        for (int g = 0; g < 4; ++g) {
            const float32x4_t vsr = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4 * g));
            vst1q_f32(out_row + 4 * g, vmulq_f32(facc_v[g], vsr));
        }
    }
}

// Zero-spill 4-row x 8-token USMMLA kernel for M >= 8 (reuses each unpacked weight pair across 8 tokens,
// cutting PLAIN5/PLAIN6 unpack instructions in half and eliminating register pressure).
template <int Kind>
__attribute__((noinline))
void kernel_repack_usmmla_8tok_neon(
    const Fitq2SnapMatrixView & mat,
    const uint8_t * repacked,
    const ggml_fitq2::Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end,
    int mp_end_4) {

    constexpr size_t BPT = (Kind == 8) ? 256 : (Kind == 6 ? 192 : 160);
    const int M = a8.M;
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const size_t blk_stride = static_cast<size_t>(tiles_per_blk) * 32;
    const size_t mp_stride  = static_cast<size_t>(n_blk) * blk_stride;
    const int32_t c2 = mat.centre_x2;
    const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint8_t * nt_base = repacked + static_cast<size_t>(nt) * kt_total * BPT;
        const float * srow_ptr = mat.srow_f32 + nt * 16;

        for (int mp = 0; mp < mp_end_4; mp += 4) {
            const int m0 = 2 * mp;
            const int m_lim = std::min(M, m0 + 8);
            const int8_t * act_p[4] = {
                a8.q8_mm2x8.data() + static_cast<size_t>(mp + 0) * mp_stride,
                a8.q8_mm2x8.data() + static_cast<size_t>(mp + 1) * mp_stride,
                a8.q8_mm2x8.data() + static_cast<size_t>(mp + 2) * mp_stride,
                a8.q8_mm2x8.data() + static_cast<size_t>(mp + 3) * mp_stride
            };

            // Process 4 output rows (q = 0..3 -> 2 row-pairs) at a time across 8 tokens
            for (int q = 0; q < 4; ++q) {
                float32x4_t f_acc[8];
                for (int t = 0; t < 8; ++t) f_acc[t] = vdupq_n_f32(0.0f);

                for (int kb = 0; kb < n_blk; ++kb) {
                    int32x4_t acc0[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                    int32x4_t acc1[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

                    const int8_t * a0 = act_p[0] + static_cast<size_t>(kb) * blk_stride;
                    const int8_t * a1 = act_p[1] + static_cast<size_t>(kb) * blk_stride;
                    const int8_t * a2 = act_p[2] + static_cast<size_t>(kb) * blk_stride;
                    const int8_t * a3 = act_p[3] + static_cast<size_t>(kb) * blk_stride;
                    const int kt_base = kb * tiles_per_blk;

                    for (int sub = 0; sub < tiles_per_blk; ++sub) {
                        const int kt = kt_base + sub;
                        const uint8_t * t = nt_base + static_cast<size_t>(kt) * BPT;
                        uint8x16_t r0, r1, r2, r3;
                        if constexpr (Kind == 8) {
                            r0 = vld1q_u8(t + (4 * q + 0) * 16);
                            r1 = vld1q_u8(t + (4 * q + 1) * 16);
                            r2 = vld1q_u8(t + (4 * q + 2) * 16);
                            r3 = vld1q_u8(t + (4 * q + 3) * 16);
                        } else if constexpr (Kind == 6) {
                            const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                            const uint8x16_t v30 = vdupq_n_u8(0x30u);
                            const uint8x16_t hi   = vld1q_u8(t + 128 + q * 16);
                            const uint8x16_t lo01 = vld1q_u8(t + (2 * q + 0) * 16);
                            const uint8x16_t lo23 = vld1q_u8(t + (2 * q + 1) * 16);
                            r0 = vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(vshlq_n_u8(hi, 4), v30));
                            r1 = vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshlq_n_u8(hi, 2), v30));
                            r2 = vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(hi, v30));
                            r3 = vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshrq_n_u8(hi, 2), v30));
                        } else { // Kind == 5
                            const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                            const uint8x16_t v10 = vdupq_n_u8(0x10u);
                            const int o = q >> 1;
                            const uint8x16_t hi = vld1q_u8(t + 128 + o * 16);
                            const uint8x16_t lo01 = vld1q_u8(t + (2 * q + 0) * 16);
                            const uint8x16_t lo23 = vld1q_u8(t + (2 * q + 1) * 16);
                            if ((q & 1) == 0) {
                                r0 = vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(vshlq_n_u8(hi, 4), v10));
                                r1 = vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshlq_n_u8(hi, 3), v10));
                                r2 = vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(vshlq_n_u8(hi, 2), v10));
                                r3 = vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshlq_n_u8(hi, 1), v10));
                            } else {
                                r0 = vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(hi, v10));
                                r1 = vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshrq_n_u8(hi, 1), v10));
                                r2 = vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(vshrq_n_u8(hi, 2), v10));
                                r3 = vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshrq_n_u8(hi, 3), v10));
                            }
                        }

                        const uint8x16_t va0_h0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(r0), vreinterpretq_u64_u8(r1)));
                        const uint8x16_t va0_h1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(r0), vreinterpretq_u64_u8(r1)));
                        const uint8x16_t va1_h0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(r2), vreinterpretq_u64_u8(r3)));
                        const uint8x16_t va1_h1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(r2), vreinterpretq_u64_u8(r3)));

                        const int8x16_t b0_h0 = vld1q_s8(a0 + (2 * sub + 0) * 16);
                        const int8x16_t b0_h1 = vld1q_s8(a0 + (2 * sub + 1) * 16);
                        acc0[0] = vusmmlaq_s32(acc0[0], va0_h0, b0_h0);
                        acc0[0] = vusmmlaq_s32(acc0[0], va0_h1, b0_h1);
                        acc1[0] = vusmmlaq_s32(acc1[0], va1_h0, b0_h0);
                        acc1[0] = vusmmlaq_s32(acc1[0], va1_h1, b0_h1);

                        const int8x16_t b1_h0 = vld1q_s8(a1 + (2 * sub + 0) * 16);
                        const int8x16_t b1_h1 = vld1q_s8(a1 + (2 * sub + 1) * 16);
                        acc0[1] = vusmmlaq_s32(acc0[1], va0_h0, b1_h0);
                        acc0[1] = vusmmlaq_s32(acc0[1], va0_h1, b1_h1);
                        acc1[1] = vusmmlaq_s32(acc1[1], va1_h0, b1_h0);
                        acc1[1] = vusmmlaq_s32(acc1[1], va1_h1, b1_h1);

                        const int8x16_t b2_h0 = vld1q_s8(a2 + (2 * sub + 0) * 16);
                        const int8x16_t b2_h1 = vld1q_s8(a2 + (2 * sub + 1) * 16);
                        acc0[2] = vusmmlaq_s32(acc0[2], va0_h0, b2_h0);
                        acc0[2] = vusmmlaq_s32(acc0[2], va0_h1, b2_h1);
                        acc1[2] = vusmmlaq_s32(acc1[2], va1_h0, b2_h0);
                        acc1[2] = vusmmlaq_s32(acc1[2], va1_h1, b2_h1);

                        const int8x16_t b3_h0 = vld1q_s8(a3 + (2 * sub + 0) * 16);
                        const int8x16_t b3_h1 = vld1q_s8(a3 + (2 * sub + 1) * 16);
                        acc0[3] = vusmmlaq_s32(acc0[3], va0_h0, b3_h0);
                        acc0[3] = vusmmlaq_s32(acc0[3], va0_h1, b3_h1);
                        acc1[3] = vusmmlaq_s32(acc1[3], va1_h0, b3_h0);
                        acc1[3] = vusmmlaq_s32(acc1[3], va1_h1, b3_h1);
                    }

                    for (int p = 0; p < 4; ++p) {
                        const int ma = m0 + 2 * p;
                        const int mb = ma + 1;
                        const int32x4_t va = vuzp1q_s32(acc0[p], acc1[p]);
                        const int32x4_t vb = vuzp2q_s32(acc0[p], acc1[p]);
                        const int32x4_t vba = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(ma) * n_blk + kb]);
                        const float32x4_t sxa = vdupq_n_f32(a8.sx[static_cast<size_t>(ma) * n_blk + kb]);
                        f_acc[2 * p + 0] = vfmaq_f32(f_acc[2 * p + 0], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va, 1), vba)), sxa);
                        if (mb < M) {
                            const int32x4_t vbb = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(mb) * n_blk + kb]);
                            const float32x4_t sxb = vdupq_n_f32(a8.sx[static_cast<size_t>(mb) * n_blk + kb]);
                            f_acc[2 * p + 1] = vfmaq_f32(f_acc[2 * p + 1], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb, 1), vbb)), sxb);
                        }
                    }
                }

                const float32x4_t sq = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4 * q));
                for (int t = 0; t < m_lim - m0; ++t) {
                    float * out_row = dst_f32 + static_cast<size_t>(m0 + t) * N + nt * 16 + 4 * q;
                    vst1q_f32(out_row, vmulq_f32(f_acc[t], sq));
                }
            }
        }
    }
}

template <int Kind>
__attribute__((noinline))
void kernel_repack_usmmla_neon(
    const Fitq2SnapMatrixView & mat,
    const uint8_t * repacked,
    const ggml_fitq2::Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {

    constexpr size_t BPT = (Kind == 8) ? 256 : (Kind == 6 ? 192 : 160);
    const int M = a8.M;
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int m_pairs = a8.m_pairs;
    const size_t blk_stride = static_cast<size_t>(tiles_per_blk) * 32;
    const size_t mp_stride  = static_cast<size_t>(n_blk) * blk_stride;
    const int32_t c2 = mat.centre_x2;
    const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);

    int mp_start = 0;
    if constexpr (Kind != 8) {
        if (m_pairs >= 4) {
            const int mp_end_4 = (m_pairs / 4) * 4;
            kernel_repack_usmmla_8tok_neon<Kind>(mat, repacked, a8, dst_f32, nt_begin, nt_end, mp_end_4);
            mp_start = mp_end_4;
            if (mp_start >= m_pairs) return;
        }
    }

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint8_t * nt_base = repacked + static_cast<size_t>(nt) * kt_total * BPT;
        const float * srow_ptr = mat.srow_f32 + nt * 16;
        const float32x4_t s0 = vmulq_f32(vhu, vld1q_f32(srow_ptr +  0));
        const float32x4_t s1 = vmulq_f32(vhu, vld1q_f32(srow_ptr +  4));
        const float32x4_t s2 = vmulq_f32(vhu, vld1q_f32(srow_ptr +  8));
        const float32x4_t s3 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 12));

        int mp = mp_start;
        // 3 token-pairs (5-6 tokens): two 8-row passes (4 row-pairs each) keep 12 int32x4 accumulators in registers with 0 spills.
        if (mp + 2 < m_pairs) {
            const int m0 = 2 * mp;
            const int m_lim = std::min(M, m0 + 6);
            const int8_t * act_p0_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp + 0) * mp_stride;
            const int8_t * act_p1_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp + 1) * mp_stride;
            const int8_t * act_p2_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp + 2) * mp_stride;

            for (int o = 0; o < 2; ++o) {
                alignas(16) float f_acc[6][8];
                std::memset(f_acc, 0, sizeof(f_acc));

                for (int kb = 0; kb < n_blk; ++kb) {
                    int32x4_t acc0[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                    int32x4_t acc1[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                    int32x4_t acc2[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

                    const int8_t * act0 = act_p0_base + static_cast<size_t>(kb) * blk_stride;
                    const int8_t * act1 = act_p1_base + static_cast<size_t>(kb) * blk_stride;
                    const int8_t * act2 = act_p2_base + static_cast<size_t>(kb) * blk_stride;
                    const int kt_base = kb * tiles_per_blk;

                    for (int sub = 0; sub < tiles_per_blk; ++sub) {
                        const int kt = kt_base + sub;
                        const uint8_t * t = nt_base + static_cast<size_t>(kt) * BPT;
                        if (o == 0 && kt + 2 < kt_total) {
                            __builtin_prefetch(t + 2 * BPT, 0, 3);
                            __builtin_prefetch(t + 2 * BPT + 64, 0, 3);
                            __builtin_prefetch(t + 2 * BPT + 128, 0, 3);
                        }
                        const int8x16_t b0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                        const int8x16_t b0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                        const int8x16_t b1_h0 = vld1q_s8(act1 + (2 * sub + 0) * 16);
                        const int8x16_t b1_h1 = vld1q_s8(act1 + (2 * sub + 1) * 16);
                        const int8x16_t b2_h0 = vld1q_s8(act2 + (2 * sub + 0) * 16);
                        const int8x16_t b2_h1 = vld1q_s8(act2 + (2 * sub + 1) * 16);

                        auto do_pair = [&](int rpl, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                            const uint64x2_t vq0 = vreinterpretq_u64_u8(r0);
                            const uint64x2_t vq1 = vreinterpretq_u64_u8(r1);
                            const uint8x16_t va_h0 = vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1));
                            const uint8x16_t va_h1 = vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1));
                            acc0[rpl] = vusmmlaq_s32(acc0[rpl], va_h0, b0_h0);
                            acc0[rpl] = vusmmlaq_s32(acc0[rpl], va_h1, b0_h1);
                            acc1[rpl] = vusmmlaq_s32(acc1[rpl], va_h0, b1_h0);
                            acc1[rpl] = vusmmlaq_s32(acc1[rpl], va_h1, b1_h1);
                            acc2[rpl] = vusmmlaq_s32(acc2[rpl], va_h0, b2_h0);
                            acc2[rpl] = vusmmlaq_s32(acc2[rpl], va_h1, b2_h1);
                        };

                        if constexpr (Kind == 8) {
                            for (int rpl = 0; rpl < 4; ++rpl) {
                                const uint8x16_t r0 = vld1q_u8(t + (8 * o + 2 * rpl + 0) * 16);
                                const uint8x16_t r1 = vld1q_u8(t + (8 * o + 2 * rpl + 1) * 16);
                                do_pair(rpl, r0, r1);
                            }
                        } else if constexpr (Kind == 6) {
                            const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                            const uint8x16_t v30 = vdupq_n_u8(0x30u);
                            for (int ql = 0; ql < 2; ++ql) {
                                const int q = 2 * o + ql;
                                const uint8x16_t hi = vld1q_u8(t + 128 + q * 16);
                                {
                                    const uint8x16_t lo01 = vld1q_u8(t + (2 * q + 0) * 16);
                                    do_pair(2 * ql + 0,
                                            vorrq_u8(vandq_u8(lo01, v0f), vandq_u8(vshlq_n_u8(hi, 4), v30)),
                                            vorrq_u8(vshrq_n_u8(lo01, 4), vandq_u8(vshlq_n_u8(hi, 2), v30)));
                                }
                                {
                                    const uint8x16_t lo23 = vld1q_u8(t + (2 * q + 1) * 16);
                                    do_pair(2 * ql + 1,
                                            vorrq_u8(vandq_u8(lo23, v0f), vandq_u8(hi, v30)),
                                            vorrq_u8(vshrq_n_u8(lo23, 4), vandq_u8(vshrq_n_u8(hi, 2), v30)));
                                }
                            }
                        } else {
                            const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
                            const uint8x16_t v10 = vdupq_n_u8(0x10u);
                            const uint8x16_t hi = vld1q_u8(t + 128 + o * 16);
                            {
                                const uint8x16_t l0 = vld1q_u8(t + (4 * o + 0) * 16);
                                do_pair(0, vorrq_u8(vandq_u8(l0, v0f), vandq_u8(vshlq_n_u8(hi, 4), v10)),
                                           vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshlq_n_u8(hi, 3), v10)));
                            }
                            {
                                const uint8x16_t l1 = vld1q_u8(t + (4 * o + 1) * 16);
                                do_pair(1, vorrq_u8(vandq_u8(l1, v0f), vandq_u8(vshlq_n_u8(hi, 2), v10)),
                                           vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshlq_n_u8(hi, 1), v10)));
                            }
                            {
                                const uint8x16_t l2 = vld1q_u8(t + (4 * o + 2) * 16);
                                do_pair(2, vorrq_u8(vandq_u8(l2, v0f), vandq_u8(hi, v10)),
                                           vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(hi, 1), v10)));
                            }
                            {
                                const uint8x16_t l3 = vld1q_u8(t + (4 * o + 3) * 16);
                                do_pair(3, vorrq_u8(vandq_u8(l3, v0f), vandq_u8(vshrq_n_u8(hi, 2), v10)),
                                           vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(hi, 3), v10)));
                            }
                        }
                    }

                    const bool has5 = (m0 + 5 < M);
                    const int32x4_t vb0 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 0) * n_blk + kb]);
                    const float32x4_t sx0 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 0) * n_blk + kb]);
                    const int32x4_t vb1 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb]);
                    const float32x4_t sx1 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 1) * n_blk + kb]);
                    const int32x4_t vb2 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 2) * n_blk + kb]);
                    const float32x4_t sx2 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 2) * n_blk + kb]);
                    const int32x4_t vb3 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 3) * n_blk + kb]);
                    const float32x4_t sx3 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 3) * n_blk + kb]);
                    const int32x4_t vb4 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 4) * n_blk + kb]);
                    const float32x4_t sx4 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 4) * n_blk + kb]);
                    const int32x4_t vb5 = has5 ? vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 5) * n_blk + kb]) : vdupq_n_s32(0);
                    const float32x4_t sx5 = has5 ? vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 5) * n_blk + kb]) : vdupq_n_f32(0.0f);

                    for (int ql = 0; ql < 2; ++ql) {
                        const int32x4_t va0 = vuzp1q_s32(acc0[2 * ql + 0], acc0[2 * ql + 1]);
                        const int32x4_t vb_0 = vuzp2q_s32(acc0[2 * ql + 0], acc0[2 * ql + 1]);
                        const int32x4_t va1 = vuzp1q_s32(acc1[2 * ql + 0], acc1[2 * ql + 1]);
                        const int32x4_t vb_1 = vuzp2q_s32(acc1[2 * ql + 0], acc1[2 * ql + 1]);
                        const int32x4_t va2 = vuzp1q_s32(acc2[2 * ql + 0], acc2[2 * ql + 1]);
                        const int32x4_t vb_2 = vuzp2q_s32(acc2[2 * ql + 0], acc2[2 * ql + 1]);
                        vst1q_f32(f_acc[0] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[0] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va0,  1), vb0)), sx0));
                        vst1q_f32(f_acc[1] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[1] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb_0, 1), vb1)), sx1));
                        vst1q_f32(f_acc[2] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[2] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va1,  1), vb2)), sx2));
                        vst1q_f32(f_acc[3] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[3] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb_1, 1), vb3)), sx3));
                        vst1q_f32(f_acc[4] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[4] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va2,  1), vb4)), sx4));
                        if (has5) {
                            vst1q_f32(f_acc[5] + 4 * ql, vfmaq_f32(vld1q_f32(f_acc[5] + 4 * ql), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb_2, 1), vb5)), sx5));
                        }
                    }
                }

                const float32x4_t sa = (o == 0) ? s0 : s2;
                const float32x4_t sb = (o == 0) ? s1 : s3;
                for (int ti = 0; ti < m_lim - m0; ++ti) {
                    float * out_row = dst_f32 + static_cast<size_t>(m0 + ti) * N + nt * 16 + o * 8;
                    vst1q_f32(out_row + 0, vmulq_f32(vld1q_f32(f_acc[ti] + 0), sa));
                    vst1q_f32(out_row + 4, vmulq_f32(vld1q_f32(f_acc[ti] + 4), sb));
                }
            }
            mp += 3;
        }

        // Process 2 token-pairs (4 tokens) per weight sweep when available
        for (; mp + 1 < m_pairs; mp += 2) {
            const int m0 = 2 * mp;
            const int m_end = std::min(M, m0 + 4);
            float32x4_t f_acc[4][4];
            for (int t = 0; t < 4; ++t) {
                for (int g = 0; g < 4; ++g) f_acc[t][g] = vdupq_n_f32(0.0f);
            }

            const int8_t * act_p0_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp + 0) * mp_stride;
            const int8_t * act_p1_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp + 1) * mp_stride;

            for (int kb = 0; kb < n_blk; ++kb) {
                int32x4_t acc0[8], acc1[8];
                for (int rp = 0; rp < 8; ++rp) {
                    acc0[rp] = vdupq_n_s32(0);
                    acc1[rp] = vdupq_n_s32(0);
                }
                const int8_t * act0 = act_p0_base + static_cast<size_t>(kb) * blk_stride;
                const int8_t * act1 = act_p1_base + static_cast<size_t>(kb) * blk_stride;
                const int kt_base = kb * tiles_per_blk;

                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    const int kt = kt_base + sub;
                    const uint8_t * t = nt_base + static_cast<size_t>(kt) * BPT;
                    if (kt + 2 < kt_total) {
                        __builtin_prefetch(t + 2 * BPT, 0, 3);
                        __builtin_prefetch(t + 2 * BPT + 64, 0, 3);
                        __builtin_prefetch(t + 2 * BPT + 128, 0, 3);
                    }
                    const int8x16_t b0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                    const int8x16_t b0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                    const int8x16_t b1_h0 = vld1q_s8(act1 + (2 * sub + 0) * 16);
                    const int8x16_t b1_h1 = vld1q_s8(act1 + (2 * sub + 1) * 16);
                    accum_tile_usmmla<Kind, true>(t, b0_h0, b0_h1, b1_h0, b1_h1, acc0, acc1);
                }

                const int32x4_t vb0 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 0) * n_blk + kb]);
                const float32x4_t sx0 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 0) * n_blk + kb]);
                const int32x4_t vb1 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb]);
                const float32x4_t sx1 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 1) * n_blk + kb]);
                const int32x4_t vb2 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 2) * n_blk + kb]);
                const float32x4_t sx2 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 2) * n_blk + kb]);
                const int32x4_t vb3 = (m0 + 3 < M) ? vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 3) * n_blk + kb]) : vdupq_n_s32(0);
                const float32x4_t sx3 = (m0 + 3 < M) ? vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 3) * n_blk + kb]) : vdupq_n_f32(0.0f);

                for (int q = 0; q < 4; ++q) {
                    const int32x4_t va0 = vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t vb_0 = vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t va1 = vuzp1q_s32(acc1[2 * q + 0], acc1[2 * q + 1]);
                    const int32x4_t vb_1 = vuzp2q_s32(acc1[2 * q + 0], acc1[2 * q + 1]);
                    f_acc[0][q] = vfmaq_f32(f_acc[0][q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va0,  1), vb0)), sx0);
                    f_acc[1][q] = vfmaq_f32(f_acc[1][q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb_0, 1), vb1)), sx1);
                    f_acc[2][q] = vfmaq_f32(f_acc[2][q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va1,  1), vb2)), sx2);
                    if (m0 + 3 < M) {
                        f_acc[3][q] = vfmaq_f32(f_acc[3][q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb_1, 1), vb3)), sx3);
                    }
                }
            }

            for (int t = 0; t < m_end - m0; ++t) {
                float * out_row = dst_f32 + static_cast<size_t>(m0 + t) * N + nt * 16;
                vst1q_f32(out_row +  0, vmulq_f32(f_acc[t][0], s0));
                vst1q_f32(out_row +  4, vmulq_f32(f_acc[t][1], s1));
                vst1q_f32(out_row +  8, vmulq_f32(f_acc[t][2], s2));
                vst1q_f32(out_row + 12, vmulq_f32(f_acc[t][3], s3));
            }
        }

        // Tail pair (1 or 2 tokens)
        if (mp < m_pairs) {
            const int m0 = 2 * mp;
            const bool has_b = (m0 + 1 < M);
            float32x4_t fa[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            float32x4_t fb[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            const int8_t * act_p0_base = a8.q8_mm2x8.data() + static_cast<size_t>(mp) * mp_stride;

            for (int kb = 0; kb < n_blk; ++kb) {
                int32x4_t acc0[8];
                for (int rp = 0; rp < 8; ++rp) acc0[rp] = vdupq_n_s32(0);
                const int8_t * act0 = act_p0_base + static_cast<size_t>(kb) * blk_stride;
                const int kt_base = kb * tiles_per_blk;

                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    const int kt = kt_base + sub;
                    const uint8_t * t = nt_base + static_cast<size_t>(kt) * BPT;
                    const int8x16_t b0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                    const int8x16_t b0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                    accum_tile_usmmla<Kind, false>(t, b0_h0, b0_h1, b0_h0, b0_h1, acc0, acc0);
                }

                const int32x4_t vb0 = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0) * n_blk + kb]);
                const float32x4_t sx0 = vdupq_n_f32(a8.sx[static_cast<size_t>(m0) * n_blk + kb]);
                const int32x4_t vb1 = has_b ? vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb]) : vdupq_n_s32(0);
                const float32x4_t sx1 = has_b ? vdupq_n_f32(a8.sx[static_cast<size_t>(m0 + 1) * n_blk + kb]) : vdupq_n_f32(0.0f);

                for (int q = 0; q < 4; ++q) {
                    const int32x4_t va = vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t vb = vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    fa[q] = vfmaq_f32(fa[q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(va, 1), vb0)), sx0);
                    if (has_b) {
                        fb[q] = vfmaq_f32(fb[q], vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(vb, 1), vb1)), sx1);
                    }
                }
            }

            float * out_a = dst_f32 + static_cast<size_t>(m0) * N + nt * 16;
            vst1q_f32(out_a +  0, vmulq_f32(fa[0], s0));
            vst1q_f32(out_a +  4, vmulq_f32(fa[1], s1));
            vst1q_f32(out_a +  8, vmulq_f32(fa[2], s2));
            vst1q_f32(out_a + 12, vmulq_f32(fa[3], s3));
            if (has_b) {
                float * out_b = dst_f32 + static_cast<size_t>(m0 + 1) * N + nt * 16;
                vst1q_f32(out_b +  0, vmulq_f32(fb[0], s0));
                vst1q_f32(out_b +  4, vmulq_f32(fb[1], s1));
                vst1q_f32(out_b +  8, vmulq_f32(fb[2], s2));
                vst1q_f32(out_b + 12, vmulq_f32(fb[3], s3));
            }
        }
    }
}

#endif // SNAPFIT_REPACK_HAS_I8MM

struct RepackCand {
    Fitq2SnapMatrixView view{};
    const void *        slab_ptr        = nullptr;
    size_t              slab_bytes      = 0;
    size_t              orig_tile_bytes = 0;
    int                 kind            = 0;
    size_t              dst_bytes       = 0;
    double              priority        = 0.0;
    bool                is_expert       = false;
};

} // namespace

namespace ggml_fitq2 {

bool snapfit_repack_pack_view(
    const Fitq2SnapMatrixView & mat,
    int kind,
    uint8_t * dst_buf,
    int n_threads) {

    const size_t bpt = bytes_per_tile_for_kind(kind);
    if (!bpt || !dst_buf || !mat.tiles_u32 || (mat.rows_n % 16) != 0 || (mat.cols_k % 16) != 0) {
        return false;
    }
    const int nt_total = mat.rows_n / 16;
    const int kt_total = mat.cols_k / 16;
    const int W = mat.words_per_tile;
    const int workers = std::max(1, std::min(n_threads, nt_total));

    std::atomic<int> next_nt{0};
    auto worker = [&]() {
        uint8_t q256[256];
        while (true) {
            const int nt = next_nt.fetch_add(1, std::memory_order_relaxed);
            if (nt >= nt_total) break;
            for (int kt = 0; kt < kt_total; ++kt) {
                const uint32_t * tw = mat.tiles_u32 + (static_cast<size_t>(nt) * kt_total + kt) * W;
                fitq2::decode_tile_u8(mat.code_id, tw, q256);
                uint8_t * dst_t = dst_buf + (static_cast<size_t>(nt) * kt_total + kt) * bpt;
                pack_one_tile_u8(q256, dst_t, kind);
            }
        }
    };

    if (workers <= 1) {
        worker();
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(workers));
        for (int t = 0; t < workers; ++t) ts.emplace_back(worker);
        for (auto & th : ts) th.join();
    }
    return true;
}

void snapfit_repack_run_m1_raw(
    const Fitq2SnapMatrixView & mat,
    int kind,
    const uint8_t * repacked_data,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {
#if SNAPFIT_REPACK_HAS_I8MM
    if (kind == 8) {
        kernel_repack_m1_neon<8>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    } else if (kind == 6) {
        kernel_repack_m1_neon<6>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    } else if (kind == 5) {
        kernel_repack_m1_neon<5>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    }
#else
    (void)mat; (void)kind; (void)repacked_data; (void)a8; (void)dst_f32; (void)nt_begin; (void)nt_end;
#endif
}

void snapfit_repack_run_usmmla_raw(
    const Fitq2SnapMatrixView & mat,
    int kind,
    const uint8_t * repacked_data,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {
#if SNAPFIT_REPACK_HAS_I8MM
    if (kind == 8) {
        kernel_repack_usmmla_neon<8>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    } else if (kind == 6) {
        kernel_repack_usmmla_neon<6>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    } else if (kind == 5) {
        kernel_repack_usmmla_neon<5>(mat, repacked_data, a8, dst_f32, nt_begin, nt_end);
    }
#else
    (void)mat; (void)kind; (void)repacked_data; (void)a8; (void)dst_f32; (void)nt_begin; (void)nt_end;
#endif
}

bool snapfit_repack_try_usdot_range(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {
#if SNAPFIT_REPACK_HAS_I8MM
    if (a8.M != 1 || a8.a8_block <= 0 || (a8.a8_block % 16) != 0 || (mat.cols_k % a8.a8_block) != 0 ||
        !g_rp.ready.load(std::memory_order_acquire)) {
        return false;
    }
    const auto it = g_rp.map.find(mat.tiles_u32);
    if (it == g_rp.map.end()) return false;
    snapfit_repack_run_m1_raw(mat, it->second.kind, it->second.data, a8, dst_f32, nt_begin, nt_end);
    return true;
#else
    (void)mat; (void)a8; (void)dst_f32; (void)nt_begin; (void)nt_end;
    return false;
#endif
}

bool snapfit_repack_try_usmmla_range(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    float * dst_f32,
    int nt_begin,
    int nt_end) {
#if SNAPFIT_REPACK_HAS_I8MM
    if (a8.M < 2 || a8.q8_mm2x8.empty() || a8.a8_block <= 0 || (a8.a8_block % 16) != 0 ||
        (mat.cols_k % a8.a8_block) != 0 || !g_rp.ready.load(std::memory_order_acquire)) {
        return false;
    }
    const auto it = g_rp.map.find(mat.tiles_u32);
    if (it == g_rp.map.end()) return false;
    snapfit_repack_run_usmmla_raw(mat, it->second.kind, it->second.data, a8, dst_f32, nt_begin, nt_end);
    return true;
#else
    (void)mat; (void)a8; (void)dst_f32; (void)nt_begin; (void)nt_end;
    return false;
#endif
}

} // namespace ggml_fitq2

extern "C" size_t snapfit_repack_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count) {
#if !SNAPFIT_REPACK_HAS_I8MM
    (void)names; (void)tensors; (void)count;
    return 0;
#else
    if (!tensors || count == 0) {
        return 0;
    }
    bool has_fitq2 = false;
    for (size_t i = 0; i < count; ++i) {
        const ggml_tensor * w = tensors[i];
        if (!w || !w->data || ggml_nbytes(w) < 64) continue;
        if (w->buffer && !ggml_backend_buffer_is_host(w->buffer) && std::strncmp(ggml_backend_buffer_name(w->buffer), "CPU", 3) != 0) continue;
        const uint32_t magic = *reinterpret_cast<const uint32_t *>(w->data);
        if (magic == FITQ2_SNAP_MATRIX_MAGIC || magic == 0x47515446u) {
            has_fitq2 = true;
            break;
        }
    }
    if (!has_fitq2) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(g_rp.mu);
    shutdown_locked();

    const char * mb_env_fast = std::getenv("SNAPFIT_REPACK_MB");
    if (mb_env_fast && std::strcmp(mb_env_fast, "0") == 0) {
        return 0;
    }

    const char * exp_env = std::getenv("SNAPFIT_REPACK_EXPS");
    const bool allow_exps = (exp_env && std::atoi(exp_env) > 0);
    const char * fq2_env = std::getenv("SNAPFIT_REPACK_FQ2");
    const bool allow_fq2 = (fq2_env && std::atoi(fq2_env) > 0);
    const char * th_env = std::getenv("SNAPFIT_REPACK_THREADS");
    const int n_threads = (th_env && std::atoi(th_env) > 0) ? std::atoi(th_env) : 8;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<RepackCand> cands;
    std::unordered_map<const void *, bool> seen;
    std::unordered_map<const void *, bool> seen_tensors;
    size_t total_model_bytes = 0;
    uintptr_t first_tensor_addr = 0;

    for (size_t i = 0; i < count; ++i) {
        const ggml_tensor * w = tensors[i];
        if (!w || !w->data) continue;
        if (w->buffer && !ggml_backend_buffer_is_host(w->buffer) && std::strncmp(ggml_backend_buffer_name(w->buffer), "CPU", 3) != 0) continue;
        const size_t nb = ggml_nbytes(w);
        if (seen_tensors.emplace(w->data, true).second) {
            total_model_bytes += nb;
            if (first_tensor_addr == 0 && nb >= 4096) {
                first_tensor_addr = reinterpret_cast<uintptr_t>(w->data);
            }
        }
        if (nb < 64) continue;
        const uint32_t magic = *reinterpret_cast<const uint32_t *>(w->data);

        if (magic == FITQ2_SNAP_MATRIX_MAGIC) {
            Fitq2SnapMatrixView v{};
            if (!fitq2_snap_validate_matrix_slab(w->data, nb, &v)) continue;
            if (!seen.emplace(v.tiles_u32, true).second) continue;
            double prio = 0.0;
            const int kind = choose_repack_kind(v.code_id, allow_fq2, &prio);
            if (kind == 0) continue;
            const size_t n_tiles = static_cast<size_t>(v.rows_n / 16) * static_cast<size_t>(v.cols_k / 16);
            RepackCand c;
            c.view = v;
            c.slab_ptr = w->data;
            c.slab_bytes = nb;
            c.orig_tile_bytes = n_tiles * static_cast<size_t>(v.words_per_tile) * 4u;
            c.kind = kind;
            c.dst_bytes = n_tiles * bytes_per_tile_for_kind(kind);
            c.priority = prio;
            c.is_expert = false;
            cands.push_back(c);
        } else if (allow_exps && magic == 0x47515446u && nb >= 4096) { // "FTQG"
            const uint8_t * base = static_cast<const uint8_t *>(w->data);
            const uint32_t ver   = *reinterpret_cast<const uint32_t *>(base + 4);
            const uint32_t n_exp = *reinterpret_cast<const uint32_t *>(base + 8);
            if (ver != 1 || n_exp == 0 || 16 + static_cast<size_t>(n_exp + 1) * 4 > 4096) continue;
            const uint32_t * offs = reinterpret_cast<const uint32_t *>(base + 12);
            if (offs[0] != 4096 || offs[n_exp] > nb) continue;
            for (uint32_t e = 0; e < n_exp; ++e) {
                if (offs[e + 1] <= offs[e] || offs[e + 1] > nb) continue;
                const uint8_t * slab = base + offs[e];
                const size_t sbytes = offs[e + 1] - offs[e];
                Fitq2SnapMatrixView v{};
                if (!fitq2_snap_validate_matrix_slab(slab, sbytes, &v)) continue;
                if (!seen.emplace(v.tiles_u32, true).second) continue;
                double prio = 0.0;
                const int kind = choose_repack_kind(v.code_id, allow_fq2, &prio);
                if (kind == 0) continue;
                const size_t n_tiles = static_cast<size_t>(v.rows_n / 16) * static_cast<size_t>(v.cols_k / 16);
                RepackCand c;
                c.view = v;
                c.slab_ptr = slab;
                c.slab_bytes = sbytes;
                c.orig_tile_bytes = n_tiles * static_cast<size_t>(v.words_per_tile) * 4u;
                c.kind = kind;
                c.dst_bytes = n_tiles * bytes_per_tile_for_kind(kind);
                c.priority = prio * 0.5; // prioritize dense weights first, then experts
                c.is_expert = true;
                cands.push_back(c);
            }
        }
    }

    const bool file_backed = (first_tensor_addr != 0) && is_addr_file_backed_mmap(first_tensor_addr);
    const char * mb_env = std::getenv("SNAPFIT_REPACK_MB");
    size_t net_budget_mb = 0;
    size_t abs_budget_mb = 0;
    if (!mb_env || !*mb_env || std::strcmp(mb_env, "auto") == 0) {
        const size_t avail_mb = read_mem_available_mb();
        const size_t model_mb = total_model_bytes >> 20;
        const size_t reserve_mb = 2048; // 2.0 GiB headroom for KV cache + runtime + OS
        if (file_backed) {
            // File-backed mmap: original pages can be dropped via MADV_DONTNEED; budget limits net RAM growth.
            // Also cap total anonymous allocation to avail_mb - reserve_mb.
            net_budget_mb = (avail_mb > model_mb + reserve_mb) ? (avail_mb - model_mb - reserve_mb) : 0;
            abs_budget_mb = (avail_mb > reserve_mb) ? std::min<size_t>(18432, avail_mb - reserve_mb) : 0;
        } else {
            // Anonymous (--no-mmap): model is already subtracted from avail_mb; original pages cannot be dropped.
            net_budget_mb = (avail_mb > reserve_mb) ? std::min<size_t>(14336, avail_mb - reserve_mb) : 0;
            abs_budget_mb = net_budget_mb;
        }
    } else {
        long v = std::strtol(mb_env, nullptr, 10);
        abs_budget_mb = v > 0 ? static_cast<size_t>(v) : 0;
        net_budget_mb = abs_budget_mb;
    }
    if (abs_budget_mb == 0 || net_budget_mb == 0 || !tensors || count == 0 || cands.empty()) {
        return 0;
    }

    std::stable_sort(cands.begin(), cands.end(), [](const RepackCand & a, const RepackCand & b) {
        return a.priority > b.priority;
    });

    const size_t net_budget_bytes = net_budget_mb << 20;
    const size_t abs_budget_bytes = abs_budget_mb << 20;
    std::vector<RepackCand> chosen;
    size_t planned_net = 0;
    size_t planned_abs = 0;
    for (const auto & c : cands) {
        const size_t net_add = file_backed
            ? ((c.dst_bytes > c.orig_tile_bytes) ? (c.dst_bytes - c.orig_tile_bytes) : 0)
            : c.dst_bytes;
        if (planned_net + net_add > net_budget_bytes) continue;
        if (planned_abs + c.dst_bytes > abs_budget_bytes) continue;
        chosen.push_back(c);
        planned_net += net_add;
        planned_abs += c.dst_bytes;
    }

    if (chosen.empty()) {
        return 0;
    }

    // Allocate & pack chosen slabs across n_threads (2 MiB aligned + MADV_HUGEPAGE for large slabs to kill TLB misses)
    std::vector<RepackedEntry> entries(chosen.size());
    for (size_t i = 0; i < chosen.size(); ++i) {
        void * mem = nullptr;
        const bool use_thp = (chosen[i].dst_bytes >= (2u << 20));
        const size_t align = use_thp ? (2u << 20) : 64u;
        const size_t alloc_sz = (chosen[i].dst_bytes + align - 1u) & ~(align - 1u);
        if (posix_memalign(&mem, align, alloc_sz) != 0 || !mem) {
            entries[i].data = nullptr;
            continue;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (use_thp) {
            ::madvise(mem, alloc_sz, MADV_HUGEPAGE);
        }
#endif
        entries[i].kind   = chosen[i].kind;
        entries[i].rows_n = chosen[i].view.rows_n;
        entries[i].cols_k = chosen[i].view.cols_k;
        entries[i].data   = static_cast<uint8_t *>(mem);
        entries[i].bytes  = chosen[i].dst_bytes;
    }

    // Parallelize across slabs when many slabs (experts), or within each slab when large dense matrices.
    // Release original mmap'd tile pages immediately after each slab packs to keep peak RSS flat.
#if defined(__linux__)
    const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    auto release_orig_tiles = [pg, file_backed](const Fitq2SnapMatrixView & v) {
        if (!file_backed) return;
        const uintptr_t p_start = reinterpret_cast<uintptr_t>(v.tiles_u32);
        const size_t orig_tile_bytes =
            static_cast<size_t>(v.rows_n / 16) *
            static_cast<size_t>(v.cols_k / 16) *
            static_cast<size_t>(v.words_per_tile) * 4u;
        const uintptr_t a_start = (p_start + pg - 1u) & ~(pg - 1u);
        const uintptr_t a_end   = (p_start + orig_tile_bytes) & ~(pg - 1u);
        if (a_end > a_start) {
            ::madvise(reinterpret_cast<void *>(a_start), a_end - a_start, MADV_DONTNEED);
        }
    };
#endif
    const bool many_small = (chosen.size() >= 64);
    if (many_small && n_threads > 1) {
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&]() {
                while (true) {
                    const size_t idx = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= chosen.size()) break;
                    if (!entries[idx].data) continue;
                    ggml_fitq2::snapfit_repack_pack_view(chosen[idx].view, entries[idx].kind, entries[idx].data, 1);
#if defined(__linux__)
                    release_orig_tiles(chosen[idx].view);
#endif
                }
            });
        }
        for (auto & th : ts) th.join();
    } else {
        for (size_t i = 0; i < chosen.size(); ++i) {
            if (!entries[i].data) continue;
            ggml_fitq2::snapfit_repack_pack_view(chosen[i].view, entries[i].kind, entries[i].data, n_threads);
#if defined(__linux__)
            release_orig_tiles(chosen[i].view);
#endif
        }
    }

    size_t n_ok = 0, n5 = 0, n6 = 0, n8 = 0;
    size_t used_bytes = 0;
    g_rp.map.reserve(chosen.size() * 2);
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (!entries[i].data) continue;
        g_rp.map.emplace(chosen[i].view.tiles_u32, entries[i]);
        used_bytes += entries[i].bytes;
        ++n_ok;
        if (entries[i].kind == 5) ++n5;
        else if (entries[i].kind == 6) ++n6;
        else if (entries[i].kind == 8) ++n8;
    }

    g_rp.total_bytes = used_bytes;
    g_rp.ready.store(n_ok > 0, std::memory_order_release);
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[snapfit-repack] ready: %zu/%zu slabs (p5=%zu p6=%zu p8=%zu, %.1f MiB abs / +%.1f MiB net, budget=%zu/%zu MiB, mmap=%d exps=%d fq2=%d) in %.2f s\n",
        n_ok, cands.size(), n5, n6, n8,
        static_cast<double>(used_bytes) / (1024.0 * 1024.0),
        static_cast<double>(planned_net) / (1024.0 * 1024.0),
        net_budget_mb, abs_budget_mb, file_backed ? 1 : 0, allow_exps ? 1 : 0, allow_fq2 ? 1 : 0, dt_s);
    (void)names;
    return n_ok;
#endif
}

extern "C" void snapfit_repack_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_rp.mu);
    shutdown_locked();
}

extern "C" int snapfit_repack_lookup_raw(
    const void * tiles_u32,
    const uint8_t ** out_data,
    size_t * out_bytes) {

    if (!g_rp.ready.load(std::memory_order_acquire) || !tiles_u32) return 0;
    const auto it = g_rp.map.find(tiles_u32);
    if (it == g_rp.map.end()) return 0;
    if (out_data) *out_data = it->second.data;
    if (out_bytes) *out_bytes = it->second.bytes;
    return it->second.kind;
}
