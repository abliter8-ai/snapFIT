// SPDX-License-Identifier: Apache-2.0
// IP-609 Snapdragon Oryon ARMv8.6 FEAT_I8MM (USMMLA) + FEAT_DotProd (USDOT) FITQ 2.0 Kernels
// Portable C++20 implementation with:
//   1. ARMv8.6 FEAT_I8MM + FEAT_DotProd fast paths (`vusmmlaq_s32` USMMLA 32 MACs/insn & `vusdotq_s32` USDOT 16 MACs/insn)
//   2. ARMv8.4 FEAT_DotProd runtime fallback (`vdotq_s32` SDOT + `vpaddq_s32` exact 0-error lowering for M1 Max / Cortex-A76+)
//   3. x86_64 AVX2 fast path (`_mm256_maddubs_epi16` vpmaddubsw + `_mm256_madd_epi16` vpmaddwd) for B200 host verification
//   4. Portable C++20 scalar fallback
#include "ggml_fitq2_arm_i8mm.h"
#include "snapfit_repack.h"
#include "snapfit_npu.h"
#include "snapfit_profile.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__aarch64__) && defined(__linux__) && !defined(__ARM_FEATURE_MATMUL_INT8)
  #warning "Compiling ggml_fitq2_arm_i8mm.cpp without __ARM_FEATURE_MATMUL_INT8 (pass -DGGML_NATIVE=ON or -DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+dotprod)"
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #if defined(__APPLE__)
    #include <sys/sysctl.h>
  #elif defined(__linux__)
    #include <sys/auxv.h>
    #include <asm/hwcap.h>
  #endif
#endif

#if defined(__AVX2__)
  #include <immintrin.h>
#endif

namespace {

#if defined(__GNUC__) || defined(__clang__)
  #define FITQ2_ALWAYS_INLINE __attribute__((always_inline)) inline
  #define FITQ2_NOINLINE      __attribute__((noinline))
#else
  #define FITQ2_ALWAYS_INLINE inline
  #define FITQ2_NOINLINE
#endif

FITQ2_ALWAYS_INLINE void fitq2_zero_bytes(void *dst, size_t n) {
    std::memset(dst, 0, n);
}
FITQ2_ALWAYS_INLINE void fitq2_copy_bytes(void *dst, const void *src, size_t n) {
    std::memcpy(dst, src, n);
}

template <size_t... Is, typename Fn>
FITQ2_ALWAYS_INLINE void unroll_seq(std::index_sequence<Is...>, Fn&& fn) {
    (fn(std::integral_constant<size_t, Is>{}), ...);
}

template <size_t N, typename Fn>
FITQ2_ALWAYS_INLINE void unroll_n(Fn&& fn) {
    unroll_seq(std::make_index_sequence<N>{}, std::forward<Fn>(fn));
}

alignas(16) static constexpr uint32_t kSignMask4[16][4] = {
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x80000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x80000000u, 0x00000000u, 0x00000000u},
    {0x80000000u, 0x80000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u},
    {0x80000000u, 0x00000000u, 0x80000000u, 0x00000000u},
    {0x00000000u, 0x80000000u, 0x80000000u, 0x00000000u},
    {0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x80000000u},
    {0x80000000u, 0x00000000u, 0x00000000u, 0x80000000u},
    {0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u},
    {0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u},
    {0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u},
    {0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u},
    {0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u},
    {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u},
};

alignas(16) static constexpr uint32_t kKeepMask4[16][4] = {
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu},
    {0x00000000u, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0xFFFFFFFFu},
    {0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u},
    {0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u},
    {0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu, 0x00000000u},
    {0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0x00000000u},
    {0x00000000u, 0xFFFFFFFFu, 0x00000000u, 0x00000000u},
    {0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
};

inline bool read_bit(const uint32_t* bits, int idx) {
    if (!bits) return false;
    return ((bits[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

inline int choose_a8_block(int K, int rot_in) {
    if (rot_in >= 16 && (K % rot_in) == 0 && rot_in <= 128) {
        return rot_in;
    }
    if ((K % 128) == 0) return 128;
    if ((K % 64) == 0)  return 64;
    if ((K % 32) == 0)  return 32;
    return 16;
}

// Plain8 tile decoder adapter matching SplitV4/TrellisV8/TrellisV16 static decode_row signature
struct DecPlain8 {
    static constexpr int WORDS = 64;
    template <int F>
    static inline void decode_row_const(const uint32_t* w, uint32_t (&a)[4]) {
        a[0] = w[4 * F + 0];
        a[1] = w[4 * F + 1];
        a[2] = w[4 * F + 2];
        a[3] = w[4 * F + 3];
    }
    static inline void decode_row(const uint32_t* w, int f, uint32_t (&a)[4]) {
        a[0] = w[4 * f + 0];
        a[1] = w[4 * f + 1];
        a[2] = w[4 * f + 2];
        a[3] = w[4 * f + 3];
    }
};

template <typename Fn>
inline void dispatch_fitq2_decoder(int32_t code_id, Fn&& fn) {
    switch (code_id) {
        case fitq2::CODE_FQ0P5:  fn.template operator()<fitq2::DecFq0p5,  false>(); break;
        case fitq2::CODE_FQ0P75: fn.template operator()<fitq2::DecFq0p75, false>(); break;
        case fitq2::CODE_FQ1:    fn.template operator()<fitq2::DecFq1,    false>(); break;
        case fitq2::CODE_FQ1P25: fn.template operator()<fitq2::DecFq1p25, false>(); break;
        case fitq2::CODE_FQ1P5:  fn.template operator()<fitq2::DecFq1p5,  false>(); break;
        case fitq2::CODE_FQ1P75: fn.template operator()<fitq2::DecFq1p75, false>(); break;
        case fitq2::CODE_FQ2:    fn.template operator()<fitq2::DecFq2,    false>(); break;
        case fitq2::CODE_FQ2P5:  fn.template operator()<fitq2::DecFq2p5,  false>(); break;
        case fitq2::CODE_FQ3:    fn.template operator()<fitq2::DecFq3,    false>(); break;
        case fitq2::CODE_FQ3P5:  fn.template operator()<fitq2::DecFq3p5,  false>(); break;
        case fitq2::CODE_FQ4:    fn.template operator()<fitq2::DecFq4,    false>(); break;
        case fitq2::CODE_FQ4P5:  fn.template operator()<fitq2::DecFq4p5,  false>(); break;
        case fitq2::CODE_FQ5:    fn.template operator()<fitq2::DecFq5,    true>();  break;
        case fitq2::CODE_FQ5P5:  fn.template operator()<fitq2::DecFq5p5,  true>();  break;
        case fitq2::CODE_FQ6:    fn.template operator()<fitq2::DecFq6,    true>();  break;
        case fitq2::CODE_PLAIN8: fn.template operator()<DecPlain8,        true>();  break;
        default: break;
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__clang__) || defined(__GNUC__)
  #if defined(__ARM_FEATURE_DOTPROD)
    #define FITQ2_TARGET_DOTPROD
  #else
    #define FITQ2_TARGET_DOTPROD __attribute__((target("arch=armv8.4-a+dotprod")))
  #endif
  #if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
    #define FITQ2_TARGET_I8MM
  #else
    #define FITQ2_TARGET_I8MM    __attribute__((target("arch=armv8.6-a+i8mm+dotprod")))
  #endif
#else
  #define FITQ2_TARGET_DOTPROD
  #define FITQ2_TARGET_I8MM
#endif

// Fast 128-wide NEON butterfly Walsh-Hadamard transform (also supports 16, 32, 64)
FITQ2_TARGET_DOTPROD
void hadamard_neon_f32(float* x, int B) {
    if (B <= 1) return;
    // Stage h = 1 & h = 2 fused per 4-float NEON vector:
    // H_4 * [x0, x1, x2, x3]^T = [(x0+x1)+(x2+x3), (x0-x1)+(x2-x3), (x0+x1)-(x2+x3), (x0-x1)-(x2-x3)]
    static const float kSign1[4] = {1.0f, -1.0f, 1.0f, -1.0f};
    const float32x4_t s1 = vld1q_f32(kSign1);
    for (int i = 0; i < B; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        // [x0+x1, x0-x1, x2+x3, x2-x3]
        float32x4_t p0 = vtrn1q_f32(v, v);
        float32x4_t p1 = vtrn2q_f32(v, v);
        float32x4_t t1 = vfmaq_f32(p0, p1, s1);
        float32x2_t lo = vget_low_f32(t1);
        float32x2_t hi = vget_high_f32(t1);
        vst1q_f32(x + i, vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi)));
    }
    // Stages h = 4, 8, 16, 32, 64: pure 4-wide float32x4_t butterfly!
    for (int h = 4; h < B; h <<= 1) {
        for (int i = 0; i < B; i += (h << 1)) {
            for (int j = i; j < i + h; j += 4) {
                float32x4_t u = vld1q_f32(x + j);
                float32x4_t v = vld1q_f32(x + j + h);
                vst1q_f32(x + j,     vaddq_f32(u, v));
                vst1q_f32(x + j + h, vsubq_f32(u, v));
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(B));
    const float32x4_t vscale = vdupq_n_f32(inv_sqrt);
    for (int i = 0; i < B; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vscale));
    }
}

// Quantize one rotated block of length B (multiple of 16) to symmetric int8 [-127, 127] with NEON RNE + horizontal sum_a
FITQ2_TARGET_DOTPROD
void quantize_block_neon_a8(const float* x_rot, int B, int8_t* out_q8, float* out_sx, int32_t* out_sum_a) {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < B; i += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x_rot + i)));
        if (i + 4 < B) {
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x_rot + i + 4)));
        }
    }
    const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    if (amax == 0.0f) {
        for (int i = 0; i < B; ++i) out_q8[i] = 0;
        *out_sx = 0.0f;
        *out_sum_a = 0;
        return;
    }
    const float sx = amax / 127.0f;
    const float inv_sx = 127.0f / amax;
    const float32x4_t vinv = vdupq_n_f32(inv_sx);
    const int32x4_t vmin_i = vdupq_n_s32(-127);
    const int32x4_t vmax_i = vdupq_n_s32(127);
    int32_t total_sum = 0;

    for (int i = 0; i < B; i += 16) {
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_rot + i +  0), vinv)), vmin_i), vmax_i);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_rot + i +  4), vinv)), vmin_i), vmax_i);
        int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_rot + i +  8), vinv)), vmin_i), vmax_i);
        int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_rot + i + 12), vinv)), vmin_i), vmax_i);
        int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int8x16_t b0123 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        vst1q_s8(out_q8 + i, b0123);
        total_sum += static_cast<int32_t>(vaddlvq_s8(b0123));
    }
    *out_sx = sx;
    *out_sum_a = total_sum;
}
#endif // __aarch64__

void hadamard_scalar_f32(float* x, int B) {
    if (B <= 1) return;
    for (int h = 1; h < B; h <<= 1) {
        for (int i = 0; i < B; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(B));
    for (int i = 0; i < B; ++i) x[i] *= inv_sqrt;
}

void quantize_block_scalar_a8(const float* x_rot, int B, int8_t* out_q8, float* out_sx, int32_t* out_sum_a) {
    float amax = 0.0f;
    for (int i = 0; i < B; ++i) {
        const float a = std::fabs(x_rot[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        for (int i = 0; i < B; ++i) out_q8[i] = 0;
        *out_sx = 0.0f;
        *out_sum_a = 0;
        return;
    }
    const float sx = amax / 127.0f;
    const float inv_sx = 127.0f / amax;
    int32_t sum = 0;
    for (int i = 0; i < B; ++i) {
        int q = static_cast<int>(std::nearbyint(x_rot[i] * inv_sx));
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        out_q8[i] = static_cast<int8_t>(q);
        sum += q;
    }
    *out_sx = sx;
    *out_sum_a = sum;
}

// Pack linear [M, K] int8 activations into 2x8 micro-tiles [ceil(M/2), blocks_per_row, a8_block/8, 16] over [mp_begin, mp_end)
inline void pack_mm2x8_microtiles_range(ggml_fitq2::Fitq2A8Activations& a8, int mp_begin, int mp_end) {
    const int M = a8.M;
    const int K = a8.K;
    const int B = a8.a8_block;
    const int n_blk = a8.blocks_per_row;
    const int k8_per_blk = B / 8;

    for (int mp = mp_begin; mp < mp_end; ++mp) {
        const int m0 = 2 * mp;
        const int m1 = 2 * mp + 1;
        const int8_t* row0 = a8.q8_linear.data() + static_cast<size_t>(m0) * K;
        const int8_t* row1 = (m1 < M) ? (a8.q8_linear.data() + static_cast<size_t>(m1) * K) : nullptr;
        int8_t* dst_mp = a8.q8_mm2x8.data() + static_cast<size_t>(mp) * static_cast<size_t>(K) * 2u;

        for (int b = 0; b < n_blk; ++b) {
            const int k_base = b * B;
            int8_t* dst_blk = dst_mp + static_cast<size_t>(b) * static_cast<size_t>(B) * 2u;
#if defined(__aarch64__) || defined(_M_ARM64)
            for (int sub = 0; sub < k8_per_blk; sub += 2) {
                const int k_off = k_base + sub * 8;
                const int64x2_t v0 = vreinterpretq_s64_s8(vld1q_s8(row0 + k_off));
                const int64x2_t v1 = row1 ? vreinterpretq_s64_s8(vld1q_s8(row1 + k_off)) : vdupq_n_s64(0);
                vst1q_s8(dst_blk + (sub + 0) * 16, vreinterpretq_s8_s64(vzip1q_s64(v0, v1)));
                vst1q_s8(dst_blk + (sub + 1) * 16, vreinterpretq_s8_s64(vzip2q_s64(v0, v1)));
            }
#else
            for (int sub = 0; sub < k8_per_blk; ++sub) {
                const int k_off = k_base + sub * 8;
                fitq2_copy_bytes(dst_blk + sub * 16, row0 + k_off, 8);
                if (row1) {
                    fitq2_copy_bytes(dst_blk + sub * 16 + 8, row1 + k_off, 8);
                } else {
                    fitq2_zero_bytes(dst_blk + sub * 16 + 8, 8);
                }
            }
#endif
        }
    }
}

inline void pack_mm2x8_microtiles(ggml_fitq2::Fitq2A8Activations& a8) {
    const int n_blk = a8.K / a8.a8_block;
    const int m_pairs = (a8.M + 1) / 2;
    a8.blocks_per_row = n_blk;
    a8.m_pairs = m_pairs;
    a8.q8_mm2x8.resize(static_cast<size_t>(m_pairs) * static_cast<size_t>(a8.K) * 2u);
    pack_mm2x8_microtiles_range(a8, 0, m_pairs);
}

// =================================================================================================
// ARMv8.6 FEAT_I8MM Hardware Kernels (USMMLA + USDOT) & ARMv8.4 FEAT_DotProd Exact Equivalent (SDOT)
// =================================================================================================
#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)

// =================================================================================================
// Compile-time NEON 128-bit SWAR Decoders for Active FITQ 2.0 Codes (fq1p5, fq1p75, fq2, fq2p5)
// Exact nibble reduction identity: A - 15 * ((A >> 4) & 0x0F0F0F0F) == (A & 0x0F) + (A >> 4) per byte.
// Zero GP-register crossings, zero byte carry, zero out-of-line calls, zero tile over-reads.
// =================================================================================================
alignas(16) static constexpr uint32_t kFitqK0Mul[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u,
};
alignas(16) static constexpr uint32_t kFitqK1Mul[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u,
};

struct alignas(16) FitqTbl16x16 { uint8_t v[16][16]; };
struct alignas(16) FitqSh16x4   { int32_t v[16][4];  };
struct alignas(16) FitqTbl8x16  { uint8_t v[8][16];  };
struct alignas(16) FitqSh8x4    { int32_t v[8][4];   };
struct alignas(16) FitqTbl4x16  { uint8_t v[4][16];  };
struct alignas(16) FitqSh4x4    { int32_t v[4][4];   };

// 1-register (vqtbl1q_u8) coarse shuffle indices for fq2/fq3/fq4/fq5/fq6 on 4-word windows
alignas(16) static constexpr uint8_t kFq2Tbl0[16] = {
    7, 0, 1, 2,  6, 7, 0, 1,  5, 6, 7, 0,  4, 5, 6, 7,
};
alignas(16) static constexpr uint8_t kFq2Tbl4[16] = {
    11, 4, 5, 6,  10, 11, 4, 5,  9, 10, 11, 4,  8, 9, 10, 11,
};
alignas(16) static constexpr uint8_t kFq2Tbl8[16] = {
    15, 8, 9, 10,  14, 15, 8, 9,  13, 14, 15, 8,  12, 13, 14, 15,
};

inline void fitq2_constexpr_oob_trap() {}

template <int WORDS, int KS, int N_GRPS>
struct SlidingWinTbls {
    uint8_t hi[N_GRPS][16];
    uint8_t lo[N_GRPS][16];
};

template <int WORDS, int KS, int N_GRPS>
constexpr SlidingWinTbls<WORDS, KS, N_GRPS> make_sliding_win_tbls(const int (&bases)[N_GRPS]) {
    SlidingWinTbls<WORDS, KS, N_GRPS> out{};
    constexpr int TOTAL_BITS = 32 * WORDS;
    constexpr int N_BYTES = 4 * WORDS;
    for (int g = 0; g < N_GRPS; ++g) {
        const int base = bases[g];
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * g + i;
            const int e = (t + 1) * KS;
            const int b = ((e - 32) % TOTAL_BITS + TOTAL_BITS) % TOTAL_BITS;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % WORDS;
            const int r = b & 31;
            const int rb = r >> 3;
            const int rbit = r & 7;
            const int B[8] = {
                4 * i0 + 3, 4 * i0 + 2, 4 * i0 + 1, 4 * i0 + 0,
                4 * i1 + 3, 4 * i1 + 2, 4 * i1 + 1, 4 * i1 + 0,
            };
            const int hi0 = (B[rb + 3] - base + N_BYTES) % N_BYTES;
            const int hi1 = (B[rb + 2] - base + N_BYTES) % N_BYTES;
            const int hi2 = (B[rb + 1] - base + N_BYTES) % N_BYTES;
            const int hi3 = (B[rb + 0] - base + N_BYTES) % N_BYTES;
            const int lo0 = (rbit == 0) ? 0xFF : ((B[rb + 4] - base + N_BYTES) % N_BYTES);
            if (hi0 >= 16 || hi1 >= 16 || hi2 >= 16 || hi3 >= 16 || (lo0 != 0xFF && lo0 >= 16)) {
                fitq2_constexpr_oob_trap();
            }
            out.hi[g][4 * i + 0] = static_cast<uint8_t>(hi0);
            out.hi[g][4 * i + 1] = static_cast<uint8_t>(hi1);
            out.hi[g][4 * i + 2] = static_cast<uint8_t>(hi2);
            out.hi[g][4 * i + 3] = static_cast<uint8_t>(hi3);
            out.lo[g][4 * i + 0] = static_cast<uint8_t>(lo0);
            out.lo[g][4 * i + 1] = 0xFFu;
            out.lo[g][4 * i + 2] = 0xFFu;
            out.lo[g][4 * i + 3] = 0xFFu;
        }
    }
    return out;
}

static constexpr int kFq1p25WinBase[8]  = {32, 0, 0, 4, 12, 16, 20, 24};
static constexpr int kFq1p5WinBase[8]   = {40, 0, 4, 8, 16, 20, 28, 32};
static constexpr int kFq1p75WinBase[16] = {44, 0, 0, 0, 4, 8, 12, 12, 16, 20, 24, 28, 32, 36, 40, 40};
static constexpr int kFq3p5WinBase[16]  = {36, 0, 0, 0, 0, 4, 8, 12, 12, 16, 20, 24, 24, 28, 32, 36};

constexpr FitqTbl16x16 make_fq3p5_win_tbls() {
    FitqTbl16x16 out{};
    constexpr int N_BYTES = 48;
    for (int f = 0; f < 16; ++f) {
        const int base = kFq3p5WinBase[f];
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * f + i;
            const int e = (t + 1) * 6;
            const int b = ((e - 32) % 384 + 384) % 384;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % 12;
            const int rb = (b & 31) >> 3;
            const int B[8] = {
                4 * i0 + 3, 4 * i0 + 2, 4 * i0 + 1, 4 * i0 + 0,
                4 * i1 + 3, 4 * i1 + 2, 4 * i1 + 1, 4 * i1 + 0,
            };
            for (int k = 0; k < 4; ++k) {
                const int rel = (B[rb + 4 - k] - base + N_BYTES) % N_BYTES;
                if (rel >= 16) {
                    fitq2_constexpr_oob_trap();
                }
                out.v[f][4 * i + k] = static_cast<uint8_t>(rel);
            }
        }
    }
    return out;
}

template <int WORDS, int KS, int N_GROUPS>
struct ByteTrellisTbls {
    uint8_t v[N_GROUPS][16];
};

template <int WORDS, int KS, int N_GROUPS>
constexpr ByteTrellisTbls<WORDS, KS, N_GROUPS> make_byte_trellis_tbls() {
    ByteTrellisTbls<WORDS, KS, N_GROUPS> out{};
    constexpr int TOTAL_BITS = 32 * WORDS;
    for (int g = 0; g < N_GROUPS; ++g) {
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * g + i;
            const int e = (t + 1) * KS;
            const int b = ((e - 32) % TOTAL_BITS + TOTAL_BITS) % TOTAL_BITS;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % WORDS;
            const int rb = (b & 31) >> 3;
            const uint8_t B[8] = {
                static_cast<uint8_t>(4 * i0 + 3),
                static_cast<uint8_t>(4 * i0 + 2),
                static_cast<uint8_t>(4 * i0 + 1),
                static_cast<uint8_t>(4 * i0 + 0),
                static_cast<uint8_t>(4 * i1 + 3),
                static_cast<uint8_t>(4 * i1 + 2),
                static_cast<uint8_t>(4 * i1 + 1),
                static_cast<uint8_t>(4 * i1 + 0),
            };
            out.v[g][4 * i + 0] = B[rb + 3];
            out.v[g][4 * i + 1] = B[rb + 2];
            out.v[g][4 * i + 2] = B[rb + 1];
            out.v[g][4 * i + 3] = B[rb + 0];
        }
    }
    return out;
}

struct Fq0p75Tables {
    FitqTbl4x16 hi;
    FitqTbl4x16 lo;
    FitqSh4x4   shl;
    FitqSh4x4   shr;
};

constexpr Fq0p75Tables make_fq0p75_tbls() {
    Fq0p75Tables out{};
    for (int g = 0; g < 4; ++g) {
        for (int i = 0; i < 4; ++i) {
            const int f = 4 * g + i;
            const int e = (f + 1) * 12;
            const int b = ((e - 32) % 192 + 192) % 192;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % 6;
            const int r = b & 31;
            for (int k = 0; k < 4; ++k) {
                out.hi.v[g][4 * i + k] = static_cast<uint8_t>(4 * i0 + k);
                out.lo.v[g][4 * i + k] = (r == 0) ? 0xFFu : static_cast<uint8_t>(4 * i1 + k);
            }
            out.shl.v[g][i] = r;
            out.shr.v[g][i] = (r == 0) ? 0 : (r - 32);
        }
    }
    return out;
}

struct TrellisV8Tables {
    FitqTbl8x16 hi;
    FitqTbl8x16 lo;
    FitqSh8x4   shl;
    FitqSh8x4   shr;
};

template <int KS>
constexpr TrellisV8Tables make_trellis_v8_tbls() {
    TrellisV8Tables out{};
    constexpr int TOTAL_BITS = 32 * KS;
    for (int rp = 0; rp < 8; ++rp) {
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * rp + i;
            const int e = (t + 1) * KS;
            const int b = ((e - 32) % TOTAL_BITS + TOTAL_BITS) % TOTAL_BITS;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % KS;
            const int r = b & 31;
            for (int k = 0; k < 4; ++k) {
                out.hi.v[rp][4 * i + k] = static_cast<uint8_t>(4 * i0 + k);
                out.lo.v[rp][4 * i + k] = (r == 0) ? 0xFFu : static_cast<uint8_t>(4 * i1 + k);
            }
            out.shl.v[rp][i] = r;
            out.shr.v[rp][i] = (r == 0) ? 0 : (r - 32);
        }
    }
    return out;
}

constexpr FitqTbl16x16 make_fq5p5_single_tbl() {
    FitqTbl16x16 out{};
    for (int f = 0; f < 16; ++f) {
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * f + i;
            const int e = (t + 1) * 6;
            const int b = ((e - 32) % 384 + 384) % 384;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % 12;
            const int rb = (b & 31) >> 3;
            const uint8_t B[8] = {
                static_cast<uint8_t>(4 * i0 + 3),
                static_cast<uint8_t>(4 * i0 + 2),
                static_cast<uint8_t>(4 * i0 + 1),
                static_cast<uint8_t>(4 * i0 + 0),
                static_cast<uint8_t>(4 * i1 + 3),
                static_cast<uint8_t>(4 * i1 + 2),
                static_cast<uint8_t>(4 * i1 + 1),
                static_cast<uint8_t>(4 * i1 + 0),
            };
            out.v[f][4 * i + 0] = B[rb + 4];
            out.v[f][4 * i + 1] = B[rb + 3];
            out.v[f][4 * i + 2] = B[rb + 2];
            out.v[f][4 * i + 3] = B[rb + 1];
        }
    }
    return out;
}

static constexpr int kFq2p5WinBase[16] = {
    76, 0, 0, 12, 16, 16, 24, 32, 32, 40, 40, 48, 56, 56, 64, 72,
};

struct Fq2p5Tables {
    FitqTbl16x16 hi;
    FitqTbl16x16 lo;
    FitqSh16x4   shl;
    FitqSh16x4   shr;
};

constexpr Fq2p5Tables make_fq2p5_tbls() {
    Fq2p5Tables out{};
    for (int f = 0; f < 16; ++f) {
        const int base = kFq2p5WinBase[f];
        for (int i = 0; i < 4; ++i) {
            const int t  = 4 * f + i;
            const int e  = (t + 1) * 10;
            const int b  = ((e - 32) % 640 + 640) % 640;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1) % 20;
            const int r  = b & 31;
            const int rb = r >> 3;
            const int rbit = r & 7;
            const int B[8] = {
                4 * i0 + 3, 4 * i0 + 2, 4 * i0 + 1, 4 * i0 + 0,
                4 * i1 + 3, 4 * i1 + 2, 4 * i1 + 1, 4 * i1 + 0,
            };
            // Little-endian u32 of (w[i0] << r) | (w[i1] >> (32 - r))
            out.hi.v[f][4 * i + 0] = static_cast<uint8_t>((B[rb + 3] - base + 80) % 80);
            out.hi.v[f][4 * i + 1] = static_cast<uint8_t>((B[rb + 2] - base + 80) % 80);
            out.hi.v[f][4 * i + 2] = static_cast<uint8_t>((B[rb + 1] - base + 80) % 80);
            out.hi.v[f][4 * i + 3] = static_cast<uint8_t>((B[rb + 0] - base + 80) % 80);
            out.lo.v[f][4 * i + 0] = (rbit == 0) ? 0xFFu : static_cast<uint8_t>((B[rb + 4] - base + 80) % 80);
            out.lo.v[f][4 * i + 1] = 0xFFu;
            out.lo.v[f][4 * i + 2] = 0xFFu;
            out.lo.v[f][4 * i + 3] = 0xFFu;
            out.shl.v[f][i] = rbit;
            out.shr.v[f][i] = (rbit == 0) ? 0 : (rbit - 8);
        }
    }
    return out;
}

static constexpr ByteTrellisTbls<4,  8, 4> kFq0p5Tbl   = make_byte_trellis_tbls<4, 8, 4>();
static constexpr Fq0p75Tables              kFq0p75Tbls = make_fq0p75_tbls();
static constexpr ByteTrellisTbls<8,  8, 8> kFq1Tbl     = make_byte_trellis_tbls<8, 8, 8>();
static constexpr SlidingWinTbls<10, 10, 8>  kFq1p25Win  = make_sliding_win_tbls<10, 10, 8>(kFq1p25WinBase);
static constexpr SlidingWinTbls<12, 12, 8>  kFq1p5Win   = make_sliding_win_tbls<12, 12, 8>(kFq1p5WinBase);
static constexpr SlidingWinTbls<14,  7, 16> kFq1p75Win  = make_sliding_win_tbls<14,  7, 16>(kFq1p75WinBase);
static constexpr Fq2p5Tables                kFq2p5Tbls  = make_fq2p5_tbls();
static constexpr FitqTbl16x16               kFq3p5Win   = make_fq3p5_win_tbls();
alignas(16) static constexpr int32_t kShl2460[4] = { 2,  4,  6,  0};
alignas(16) static constexpr int32_t kShr2460[4] = {-6, -4, -2,  0};
alignas(16) static constexpr int32_t kShl4040[4] = { 4,  0,  4,  0};
alignas(16) static constexpr int32_t kShr4040[4] = {-4,  0, -4,  0};
alignas(16) static constexpr int32_t kShl7654[4] = { 7,  6,  5,  4};
alignas(16) static constexpr int32_t kShr7654[4] = {-1, -2, -3, -4};
alignas(16) static constexpr int32_t kShl3210[4] = { 3,  2,  1,  0};
alignas(16) static constexpr int32_t kShr3210[4] = {-5, -6, -7,  0};

alignas(16) static constexpr int32_t  kFq3FineShr0[4]   = {  3,  2,  1,  0 };
alignas(16) static constexpr int32_t  kFq3FineShr1[4]   = { -1, -2, -3, -4 };
alignas(16) static constexpr int32_t  kFq5p5Shr[4]      = { -2, -4, -6, -8 };
alignas(16) static constexpr int32_t  kFine3EvShr[4]    = { 0, -3,  0, -3 };
alignas(16) static constexpr int32_t  kFine3OddShrA[4]  = { 0, -3, -6, -7 };
alignas(16) static constexpr uint32_t kFine3OddMaskA[4] = { 0x07070707u, 0x07070707u, 0x03030303u, 0x01010101u };
alignas(16) static constexpr int32_t  kFine3OddShrB[4]  = { 0,  0, -4, -5 };
alignas(16) static constexpr uint32_t kFine3OddMaskB[4] = { 0x00000000u, 0x00000000u, 0x04040404u, 0x06060606u };
alignas(16) static constexpr uint8_t  kFq5EvTblIdx[16]  = { 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7 };
alignas(16) static constexpr uint8_t  kFq5OdATblIdx[16] = { 8, 9, 10, 11, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7 };
alignas(16) static constexpr uint8_t  kFq5OdBTblIdx[16] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 4, 5, 6, 7, 8, 9, 10, 11 };

template <typename Dec>
constexpr bool kHasNeonTileDecoder =
    std::is_same_v<Dec, fitq2::DecFq0p5>  ||
    std::is_same_v<Dec, fitq2::DecFq0p75> ||
    std::is_same_v<Dec, fitq2::DecFq1>    ||
    std::is_same_v<Dec, fitq2::DecFq1p25> ||
    std::is_same_v<Dec, fitq2::DecFq1p5>  ||
    std::is_same_v<Dec, fitq2::DecFq1p75> ||
    std::is_same_v<Dec, fitq2::DecFq2>    ||
    std::is_same_v<Dec, fitq2::DecFq2p5>  ||
    std::is_same_v<Dec, fitq2::DecFq3>    ||
    std::is_same_v<Dec, fitq2::DecFq3p5>  ||
    std::is_same_v<Dec, fitq2::DecFq4>    ||
    std::is_same_v<Dec, fitq2::DecFq4p5>  ||
    std::is_same_v<Dec, fitq2::DecFq5>    ||
    std::is_same_v<Dec, fitq2::DecFq5p5>  ||
    std::is_same_v<Dec, fitq2::DecFq6>;

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fq2_pair01_vx(
    const uint8_t* c_ptr,
    int G,
    uint8x16_t& c_prev,
    uint32x4_t& vx0,
    uint32x4_t& vx1) {

    const uint8x16_t c_curr = vld1q_u8(c_ptr + 16 * G);
    if (G == 0) {
        c_prev = vld1q_u8(c_ptr + 48);
    }
    const uint8x16_t t0 = vld1q_u8(kFq2Tbl0);
    vx0 = vreinterpretq_u32_u8(vqtbl1q_u8(vextq_u8(c_prev, c_curr, 12), t0));
    c_prev = c_curr;
    vx1 = vreinterpretq_u32_u8(vqtbl1q_u8(c_prev, t0));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fq2_pair23_vx(
    uint8x16_t c_curr,
    uint32x4_t& vx2,
    uint32x4_t& vx3) {

    const uint8_t* t4p = kFq2Tbl4;
    const uint8_t* t8p = kFq2Tbl8;
    asm("" : "+r"(t4p), "+r"(t8p));
    vx2 = vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, vld1q_u8(t4p)));
    vx3 = vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, vld1q_u8(t8p)));
}

template <int F>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_row_fq1p75_win_neon(
    uint8x16_t win,
    int32x4_t shl,
    int32x4_t shr,
    uint32x4_t vk0,
    uint8x16_t v0f) {

    const uint32x4_t hi = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq1p75Win.hi[F])));
    const uint32x4_t lo = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq1p75Win.lo[F])));
    const uint32x4_t vx = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    return vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4));
}

template <int RP, const auto& WinTbl>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_pair_trellis_v8_win_neon(
    uint8x16_t win,
    int32x4_t shl,
    int32x4_t shr,
    uint32x4_t vk0,
    uint32x4_t vk1,
    uint8x16_t v0f,
    uint8x16_t& out_r0,
    uint8x16_t& out_r1) {

    const uint32x4_t hi  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(WinTbl.hi[RP])));
    const uint32x4_t lo  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(WinTbl.lo[RP])));
    const uint32x4_t vx  = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
    const uint8x16_t a8  = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint8x16_t b8  = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    const uint32x4_t a_s = vreinterpretq_u32_u8(vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4)));
    const uint32x4_t b_s = vreinterpretq_u32_u8(vaddq_u8(vandq_u8(b8, v0f), vshrq_n_u8(b8, 4)));
    out_r0 = vreinterpretq_u8_u32(vzip1q_u32(a_s, b_s));
    out_r1 = vreinterpretq_u8_u32(vzip2q_u32(a_s, b_s));
}

template <int Lane>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine1_pair_lane_x8(
    uint32x4_t vf_vec,
    int32x4_t v_shr0,
    int32x4_t v_shr1,
    uint8x16_t v08,
    uint8x16_t& fv0_x8,
    uint8x16_t& fv1_x8) {

    const uint32x4_t vwf = vdupq_laneq_u32(vf_vec, Lane);
    fv0_x8 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(vwf, v_shr0)), v08);
    fv1_x8 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(vwf, v_shr1)), v08);
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void unpack_trellis_v16_4rows(
    uint32x4_t S,
    uint8x16_t& r0,
    uint8x16_t& r1,
    uint8x16_t& r2,
    uint8x16_t& r3) {

    const uint8x16_t v03  = vdupq_n_u8(0x03u);
    const uint8x16_t s_u8 = vreinterpretq_u8_u32(S);
    const uint32x4_t w0 = vreinterpretq_u32_u8(vandq_u8(s_u8, v03));
    const uint32x4_t w1 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(s_u8, 2), v03));
    const uint32x4_t w2 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(s_u8, 4), v03));
    const uint32x4_t w3 = vreinterpretq_u32_u8(vshrq_n_u8(s_u8, 6));

    const uint64x2_t t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(w0, w1));
    const uint64x2_t t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(w0, w1));
    const uint64x2_t t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(w2, w3));
    const uint64x2_t t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(w2, w3));

    r0 = vreinterpretq_u8_u64(vzip1q_u64(t01_lo, t23_lo));
    r1 = vreinterpretq_u8_u64(vzip1q_u64(t01_hi, t23_hi));
    r2 = vreinterpretq_u8_u64(vzip2q_u64(t01_lo, t23_lo));
    r3 = vreinterpretq_u8_u64(vzip2q_u64(t01_hi, t23_hi));
}

template <int RP>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_pair_fq1_neon(
    const uint8x16x2_t& tile2,
    uint32x4_t vk0,
    uint8x16_t v0f,
    uint8x16_t& out_r0,
    uint8x16_t& out_r1) {

    const uint32x4_t vx = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(kFq1Tbl.v[RP])));
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint32x4_t lo = vreinterpretq_u32_u8(vandq_u8(a8, v0f));
    const uint32x4_t hi = vreinterpretq_u32_u8(vshrq_n_u8(a8, 4));
    const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn1q_u32(lo, hi));
    const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn2q_u32(lo, hi));
    out_r0 = vreinterpretq_u8_u64(vzip1q_u64(t1, t2));
    out_r1 = vreinterpretq_u8_u64(vzip2q_u64(t1, t2));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_coarse2_from_vx(uint32x4_t vx, uint32x4_t vk0, uint8x16_t v0f) {
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    return vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine1_pair_x8(
    uint32_t wf,
    int32x4_t v_shr0,
    int32x4_t v_shr1,
    uint8x16_t v08,
    uint8x16_t& fv0_x8,
    uint8x16_t& fv1_x8) {

    const uint32x4_t vwf = vdupq_n_u32(wf);
    fv0_x8 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(vwf, v_shr0)), v08);
    fv1_x8 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(vwf, v_shr1)), v08);
}

template <int F>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_row_fq2p5_neon(
    uint8x16_t win,
    int32x4_t shl,
    int32x4_t shr,
    uint32x4_t vk0,
    uint32x4_t vk1,
    uint8x16_t v0f) {
    const uint32x4_t hi  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq2p5Tbls.hi.v[F])));
    const uint32x4_t lo  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq2p5Tbls.lo.v[F])));
    const uint32x4_t vx  = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
    const uint8x16_t a8  = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint8x16_t b8  = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    const uint8x16_t c   = vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4));
    return vaddq_u8(c, vandq_u8(b8, v0f));
}

struct Fq5FineConsts {
    uint8x16_t v07;
    uint8x16_t ev_tbl;
    int32x4_t  ev_shr;
    uint8x16_t oda_tbl;
    uint8x16_t odb_tbl;
    int32x4_t  oda_shr;
    uint32x4_t oda_mask;
    int32x4_t  odb_shr;
    uint32x4_t odb_mask;
};

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
Fq5FineConsts load_fq5_fine_consts() {
    return Fq5FineConsts{
        vdupq_n_u8(0x07u),
        vld1q_u8(kFq5EvTblIdx),
        vld1q_s32(kFine3EvShr),
        vld1q_u8(kFq5OdATblIdx),
        vld1q_u8(kFq5OdBTblIdx),
        vld1q_s32(kFine3OddShrA),
        vld1q_u32(kFine3OddMaskA),
        vld1q_s32(kFine3OddShrB),
        vld1q_u32(kFine3OddMaskB),
    };
}

template <int F>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_coarse3_from_vx(uint32x4_t vx, uint32x4_t vk0, uint32x4_t vk1, uint8x16_t v0f) {
    (void)F;
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint8x16_t b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    const uint8x16_t c  = vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4));
    return vaddq_u8(c, vandq_u8(b8, v0f));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine2_quad_x4(const uint8x16_t v_wf, uint8x16_t (&fv_x4)[4]) {
    // 1 word per row (16x 2-bit packed values): nibbles contain pairs [v_{4k}, v_{4k+1}], [v_{4k+2}, v_{4k+3}]
    // Compute 4 * fine across 4 rows simultaneously with zero variable shifts, then 4x4 u32 transpose.
    const uint8x16_t v0c = vdupq_n_u8(0x0Cu);
    const uint32x4_t p0  = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p1  = vreinterpretq_u32_u8(vandq_u8(v_wf, v0c));
    const uint32x4_t p2  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p3  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 4), v0c));

    const uint64x2_t t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(p0, p1));
    const uint64x2_t t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(p0, p1));
    const uint64x2_t t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(p2, p3));
    const uint64x2_t t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(p2, p3));

    fv_x4[0] = vreinterpretq_u8_u64(vzip1q_u64(t01_lo, t23_lo));
    fv_x4[1] = vreinterpretq_u8_u64(vzip1q_u64(t01_hi, t23_hi));
    fv_x4[2] = vreinterpretq_u8_u64(vzip2q_u64(t01_lo, t23_lo));
    fv_x4[3] = vreinterpretq_u8_u64(vzip2q_u64(t01_hi, t23_hi));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine2_pair01_x4(const uint8x16_t v_wf, uint8x16_t& fv0, uint8x16_t& fv1) {
    const uint8x16_t v0c = vdupq_n_u8(0x0Cu);
    const uint32x4_t p0  = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p1  = vreinterpretq_u32_u8(vandq_u8(v_wf, v0c));
    const uint32x4_t p2  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p3  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 4), v0c));
    const uint64x2_t t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(p0, p1));
    const uint64x2_t t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(p0, p1));
    const uint64x2_t t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(p2, p3));
    const uint64x2_t t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(p2, p3));
    fv0 = vreinterpretq_u8_u64(vzip1q_u64(t01_lo, t23_lo));
    fv1 = vreinterpretq_u8_u64(vzip1q_u64(t01_hi, t23_hi));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine2_pair23_x4(const uint8x16_t v_wf, uint8x16_t& fv2, uint8x16_t& fv3) {
    const uint8x16_t v0c = vdupq_n_u8(0x0Cu);
    const uint32x4_t p0  = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p1  = vreinterpretq_u32_u8(vandq_u8(v_wf, v0c));
    const uint32x4_t p2  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 2), v0c));
    const uint32x4_t p3  = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 4), v0c));
    const uint64x2_t t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(p0, p1));
    const uint64x2_t t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(p0, p1));
    const uint64x2_t t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(p2, p3));
    const uint64x2_t t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(p2, p3));
    fv2 = vreinterpretq_u8_u64(vzip2q_u64(t01_lo, t23_lo));
    fv3 = vreinterpretq_u8_u64(vzip2q_u64(t01_hi, t23_hi));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_fine4_pair_x4(const uint8x16_t v_wf, uint8x16_t& fv0_x4, uint8x16_t& fv1_x4) {
    const uint8x16_t v3c  = vdupq_n_u8(0x3Cu);
    const uint32x4_t lo_x4 = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8(v_wf, 2), v3c));
    const uint32x4_t hi_x4 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8(v_wf, 2), v3c));
    fv0_x4 = vreinterpretq_u8_u32(vzip1q_u32(lo_x4, hi_x4));
    fv1_x4 = vreinterpretq_u8_u32(vzip2q_u32(lo_x4, hi_x4));
}

template <int F>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_row_fq5p5_coarse_win_neon(uint8x16_t win, int32x4_t v_fq5p5_shr, uint32x4_t v00ffffff, uint32x4_t vk0, uint32x4_t vk1, uint8x16_t v0f) {
    const uint32x4_t u  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq3p5Win.v[F])));
    const uint32x4_t vx = vandq_u32(vshlq_u32(u, v_fq5p5_shr), v00ffffff);
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint8x16_t b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    return vaddq_u8(vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4)), vandq_u8(b8, v0f));
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_coarse4_from_vx(uint32x4_t vx, uint32x4_t vk0, uint32x4_t vk1, uint8x16_t v0f) {
    const uint8x16_t a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    const uint8x16_t b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    const uint8x16_t ca = vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8(a8, 4));
    const uint8x16_t cb = vaddq_u8(vandq_u8(b8, v0f), vshrq_n_u8(b8, 4));
    return vaddq_u8(ca, cb);
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_fq5_fine_ev(uint8x16_t u012, uint8x16_t c0) {
    const uint8_t* te = kFq5EvTblIdx;
    const int32_t* se = kFine3EvShr;
    asm("" : "+r"(te), "+r"(se));
    const uint32x4_t ev_in  = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(te)));
    const uint8x16_t fv0    = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(ev_in, vld1q_s32(se))), vdupq_n_u8(0x07u));
    const uint8x16_t fv0_x7 = vsubq_u8(vshlq_n_u8(fv0, 3), fv0);
    return vaddq_u8(vshlq_n_u8(c0, 2), fv0_x7);
}

FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
uint8x16_t decode_fq5_fine_od(uint8x16_t u012, uint8x16_t c1) {
    const uint8_t*  ta = kFq5OdATblIdx;
    const uint8_t*  tb = kFq5OdBTblIdx;
    const int32_t*  sa = kFine3OddShrA;
    const int32_t*  sb = kFine3OddShrB;
    const uint32_t* ma = kFine3OddMaskA;
    const uint32_t* mb = kFine3OddMaskB;
    asm("" : "+r"(ta), "+r"(tb), "+r"(sa), "+r"(sb), "+r"(ma), "+r"(mb));
    const uint32x4_t od_a_in = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(ta)));
    const uint32x4_t pa      = vandq_u32(vshlq_u32(od_a_in, vld1q_s32(sa)), vld1q_u32(ma));
    const uint32x4_t od_b_in = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(tb)));
    const uint32x4_t pb      = vandq_u32(vshlq_u32(od_b_in, vld1q_s32(sb)), vld1q_u32(mb));
    const uint8x16_t fv1     = vreinterpretq_u8_u32(vorrq_u32(pa, pb));
    const uint8x16_t fv1_x7  = vsubq_u8(vshlq_n_u8(fv1, 3), fv1);
    return vaddq_u8(vshlq_n_u8(c1, 2), fv1_x7);
}

template <typename Dec>
constexpr bool kNeedsTailGuard =
    std::is_same_v<Dec, fitq2::DecFq0p75>;

template <typename Dec, bool CheckLast, typename PairFn>
FITQ2_ALWAYS_INLINE FITQ2_TARGET_I8MM
void decode_tile_pairs_neon(const uint32_t*& tw, uint32x4_t vk0, uint32x4_t vk1, uint8x16_t v0f, PairFn&& fn) {
    if constexpr (std::is_same_v<Dec, fitq2::DecFq0p5>) {
        (void)CheckLast;
        (void)vk1;
        (void)v0f;
        const uint8x16_t tile1 = vld1q_u8(reinterpret_cast<const uint8_t*>(tw));
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            const uint32x4_t vx = vreinterpretq_u32_u8(vqtbl1q_u8(tile1, vld1q_u8(kFq0p5Tbl.v[G])));
            const uint32x4_t S  = vmulq_u32(vx, vk0);
            uint8x16_t r0, r1, r2, r3;
            unpack_trellis_v16_4rows(S, r0, r1, r2, r3);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq0p75>) {
        (void)vk1;
        (void)v0f;
        const uint8_t* safe_tp = reinterpret_cast<const uint8_t*>(tw);
        alignas(16) uint8_t last32[32];
        if constexpr (CheckLast) {
            std::memcpy(last32, safe_tp, 24);
            std::memset(last32 + 24, 0, 8);
            safe_tp = last32;
        }
        const uint8x16x2_t tile2 = vld1q_u8_x2(safe_tp);
        const uint32x4_t v55 = vdupq_n_u32(0x55555555u);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            const uint32x4_t hi  = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(kFq0p75Tbls.hi.v[G])));
            const uint32x4_t lo  = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(kFq0p75Tbls.lo.v[G])));
            const uint32x4_t vx  = vorrq_u32(vshlq_u32(hi, vld1q_s32(kFq0p75Tbls.shl.v[G])),
                                             vshlq_u32(lo, vld1q_s32(kFq0p75Tbls.shr.v[G])));
            const uint32x4_t A   = vmulq_u32(vx, vk0);
            const uint32x4_t S   = vsubq_u32(A, vandq_u32(vshrq_n_u32(A, 1), v55));
            uint8x16_t r0, r1, r2, r3;
            unpack_trellis_v16_4rows(S, r0, r1, r2, r3);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq1>) {
        (void)CheckLast;
        (void)vk1;
        const uint8x16x2_t tile2 = vld1q_u8_x2(reinterpret_cast<const uint8_t*>(tw));
        unroll_n<8>([&](auto RP_ic) __attribute__((always_inline)) {
            constexpr int RP = static_cast<int>(RP_ic);
            uint8x16_t r0, r1;
            decode_pair_fq1_neon<RP>(tile2, vk0, v0f, r0, r1);
            fn(std::integral_constant<int, RP>{}, r0, r1);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq1p25>) {
        (void)CheckLast;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t shl = vld1q_s32(kShl2460);
        const int32x4_t shr = vld1q_s32(kShr2460);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c2 = vld1q_u8(cp + 24);
        uint8x16_t r0, r1;
        decode_pair_trellis_v8_win_neon<0, kFq1p25Win>(vextq_u8(c2, c0, 8), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 0>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<1, kFq1p25Win>(c0, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 1>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<2, kFq1p25Win>(c0, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 2>{}, r0, r1);
        const uint8x16_t c1 = vld1q_u8(cp + 16);
        decode_pair_trellis_v8_win_neon<3, kFq1p25Win>(vextq_u8(c0, c1, 4), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 3>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<4, kFq1p25Win>(vextq_u8(c0, c1, 12), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 4>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<5, kFq1p25Win>(c1, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 5>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<6, kFq1p25Win>(vld1q_u8(cp + 20), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 6>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<7, kFq1p25Win>(c2, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 7>{}, r0, r1);
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq1p5>) {
        (void)CheckLast;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t shl = vld1q_s32(kShl4040);
        const int32x4_t shr = vld1q_s32(kShr4040);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c2 = vld1q_u8(cp + 32);
        uint8x16_t r0, r1;
        decode_pair_trellis_v8_win_neon<0, kFq1p5Win>(vextq_u8(c2, c0, 8), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 0>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<1, kFq1p5Win>(c0, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 1>{}, r0, r1);
        const uint8x16_t c1 = vld1q_u8(cp + 16);
        decode_pair_trellis_v8_win_neon<2, kFq1p5Win>(vextq_u8(c0, c1, 4), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 2>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<3, kFq1p5Win>(vextq_u8(c0, c1, 8), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 3>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<4, kFq1p5Win>(c1, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 4>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<5, kFq1p5Win>(vextq_u8(c1, c2, 4), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 5>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<6, kFq1p5Win>(vextq_u8(c1, c2, 12), shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 6>{}, r0, r1);
        decode_pair_trellis_v8_win_neon<7, kFq1p5Win>(c2, shl, shr, vk0, vk1, v0f, r0, r1);
        fn(std::integral_constant<int, 7>{}, r0, r1);
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq1p75>) {
        (void)CheckLast;
        (void)vk1;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t shl_ev = vld1q_s32(kShl7654);
        const int32x4_t shr_ev = vld1q_s32(kShr7654);
        const int32x4_t shl_od = vld1q_s32(kShl3210);
        const int32x4_t shr_od = vld1q_s32(kShr3210);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c3 = vld1q_u8(cp + 40);
        fn(std::integral_constant<int, 0>{},
           decode_row_fq1p75_win_neon<0>(vextq_u8(c3, c0, 4), shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<1>(c0,                  shl_od, shr_od, vk0, v0f));
        fn(std::integral_constant<int, 1>{},
           decode_row_fq1p75_win_neon<2>(c0, shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<3>(c0, shl_od, shr_od, vk0, v0f));
        const uint8x16_t c1 = vld1q_u8(cp + 16);
        fn(std::integral_constant<int, 2>{},
           decode_row_fq1p75_win_neon<4>(vextq_u8(c0, c1, 4), shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<5>(vextq_u8(c0, c1, 8), shl_od, shr_od, vk0, v0f));
        const uint8x16_t w01_12 = vextq_u8(c0, c1, 12);
        fn(std::integral_constant<int, 3>{},
           decode_row_fq1p75_win_neon<6>(w01_12, shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<7>(w01_12, shl_od, shr_od, vk0, v0f));
        const uint8x16_t c2 = vld1q_u8(cp + 32);
        fn(std::integral_constant<int, 4>{},
           decode_row_fq1p75_win_neon<8>(c1,                  shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<9>(vextq_u8(c1, c2, 4), shl_od, shr_od, vk0, v0f));
        fn(std::integral_constant<int, 5>{},
           decode_row_fq1p75_win_neon<10>(vextq_u8(c1, c2,  8), shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<11>(vextq_u8(c1, c2, 12), shl_od, shr_od, vk0, v0f));
        fn(std::integral_constant<int, 6>{},
           decode_row_fq1p75_win_neon<12>(c2,                  shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<13>(vld1q_u8(cp + 36),   shl_od, shr_od, vk0, v0f));
        fn(std::integral_constant<int, 7>{},
           decode_row_fq1p75_win_neon<14>(c3, shl_ev, shr_ev, vk0, v0f),
           decode_row_fq1p75_win_neon<15>(c3, shl_od, shr_od, vk0, v0f));
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq2>) {
        (void)CheckLast;
        uint8x16_t c_prev = vdupq_n_u8(0);
        const uint8_t* c_ptr = reinterpret_cast<const uint8_t*>(tw);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            uint32x4_t vx0, vx1;
            decode_fq2_pair01_vx(c_ptr, G, c_prev, vx0, vx1);
            const uint8x16_t r0 = decode_coarse3_from_vx<0>(vx0, vk0, vk1, v0f);
            const uint8x16_t r1 = decode_coarse3_from_vx<1>(vx1, vk0, vk1, v0f);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            uint32x4_t vx2, vx3;
            decode_fq2_pair23_vx(c_prev, vx2, vx3);
            const uint8x16_t r2 = decode_coarse3_from_vx<2>(vx2, vk0, vk1, v0f);
            const uint8x16_t r3 = decode_coarse3_from_vx<3>(vx3, vk0, vk1, v0f);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq2p5>) {
        (void)CheckLast;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t shl = vld1q_s32(kShl2460);
        const int32x4_t shr = vld1q_s32(kShr2460);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c4 = vld1q_u8(cp + 64);
        fn(std::integral_constant<int, 0>{},
           decode_row_fq2p5_neon<0>(vextq_u8(c4, c0, 12), shl, shr, vk0, vk1, v0f),
           decode_row_fq2p5_neon<1>(c0,                  shl, shr, vk0, vk1, v0f));
        fn(std::integral_constant<int, 1>{},
           decode_row_fq2p5_neon<2>(c0,                  shl, shr, vk0, vk1, v0f),
           decode_row_fq2p5_neon<3>(vld1q_u8(cp + 12),   shl, shr, vk0, vk1, v0f));
        {
            const uint8x16_t c1 = vld1q_u8(cp + 16);
            fn(std::integral_constant<int, 2>{},
               decode_row_fq2p5_neon<4>(c1, shl, shr, vk0, vk1, v0f),
               decode_row_fq2p5_neon<5>(c1, shl, shr, vk0, vk1, v0f));
        }
        {
            const uint8x16_t c2 = vld1q_u8(cp + 32);
            fn(std::integral_constant<int, 3>{},
               decode_row_fq2p5_neon<6>(vld1q_u8(cp + 24), shl, shr, vk0, vk1, v0f),
               decode_row_fq2p5_neon<7>(c2,                shl, shr, vk0, vk1, v0f));
            const uint8x16_t w40 = vld1q_u8(cp + 40);
            fn(std::integral_constant<int, 4>{},
               decode_row_fq2p5_neon<8>(c2,  shl, shr, vk0, vk1, v0f),
               decode_row_fq2p5_neon<9>(w40, shl, shr, vk0, vk1, v0f));
            fn(std::integral_constant<int, 5>{},
               decode_row_fq2p5_neon<10>(w40,              shl, shr, vk0, vk1, v0f),
               decode_row_fq2p5_neon<11>(vld1q_u8(cp + 48),shl, shr, vk0, vk1, v0f));
        }
        {
            const uint8x16_t w56 = vld1q_u8(cp + 56);
            fn(std::integral_constant<int, 6>{},
               decode_row_fq2p5_neon<12>(w56, shl, shr, vk0, vk1, v0f),
               decode_row_fq2p5_neon<13>(w56, shl, shr, vk0, vk1, v0f));
        }
        fn(std::integral_constant<int, 7>{},
           decode_row_fq2p5_neon<14>(c4,                 shl, shr, vk0, vk1, v0f),
           decode_row_fq2p5_neon<15>(vextq_u8(c4, c0, 8),shl, shr, vk0, vk1, v0f));
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq3>) {
        (void)CheckLast;
        (void)vk1;
        uint8x16_t c_prev = vdupq_n_u8(0);
        const uint8_t* c_ptr = reinterpret_cast<const uint8_t*>(tw);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            const int32x4_t  v_shr0 = vld1q_s32(kFq3FineShr0);
            const int32x4_t  v_shr1 = vld1q_s32(kFq3FineShr1);
            const uint8x16_t v08    = vdupq_n_u8(0x08u);
            const uint32x4_t vf_vec = vld1q_u32(tw + 16 + 4 * (G >> 1));
            uint32x4_t vx0, vx1;
            decode_fq2_pair01_vx(c_ptr, G, c_prev, vx0, vx1);
            uint8x16_t f0, f1;
            decode_fine1_pair_lane_x8<(2 * (G & 1) + 0)>(vf_vec, v_shr0, v_shr1, v08, f0, f1);
            const uint8x16_t r0 = vaddq_u8(decode_coarse2_from_vx(vx0, vk0, v0f), f0);
            const uint8x16_t r1 = vaddq_u8(decode_coarse2_from_vx(vx1, vk0, v0f), f1);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            uint32x4_t vx2, vx3;
            decode_fq2_pair23_vx(c_prev, vx2, vx3);
            uint8x16_t f2, f3;
            decode_fine1_pair_lane_x8<(2 * (G & 1) + 1)>(vf_vec, v_shr0, v_shr1, v08, f2, f3);
            const uint8x16_t r2 = vaddq_u8(decode_coarse2_from_vx(vx2, vk0, v0f), f2);
            const uint8x16_t r3 = vaddq_u8(decode_coarse2_from_vx(vx3, vk0, v0f), f3);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq3p5>) {
        (void)CheckLast;
        (void)vk1;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t  v_fq5p5_shr = vld1q_s32(kFq5p5Shr);
        const uint32x4_t v00ffffff   = vdupq_n_u32(0x00FFFFFFu);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c2 = vld1q_u8(cp + 32);
        auto dec_c2 = [&](int f_row, uint8x16_t win) __attribute__((always_inline)) {
            const uint32x4_t u  = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(kFq3p5Win.v[f_row])));
            const uint32x4_t vx = vandq_u32(vshlq_u32(u, v_fq5p5_shr), v00ffffff);
            return decode_coarse2_from_vx(vx, vk0, v0f);
        };
        uint8x16_t fv[4];
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 12)), fv);
        fn(std::integral_constant<int, 0>{}, vaddq_u8(dec_c2(0, vextq_u8(c2, c0, 4)), fv[0]), vaddq_u8(dec_c2(1, c0), fv[1]));
        fn(std::integral_constant<int, 1>{}, vaddq_u8(dec_c2(2, c0), fv[2]),                    vaddq_u8(dec_c2(3, c0), fv[3]));
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 16)), fv);
        fn(std::integral_constant<int, 2>{}, vaddq_u8(dec_c2(4, c0), fv[0]),                    vaddq_u8(dec_c2(5, vld1q_u8(cp + 4)), fv[1]));
        fn(std::integral_constant<int, 3>{}, vaddq_u8(dec_c2(6, vld1q_u8(cp + 8)), fv[2]),      vaddq_u8(dec_c2(7, vld1q_u8(cp + 12)), fv[3]));
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 20)), fv);
        fn(std::integral_constant<int, 4>{}, vaddq_u8(dec_c2(8, vld1q_u8(cp + 12)), fv[0]),     vaddq_u8(dec_c2(9, vld1q_u8(cp + 16)), fv[1]));
        fn(std::integral_constant<int, 5>{}, vaddq_u8(dec_c2(10, vld1q_u8(cp + 20)), fv[2]),    vaddq_u8(dec_c2(11, vld1q_u8(cp + 24)), fv[3]));
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 24)), fv);
        fn(std::integral_constant<int, 6>{}, vaddq_u8(dec_c2(12, vld1q_u8(cp + 24)), fv[0]),    vaddq_u8(dec_c2(13, vld1q_u8(cp + 28)), fv[1]));
        fn(std::integral_constant<int, 7>{}, vaddq_u8(dec_c2(14, c2), fv[2]),                    vaddq_u8(dec_c2(15, vextq_u8(c2, c0, 4)), fv[3]));
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq4>) {
        (void)CheckLast;
        uint8x16_t c_prev = vdupq_n_u8(0);
        const uint8_t* c_ptr = reinterpret_cast<const uint8_t*>(tw);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            const uint8_t* wf_p = reinterpret_cast<const uint8_t*>(tw + 16 + 4 * G);
            uint32x4_t vx0, vx1;
            decode_fq2_pair01_vx(c_ptr, G, c_prev, vx0, vx1);
            uint8x16_t fv0, fv1;
            decode_fine2_pair01_x4(vld1q_u8(wf_p), fv0, fv1);
            const uint8x16_t r0 = vaddq_u8(decode_coarse3_from_vx<0>(vx0, vk0, vk1, v0f), fv0);
            const uint8x16_t r1 = vaddq_u8(decode_coarse3_from_vx<1>(vx1, vk0, vk1, v0f), fv1);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            uint32x4_t vx2, vx3;
            decode_fq2_pair23_vx(c_prev, vx2, vx3);
            uint8x16_t fv2, fv3;
            decode_fine2_pair23_x4(vld1q_u8(wf_p), fv2, fv3);
            const uint8x16_t r2 = vaddq_u8(decode_coarse3_from_vx<2>(vx2, vk0, vk1, v0f), fv2);
            const uint8x16_t r3 = vaddq_u8(decode_coarse3_from_vx<3>(vx3, vk0, vk1, v0f), fv3);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq4p5>) {
        (void)CheckLast;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t shl = vld1q_s32(kShl2460);
        const int32x4_t shr = vld1q_s32(kShr2460);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c4 = vld1q_u8(cp + 64);
        uint8x16_t fv[4];
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 20)), fv);
        fn(std::integral_constant<int, 0>{},
           vaddq_u8(decode_row_fq2p5_neon<0>(vextq_u8(c4, c0, 12), shl, shr, vk0, vk1, v0f), fv[0]),
           vaddq_u8(decode_row_fq2p5_neon<1>(c0,                  shl, shr, vk0, vk1, v0f), fv[1]));
        fn(std::integral_constant<int, 1>{},
           vaddq_u8(decode_row_fq2p5_neon<2>(c0,                  shl, shr, vk0, vk1, v0f), fv[2]),
           vaddq_u8(decode_row_fq2p5_neon<3>(vld1q_u8(cp + 12),   shl, shr, vk0, vk1, v0f), fv[3]));
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 24)), fv);
        fn(std::integral_constant<int, 2>{},
           vaddq_u8(decode_row_fq2p5_neon<4>(vld1q_u8(cp + 16),   shl, shr, vk0, vk1, v0f), fv[0]),
           vaddq_u8(decode_row_fq2p5_neon<5>(vld1q_u8(cp + 16),   shl, shr, vk0, vk1, v0f), fv[1]));
        {
            const uint8x16_t c2 = vld1q_u8(cp + 32);
            fn(std::integral_constant<int, 3>{},
               vaddq_u8(decode_row_fq2p5_neon<6>(vld1q_u8(cp + 24), shl, shr, vk0, vk1, v0f), fv[2]),
               vaddq_u8(decode_row_fq2p5_neon<7>(c2,                shl, shr, vk0, vk1, v0f), fv[3]));
            decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 28)), fv);
            const uint8x16_t w40 = vld1q_u8(cp + 40);
            fn(std::integral_constant<int, 4>{},
               vaddq_u8(decode_row_fq2p5_neon<8>(c2,  shl, shr, vk0, vk1, v0f), fv[0]),
               vaddq_u8(decode_row_fq2p5_neon<9>(w40, shl, shr, vk0, vk1, v0f), fv[1]));
            fn(std::integral_constant<int, 5>{},
               vaddq_u8(decode_row_fq2p5_neon<10>(w40,               shl, shr, vk0, vk1, v0f), fv[2]),
               vaddq_u8(decode_row_fq2p5_neon<11>(vld1q_u8(cp + 48), shl, shr, vk0, vk1, v0f), fv[3]));
        }
        decode_fine2_quad_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 32)), fv);
        {
            const uint8x16_t w56 = vld1q_u8(cp + 56);
            fn(std::integral_constant<int, 6>{},
               vaddq_u8(decode_row_fq2p5_neon<12>(w56, shl, shr, vk0, vk1, v0f), fv[0]),
               vaddq_u8(decode_row_fq2p5_neon<13>(w56, shl, shr, vk0, vk1, v0f), fv[1]));
        }
        fn(std::integral_constant<int, 7>{},
           vaddq_u8(decode_row_fq2p5_neon<14>(c4,                  shl, shr, vk0, vk1, v0f), fv[2]),
           vaddq_u8(decode_row_fq2p5_neon<15>(vextq_u8(c4, c0, 8), shl, shr, vk0, vk1, v0f), fv[3]));
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq5>) {
        (void)CheckLast;
        const uint8_t* fp = reinterpret_cast<const uint8_t*>(tw + 16);
        uint8x16_t c_prev = vdupq_n_u8(0);
        const uint8_t* c_ptr = reinterpret_cast<const uint8_t*>(tw);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            uint32x4_t vx0, vx1;
            decode_fq2_pair01_vx(c_ptr, G, c_prev, vx0, vx1);
            const uint8x16_t u_even = vld1q_u8(fp + 12 * (2 * G));
            const uint8x16_t r0 = decode_fq5_fine_ev(u_even, decode_coarse3_from_vx<0>(vx0, vk0, vk1, v0f));
            const uint8x16_t r1 = decode_fq5_fine_od(u_even, decode_coarse3_from_vx<1>(vx1, vk0, vk1, v0f));
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);
            uint32x4_t vx2, vx3;
            decode_fq2_pair23_vx(c_prev, vx2, vx3);
            const uint8x16_t u_odd = (G == 3)
                ? ([&]() __attribute__((always_inline)) { const uint8x16_t t = vld1q_u8(fp + 80); return vextq_u8(t, t, 4); })()
                : vld1q_u8(fp + 12 * (2 * G + 1));
            const uint8x16_t r2 = decode_fq5_fine_ev(u_odd, decode_coarse3_from_vx<2>(vx2, vk0, vk1, v0f));
            const uint8x16_t r3 = decode_fq5_fine_od(u_odd, decode_coarse3_from_vx<3>(vx3, vk0, vk1, v0f));
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq5p5>) {
        (void)CheckLast;
        const uint8_t* cp = reinterpret_cast<const uint8_t*>(tw);
        const int32x4_t  v_fq5p5_shr = vld1q_s32(kFq5p5Shr);
        const uint32x4_t v00ffffff   = vdupq_n_u32(0x00FFFFFFu);
        const uint8x16_t c0 = vld1q_u8(cp +  0);
        const uint8x16_t c2 = vld1q_u8(cp + 32);
        auto get_win = [&](auto F_ic) __attribute__((always_inline)) -> uint8x16_t {
            constexpr int F = static_cast<int>(F_ic);
            if constexpr (F == 0 || F == 15) return vextq_u8(c2, c0, 4);
            else if constexpr (F >= 1 && F <= 4) return c0;
            else if constexpr (F == 14) return c2;
            else return vld1q_u8(cp + kFq3p5WinBase[F]);
        };
        unroll_n<8>([&](auto RP_ic) __attribute__((always_inline)) {
            constexpr int RP = static_cast<int>(RP_ic);
            const uint8x16_t ca  = decode_row_fq5p5_coarse_win_neon<2 * RP + 0>(get_win(std::integral_constant<int, 2 * RP + 0>{}), v_fq5p5_shr, v00ffffff, vk0, vk1, v0f);
            const uint8x16_t cb  = decode_row_fq5p5_coarse_win_neon<2 * RP + 1>(get_win(std::integral_constant<int, 2 * RP + 1>{}), v_fq5p5_shr, v00ffffff, vk0, vk1, v0f);
            const uint8x16_t c30 = vaddq_u8(ca, vshlq_n_u8(ca, 1));
            const uint8x16_t c31 = vaddq_u8(cb, vshlq_n_u8(cb, 1));
            uint8x16_t fv0_x4, fv1_x4;
            decode_fine4_pair_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 12 + 4 * RP)), fv0_x4, fv1_x4);
            fn(std::integral_constant<int, RP>{}, vaddq_u8(c30, fv0_x4), vaddq_u8(c31, fv1_x4));
        });
    } else if constexpr (std::is_same_v<Dec, fitq2::DecFq6>) {
        (void)CheckLast;
        uint8x16_t c_prev = vdupq_n_u8(0);
        const uint8_t* c_ptr = reinterpret_cast<const uint8_t*>(tw);
        unroll_n<4>([&](auto G_ic) __attribute__((always_inline)) {
            constexpr int G = static_cast<int>(G_ic);
            uint32x4_t vx0, vx1;
            decode_fq2_pair01_vx(c_ptr, G, c_prev, vx0, vx1);
            const uint8x16_t c0 = decode_coarse4_from_vx(vx0, vk0, vk1, v0f);
            const uint8x16_t c1 = decode_coarse4_from_vx(vx1, vk0, vk1, v0f);
            uint8x16_t fv0_x4, fv1_x4;
            decode_fine4_pair_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 16 + 4 * (2 * G + 0))), fv0_x4, fv1_x4);
            const uint8x16_t r0 = vaddq_u8(vaddq_u8(c0, vshlq_n_u8(c0, 1)), fv0_x4);
            const uint8x16_t r1 = vaddq_u8(vaddq_u8(c1, vshlq_n_u8(c1, 1)), fv1_x4);
            fn(std::integral_constant<int, 2 * G + 0>{}, r0, r1);

            uint32x4_t vx2, vx3;
            decode_fq2_pair23_vx(c_prev, vx2, vx3);
            const uint8x16_t c2 = decode_coarse4_from_vx(vx2, vk0, vk1, v0f);
            const uint8x16_t c3 = decode_coarse4_from_vx(vx3, vk0, vk1, v0f);
            uint8x16_t fv2_x4, fv3_x4;
            decode_fine4_pair_x4(vld1q_u8(reinterpret_cast<const uint8_t*>(tw + 16 + 4 * (2 * G + 1))), fv2_x4, fv3_x4);
            const uint8x16_t r2 = vaddq_u8(vaddq_u8(c2, vshlq_n_u8(c2, 1)), fv2_x4);
            const uint8x16_t r3 = vaddq_u8(vaddq_u8(c3, vshlq_n_u8(c3, 1)), fv3_x4);
            fn(std::integral_constant<int, 2 * G + 1>{}, r2, r3);
        });
    } else {
        (void)CheckLast;
        unroll_n<8>([&](auto RP_ic) __attribute__((always_inline)) {
            constexpr int RP = static_cast<int>(RP_ic);
            uint32_t q0_w[4], q1_w[4];
            Dec::template decode_row_const<2 * RP + 0>(tw, q0_w);
            Dec::template decode_row_const<2 * RP + 1>(tw, q1_w);
            const uint8x16_t r0 = vreinterpretq_u8_u32(vld1q_u32(q0_w));
            const uint8x16_t r1 = vreinterpretq_u8_u32(vld1q_u32(q1_w));
            fn(std::integral_constant<int, RP>{}, r0, r1);
        });
    }
}

template <typename Dec>
FITQ2_ALWAYS_INLINE void prefetch_fitq2_tile(const uint32_t* tw, int kt, int kt_total, int W) {
    if (kt + 2 < kt_total) {
        const char* pf = reinterpret_cast<const char*>(tw + 2 * W);
        __builtin_prefetch(pf, 0, 3);
        if constexpr (Dec::WORDS * 4 > 64)  __builtin_prefetch(pf + 64,  0, 3);
        if constexpr (Dec::WORDS * 4 > 128) __builtin_prefetch(pf + 128, 0, 3);
        if constexpr (Dec::WORDS * 4 > 192) __builtin_prefetch(pf + 192, 0, 3);
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_NOINLINE FITQ2_TARGET_I8MM
void kernel_usdot_m1_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int nt_total = N / 16;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;
    const float half_unit = 0.5f * mat.unit;

    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const int8_t* a_ptr = a8.q8_linear.data();

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);
        alignas(16) float   facc_s[16];
        alignas(16) int32_t raw_s[16];
        if constexpr (RawMacOnly) {
            fitq2_zero_bytes(raw_s, sizeof(raw_s));
        } else {
            fitq2_zero_bytes(facc_s, sizeof(facc_s));
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            int32x4_t acc[16];
            for (int r = 0; r < 16; ++r) acc[r] = vdupq_n_s32(0);
            const int kt_base = kb * tiles_per_blk;

            auto accum_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                constexpr bool kCheckLast = decltype(check_last_ic)::value;
                const int kt = kt_base + sub;
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                prefetch_fitq2_tile<Dec>(tw, kt, kt_total, W);
                const int8x16_t vx0 = vld1q_s8(a_ptr + kt * 16);
                decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                    constexpr int RP = static_cast<int>(RP_ic);
                    acc[2 * RP + 0] = vusdotq_s32(acc[2 * RP + 0], r0, vx0);
                    acc[2 * RP + 1] = vusdotq_s32(acc[2 * RP + 1], r1, vx0);
                });
            };

            if constexpr (kNeedsTailGuard<Dec>) {
                const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                for (int sub = 0; sub < hot_subs; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
                if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                    accum_sub(tiles_per_blk - 1, std::true_type{});
                }
            } else {
                (void)is_last_nt;
                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
            }

            int32x4_t sum_v[4];
            for (int g = 0; g < 4; ++g) {
                const int32x4_t p01 = vpaddq_s32(acc[4 * g + 0], acc[4 * g + 1]);
                const int32x4_t p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                sum_v[g] = vpaddq_s32(p01, p23);
            }

            if constexpr (RawMacOnly) {
                for (int g = 0; g < 4; ++g) {
                    vst1q_s32(raw_s + 4 * g, vaddq_s32(vld1q_s32(raw_s + 4 * g), sum_v[g]));
                }
            } else {
                const int32_t sa0 = a8.sum_a[kb];
                const float   sx0 = a8.sx[kb];
                const int32x4_t vbias = vdupq_n_s32(c2 * sa0);
                const float32x4_t vsx = vdupq_n_f32(sx0);
                for (int g = 0; g < 4; ++g) {
                    const int32x4_t vdiff = vsubq_s32(vshlq_n_s32(sum_v[g], 1), vbias);
                    vst1q_f32(facc_s + 4 * g, vfmaq_f32(vld1q_f32(facc_s + 4 * g), vcvtq_f32_s32(vdiff), vsx));
                }
            }
        }

        if constexpr (RawMacOnly) {
            int32_t* out_raw = dst_raw_s32 + nt * 16;
            for (int g = 0; g < 4; ++g) {
                vst1q_s32(out_raw + 4 * g, vld1q_s32(raw_s + 4 * g));
            }
        } else {
            const float32x4_t vhu = vdupq_n_f32(half_unit);
            float* out_row = dst_f32 + nt * 16;
            const float* srow_ptr = mat.srow_f32 + nt * 16;
            for (int g = 0; g < 4; ++g) {
                const float32x4_t vsr = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4 * g));
                vst1q_f32(out_row + 4 * g, vmulq_f32(vld1q_f32(facc_s + 4 * g), vsr));
            }
        }
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_TARGET_I8MM
void kernel_usdot_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    if (M == 1) {
        kernel_usdot_m1_arm_i8mm<Dec, RawMacOnly>(mat, a8, dst_f32, dst_raw_s32, nt_begin, nt_end);
        return;
    }

    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int nt_total = N / 16;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;

    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);

        for (int m0 = 0; m0 < M; m0 += 3) {
            const int m_cnt = std::min(3, M - m0);
            float facc[3][16];
            int32_t raw_tot[3][16];
            fitq2_zero_bytes(facc, sizeof(facc));
            fitq2_zero_bytes(raw_tot, sizeof(raw_tot));

            for (int kb = 0; kb < n_blk; ++kb) {
                int32x4_t vacc0[16], vacc1[16], vacc2[16];
                for (int f = 0; f < 16; ++f) {
                    vacc0[f] = vdupq_n_s32(0);
                    vacc1[f] = vdupq_n_s32(0);
                    vacc2[f] = vdupq_n_s32(0);
                }

                const int kt_base = kb * tiles_per_blk;
                auto accum_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                    constexpr bool kCheckLast = decltype(check_last_ic)::value;
                    const int kt = kt_base + sub;
                    const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                    const int8x16_t vx0 = vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 0) * K + kt * 16);
                    const int8x16_t vx1 = (m_cnt >= 2) ? vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 1) * K + kt * 16) : vdupq_n_s8(0);
                    const int8x16_t vx2 = (m_cnt >= 3) ? vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 2) * K + kt * 16) : vdupq_n_s8(0);

                    decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                        constexpr int RP = static_cast<int>(RP_ic);
                        vacc0[2 * RP + 0] = vusdotq_s32(vacc0[2 * RP + 0], r0, vx0);
                        vacc0[2 * RP + 1] = vusdotq_s32(vacc0[2 * RP + 1], r1, vx0);
                        if (m_cnt >= 2) {
                            vacc1[2 * RP + 0] = vusdotq_s32(vacc1[2 * RP + 0], r0, vx1);
                            vacc1[2 * RP + 1] = vusdotq_s32(vacc1[2 * RP + 1], r1, vx1);
                        }
                        if (m_cnt >= 3) {
                            vacc2[2 * RP + 0] = vusdotq_s32(vacc2[2 * RP + 0], r0, vx2);
                            vacc2[2 * RP + 1] = vusdotq_s32(vacc2[2 * RP + 1], r1, vx2);
                        }
                    });
                };

                if constexpr (kNeedsTailGuard<Dec>) {
                    const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                    for (int sub = 0; sub < hot_subs; ++sub) {
                        accum_sub(sub, std::false_type{});
                    }
                    if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                        accum_sub(tiles_per_blk - 1, std::true_type{});
                    }
                } else {
                    (void)is_last_nt;
                    for (int sub = 0; sub < tiles_per_blk; ++sub) {
                        accum_sub(sub, std::false_type{});
                    }
                }

                for (int f = 0; f < 16; ++f) {
                    const int32_t s0 = vaddvq_s32(vacc0[f]);
                    if constexpr (RawMacOnly) {
                        raw_tot[0][f] += s0;
                        if (m_cnt >= 2) raw_tot[1][f] += vaddvq_s32(vacc1[f]);
                        if (m_cnt >= 3) raw_tot[2][f] += vaddvq_s32(vacc2[f]);
                    } else {
                        const int32_t sa0 = a8.sum_a[static_cast<size_t>(m0 + 0) * n_blk + kb];
                        const float sx0   = a8.sx[static_cast<size_t>(m0 + 0) * n_blk + kb];
                        facc[0][f] += static_cast<float>(2 * s0 - c2 * sa0) * sx0;
                        if (m_cnt >= 2) {
                            const int32_t s1  = vaddvq_s32(vacc1[f]);
                            const int32_t sa1 = a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb];
                            const float sx1   = a8.sx[static_cast<size_t>(m0 + 1) * n_blk + kb];
                            facc[1][f] += static_cast<float>(2 * s1 - c2 * sa1) * sx1;
                        }
                        if (m_cnt >= 3) {
                            const int32_t s2  = vaddvq_s32(vacc2[f]);
                            const int32_t sa2 = a8.sum_a[static_cast<size_t>(m0 + 2) * n_blk + kb];
                            const float sx2   = a8.sx[static_cast<size_t>(m0 + 2) * n_blk + kb];
                            facc[2][f] += static_cast<float>(2 * s2 - c2 * sa2) * sx2;
                        }
                    }
                }
            }

            for (int mi = 0; mi < m_cnt; ++mi) {
                const int m = m0 + mi;
                if constexpr (RawMacOnly) {
                    fitq2_copy_bytes(dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16, raw_tot[mi], 16 * sizeof(int32_t));
                } else {
                    float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                    const float half_unit = 0.5f * mat.unit;
                    for (int f = 0; f < 16; ++f) {
                        out_row[f] = facc[mi][f] * (half_unit * mat.srow_f32[nt * 16 + f]);
                    }
                }
            }
        }
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_NOINLINE FITQ2_TARGET_I8MM
void kernel_usmmla_m2_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;
    const size_t blk_stride = static_cast<size_t>(a8.a8_block) * 2u;

    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const int nt_total = N / 16;

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);

        alignas(16) float   facc_a[16];
        alignas(16) float   facc_b[16];
        alignas(16) int32_t raw_a[16];
        alignas(16) int32_t raw_b[16];
        if constexpr (RawMacOnly) {
            fitq2_zero_bytes(raw_a, sizeof(raw_a));
            fitq2_zero_bytes(raw_b, sizeof(raw_b));
        } else {
            fitq2_zero_bytes(facc_a, sizeof(facc_a));
            fitq2_zero_bytes(facc_b, sizeof(facc_b));
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            int32x4_t acc0[8];
            for (int rp = 0; rp < 8; ++rp) acc0[rp] = vdupq_n_s32(0);

            const int kt_base = kb * tiles_per_blk;
            const int8_t* act0 = a8.q8_mm2x8.data() + static_cast<size_t>(kb) * blk_stride;

            auto accum_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                constexpr bool kCheckLast = decltype(check_last_ic)::value;
                const int kt = kt_base + sub;
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                prefetch_fitq2_tile<Dec>(tw, kt, kt_total, W);
                const int8x16_t vb0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                const int8x16_t vb0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                    constexpr int RP = static_cast<int>(RP_ic);
                    const uint64x2_t vq0   = vreinterpretq_u64_u8(r0);
                    const uint64x2_t vq1   = vreinterpretq_u64_u8(r1);
                    const uint8x16_t va_h0 = vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1));
                    const uint8x16_t va_h1 = vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1));
                    acc0[RP] = vusmmlaq_s32(acc0[RP], va_h0, vb0_h0);
                    acc0[RP] = vusmmlaq_s32(acc0[RP], va_h1, vb0_h1);
                });
            };

            if constexpr (kNeedsTailGuard<Dec>) {
                const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                for (int sub = 0; sub < hot_subs; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
                if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                    accum_sub(tiles_per_blk - 1, std::true_type{});
                }
            } else {
                (void)is_last_nt;
                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
            }

            if constexpr (RawMacOnly) {
                for (int q = 0; q < 4; ++q) {
                    vst1q_s32(raw_a + 4 * q, vaddq_s32(vld1q_s32(raw_a + 4 * q), vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1])));
                    vst1q_s32(raw_b + 4 * q, vaddq_s32(vld1q_s32(raw_b + 4 * q), vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1])));
                }
            } else {
                const int32x4_t vbias_a = vdupq_n_s32(c2 * a8.sum_a[kb]);
                const float32x4_t vsx_a = vdupq_n_f32(a8.sx[kb]);
                const int32x4_t vbias_b = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(n_blk) + kb]);
                const float32x4_t vsx_b = vdupq_n_f32(a8.sx[static_cast<size_t>(n_blk) + kb]);
                for (int q = 0; q < 4; ++q) {
                    const int32x4_t va = vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t vb = vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t diff_a = vsubq_s32(vshlq_n_s32(va, 1), vbias_a);
                    const int32x4_t diff_b = vsubq_s32(vshlq_n_s32(vb, 1), vbias_b);
                    vst1q_f32(facc_a + 4 * q, vfmaq_f32(vld1q_f32(facc_a + 4 * q), vcvtq_f32_s32(diff_a), vsx_a));
                    vst1q_f32(facc_b + 4 * q, vfmaq_f32(vld1q_f32(facc_b + 4 * q), vcvtq_f32_s32(diff_b), vsx_b));
                }
            }
        }

        if constexpr (RawMacOnly) {
            int32_t* out_a = dst_raw_s32 + nt * 16;
            int32_t* out_b = dst_raw_s32 + static_cast<size_t>(N) + nt * 16;
            for (int q = 0; q < 4; ++q) {
                vst1q_s32(out_a + 4 * q, vld1q_s32(raw_a + 4 * q));
                vst1q_s32(out_b + 4 * q, vld1q_s32(raw_b + 4 * q));
            }
        } else {
            const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);
            const float* srow_ptr = mat.srow_f32 + nt * 16;
            float* out_a = dst_f32 + nt * 16;
            float* out_b = dst_f32 + static_cast<size_t>(N) + nt * 16;
            for (int q = 0; q < 4; ++q) {
                const float32x4_t vsr = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4 * q));
                vst1q_f32(out_a + 4 * q, vmulq_f32(vld1q_f32(facc_a + 4 * q), vsr));
                vst1q_f32(out_b + 4 * q, vmulq_f32(vld1q_f32(facc_b + 4 * q), vsr));
            }
        }
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_NOINLINE FITQ2_TARGET_I8MM
void kernel_usmmla_m4_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    const bool has_m3 = (M == 4);
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;
    const size_t mp_stride = static_cast<size_t>(K) * 2u;
    const size_t blk_stride = static_cast<size_t>(a8.a8_block) * 2u;

    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);
    const int nt_total = N / 16;

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);

        alignas(16) float facc[4][16];
        alignas(16) int32_t raw_tot[4][16];
        if constexpr (RawMacOnly) {
            fitq2_zero_bytes(raw_tot, sizeof(raw_tot));
        } else {
            fitq2_zero_bytes(facc, sizeof(facc));
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            int32x4_t acc0[8], acc1[8];
            for (int rp = 0; rp < 8; ++rp) {
                acc0[rp] = vdupq_n_s32(0);
                acc1[rp] = vdupq_n_s32(0);
            }

            const int kt_base = kb * tiles_per_blk;
            const int8_t* act0 = a8.q8_mm2x8.data() + static_cast<size_t>(kb) * blk_stride;
            const int8_t* act1 = a8.q8_mm2x8.data() + mp_stride + static_cast<size_t>(kb) * blk_stride;

            auto accum_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                constexpr bool kCheckLast = decltype(check_last_ic)::value;
                const int kt = kt_base + sub;
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                prefetch_fitq2_tile<Dec>(tw, kt, kt_total, W);
                const int8x16_t vb0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                const int8x16_t vb0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                const int8x16_t vb1_h0 = vld1q_s8(act1 + (2 * sub + 0) * 16);
                const int8x16_t vb1_h1 = vld1q_s8(act1 + (2 * sub + 1) * 16);
                decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                    constexpr int RP = static_cast<int>(RP_ic);
                    const uint64x2_t vq0   = vreinterpretq_u64_u8(r0);
                    const uint64x2_t vq1   = vreinterpretq_u64_u8(r1);
                    const uint8x16_t va_h0 = vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1));
                    const uint8x16_t va_h1 = vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1));
                    acc0[RP] = vusmmlaq_s32(acc0[RP], va_h0, vb0_h0);
                    acc0[RP] = vusmmlaq_s32(acc0[RP], va_h1, vb0_h1);
                    acc1[RP] = vusmmlaq_s32(acc1[RP], va_h0, vb1_h0);
                    acc1[RP] = vusmmlaq_s32(acc1[RP], va_h1, vb1_h1);
                });
            };

            if constexpr (kNeedsTailGuard<Dec>) {
                const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                for (int sub = 0; sub < hot_subs; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
                if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                    accum_sub(tiles_per_blk - 1, std::true_type{});
                }
            } else {
                (void)is_last_nt;
                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    accum_sub(sub, std::false_type{});
                }
            }

            if constexpr (RawMacOnly) {
                for (int q = 0; q < 4; ++q) {
                    vst1q_s32(raw_tot[0] + 4 * q, vaddq_s32(vld1q_s32(raw_tot[0] + 4 * q), vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1])));
                    vst1q_s32(raw_tot[1] + 4 * q, vaddq_s32(vld1q_s32(raw_tot[1] + 4 * q), vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1])));
                    vst1q_s32(raw_tot[2] + 4 * q, vaddq_s32(vld1q_s32(raw_tot[2] + 4 * q), vuzp1q_s32(acc1[2 * q + 0], acc1[2 * q + 1])));
                    if (has_m3) {
                        vst1q_s32(raw_tot[3] + 4 * q, vaddq_s32(vld1q_s32(raw_tot[3] + 4 * q), vuzp2q_s32(acc1[2 * q + 0], acc1[2 * q + 1])));
                    }
                }
            } else {
                const int32x4_t vb0 = vdupq_n_s32(c2 * a8.sum_a[0 * static_cast<size_t>(n_blk) + kb]);
                const float32x4_t sx0 = vdupq_n_f32(a8.sx[0 * static_cast<size_t>(n_blk) + kb]);
                const int32x4_t vb1 = vdupq_n_s32(c2 * a8.sum_a[1 * static_cast<size_t>(n_blk) + kb]);
                const float32x4_t sx1 = vdupq_n_f32(a8.sx[1 * static_cast<size_t>(n_blk) + kb]);
                const int32x4_t vb2 = vdupq_n_s32(c2 * a8.sum_a[2 * static_cast<size_t>(n_blk) + kb]);
                const float32x4_t sx2 = vdupq_n_f32(a8.sx[2 * static_cast<size_t>(n_blk) + kb]);
                const int32x4_t vb3 = has_m3 ? vdupq_n_s32(c2 * a8.sum_a[3 * static_cast<size_t>(n_blk) + kb]) : vdupq_n_s32(0);
                const float32x4_t sx3 = has_m3 ? vdupq_n_f32(a8.sx[3 * static_cast<size_t>(n_blk) + kb]) : vdupq_n_f32(0.0f);
                for (int q = 0; q < 4; ++q) {
                    const int32x4_t v0 = vuzp1q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t v1 = vuzp2q_s32(acc0[2 * q + 0], acc0[2 * q + 1]);
                    const int32x4_t v2 = vuzp1q_s32(acc1[2 * q + 0], acc1[2 * q + 1]);
                    vst1q_f32(facc[0] + 4 * q, vfmaq_f32(vld1q_f32(facc[0] + 4 * q), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(v0, 1), vb0)), sx0));
                    vst1q_f32(facc[1] + 4 * q, vfmaq_f32(vld1q_f32(facc[1] + 4 * q), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(v1, 1), vb1)), sx1));
                    vst1q_f32(facc[2] + 4 * q, vfmaq_f32(vld1q_f32(facc[2] + 4 * q), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(v2, 1), vb2)), sx2));
                    if (has_m3) {
                        const int32x4_t v3 = vuzp2q_s32(acc1[2 * q + 0], acc1[2 * q + 1]);
                        vst1q_f32(facc[3] + 4 * q, vfmaq_f32(vld1q_f32(facc[3] + 4 * q), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(v3, 1), vb3)), sx3));
                    }
                }
            }
        }

        if constexpr (RawMacOnly) {
            for (int m = 0; m < M; ++m) {
                int32_t* out_row = dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16;
                for (int q = 0; q < 4; ++q) {
                    vst1q_s32(out_row + 4 * q, vld1q_s32(raw_tot[m] + 4 * q));
                }
            }
        } else {
            const float* srow_ptr = mat.srow_f32 + nt * 16;
            const float32x4_t s0 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 0));
            const float32x4_t s1 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4));
            const float32x4_t s2 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 8));
            const float32x4_t s3 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 12));
            for (int m = 0; m < M; ++m) {
                float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                vst1q_f32(out_row +  0, vmulq_f32(vld1q_f32(facc[m] +  0), s0));
                vst1q_f32(out_row +  4, vmulq_f32(vld1q_f32(facc[m] +  4), s1));
                vst1q_f32(out_row +  8, vmulq_f32(vld1q_f32(facc[m] +  8), s2));
                vst1q_f32(out_row + 12, vmulq_f32(vld1q_f32(facc[m] + 12), s3));
            }
        }
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_NOINLINE FITQ2_TARGET_I8MM
void kernel_usmmla_m8_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M; // 5..8
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int m_pairs = a8.m_pairs; // 3 (M=5,6) or 4 (M=7,8)
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;
    const size_t mp_stride = static_cast<size_t>(K) * 2u;
    const size_t blk_stride = static_cast<size_t>(a8.a8_block) * 2u;

    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);
    const int nt_total = N / 16;

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);

        // Two 8-row halves (o = 0 -> rows 0..7, o = 1 -> rows 8..15) keep 16 (or 12) USMMLA
        // accumulators live in registers across tiles_per_blk, avoiding both the 2 KiB w_zipped
        // stack round-trip and per-kb dst_f32 read-modify-writes.
        for (int o = 0; o < 2; ++o) {
            alignas(16) float facc[8][8];
            alignas(16) int32_t raw_tot[8][8];
            if constexpr (RawMacOnly) {
                fitq2_zero_bytes(raw_tot, sizeof(raw_tot));
            } else {
                fitq2_zero_bytes(facc, sizeof(facc));
            }

            for (int kb = 0; kb < n_blk; ++kb) {
                int32x4_t acc[4][4];
                for (int p = 0; p < 4; ++p) {
                    for (int rpl = 0; rpl < 4; ++rpl) {
                        acc[p][rpl] = vdupq_n_s32(0);
                    }
                }

                const int kt_base = kb * tiles_per_blk;
                const int8_t* act0 = a8.q8_mm2x8.data() + 0 * mp_stride + static_cast<size_t>(kb) * blk_stride;
                const int8_t* act1 = a8.q8_mm2x8.data() + 1 * mp_stride + static_cast<size_t>(kb) * blk_stride;
                const int8_t* act2 = a8.q8_mm2x8.data() + 2 * mp_stride + static_cast<size_t>(kb) * blk_stride;
                const int8_t* act3 = (m_pairs == 4)
                    ? (a8.q8_mm2x8.data() + 3 * mp_stride + static_cast<size_t>(kb) * blk_stride)
                    : act0;

                auto accum_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                    constexpr bool kCheckLast = decltype(check_last_ic)::value;
                    const int kt = kt_base + sub;
                    const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                    if (o == 0) prefetch_fitq2_tile<Dec>(tw, kt, kt_total, W);
                    const int8x16_t vb0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                    const int8x16_t vb0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                    const int8x16_t vb1_h0 = vld1q_s8(act1 + (2 * sub + 0) * 16);
                    const int8x16_t vb1_h1 = vld1q_s8(act1 + (2 * sub + 1) * 16);
                    const int8x16_t vb2_h0 = vld1q_s8(act2 + (2 * sub + 0) * 16);
                    const int8x16_t vb2_h1 = vld1q_s8(act2 + (2 * sub + 1) * 16);
                    const int8x16_t vb3_h0 = (m_pairs == 4) ? vld1q_s8(act3 + (2 * sub + 0) * 16) : vdupq_n_s8(0);
                    const int8x16_t vb3_h1 = (m_pairs == 4) ? vld1q_s8(act3 + (2 * sub + 1) * 16) : vdupq_n_s8(0);
                    decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                        constexpr int RP = static_cast<int>(RP_ic);
                        if ((o == 0 && RP < 4) || (o == 1 && RP >= 4)) {
                            const int rpl = RP & 3;
                            const uint64x2_t vq0   = vreinterpretq_u64_u8(r0);
                            const uint64x2_t vq1   = vreinterpretq_u64_u8(r1);
                            const uint8x16_t va_h0 = vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1));
                            const uint8x16_t va_h1 = vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1));
                            acc[0][rpl] = vusmmlaq_s32(acc[0][rpl], va_h0, vb0_h0);
                            acc[0][rpl] = vusmmlaq_s32(acc[0][rpl], va_h1, vb0_h1);
                            acc[1][rpl] = vusmmlaq_s32(acc[1][rpl], va_h0, vb1_h0);
                            acc[1][rpl] = vusmmlaq_s32(acc[1][rpl], va_h1, vb1_h1);
                            acc[2][rpl] = vusmmlaq_s32(acc[2][rpl], va_h0, vb2_h0);
                            acc[2][rpl] = vusmmlaq_s32(acc[2][rpl], va_h1, vb2_h1);
                            if (m_pairs == 4) {
                                acc[3][rpl] = vusmmlaq_s32(acc[3][rpl], va_h0, vb3_h0);
                                acc[3][rpl] = vusmmlaq_s32(acc[3][rpl], va_h1, vb3_h1);
                            }
                        }
                    });
                };

                if constexpr (kNeedsTailGuard<Dec>) {
                    const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                    for (int sub = 0; sub < hot_subs; ++sub) {
                        accum_sub(sub, std::false_type{});
                    }
                    if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                        accum_sub(tiles_per_blk - 1, std::true_type{});
                    }
                } else {
                    (void)is_last_nt;
                    for (int sub = 0; sub < tiles_per_blk; ++sub) {
                        accum_sub(sub, std::false_type{});
                    }
                }

                for (int ql = 0; ql < 2; ++ql) {
                    for (int p = 0; p < m_pairs; ++p) {
                        const int ma = 2 * p + 0;
                        const int mb = 2 * p + 1;
                        const int32x4_t va = vuzp1q_s32(acc[p][2 * ql + 0], acc[p][2 * ql + 1]);
                        if constexpr (RawMacOnly) {
                            vst1q_s32(raw_tot[ma] + 4 * ql, vaddq_s32(vld1q_s32(raw_tot[ma] + 4 * ql), va));
                            if (mb < M) {
                                const int32x4_t vb = vuzp2q_s32(acc[p][2 * ql + 0], acc[p][2 * ql + 1]);
                                vst1q_s32(raw_tot[mb] + 4 * ql, vaddq_s32(vld1q_s32(raw_tot[mb] + 4 * ql), vb));
                            }
                        } else {
                            const int32x4_t vba = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(ma) * n_blk + kb]);
                            const float32x4_t sxa = vdupq_n_f32(a8.sx[static_cast<size_t>(ma) * n_blk + kb]);
                            const int32x4_t da = vsubq_s32(vshlq_n_s32(va, 1), vba);
                            vst1q_f32(facc[ma] + 4 * ql, vfmaq_f32(vld1q_f32(facc[ma] + 4 * ql), vcvtq_f32_s32(da), sxa));
                            if (mb < M) {
                                const int32x4_t vb = vuzp2q_s32(acc[p][2 * ql + 0], acc[p][2 * ql + 1]);
                                const int32x4_t vbb = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(mb) * n_blk + kb]);
                                const float32x4_t sxb = vdupq_n_f32(a8.sx[static_cast<size_t>(mb) * n_blk + kb]);
                                const int32x4_t db = vsubq_s32(vshlq_n_s32(vb, 1), vbb);
                                vst1q_f32(facc[mb] + 4 * ql, vfmaq_f32(vld1q_f32(facc[mb] + 4 * ql), vcvtq_f32_s32(db), sxb));
                            }
                        }
                    }
                }
            }

            if constexpr (RawMacOnly) {
                for (int m = 0; m < M; ++m) {
                    int32_t* out_row = dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16 + o * 8;
                    vst1q_s32(out_row + 0, vld1q_s32(raw_tot[m] + 0));
                    vst1q_s32(out_row + 4, vld1q_s32(raw_tot[m] + 4));
                }
            } else {
                const float* srow_ptr = mat.srow_f32 + nt * 16 + o * 8;
                const float32x4_t sa = vmulq_f32(vhu, vld1q_f32(srow_ptr + 0));
                const float32x4_t sb = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4));
                for (int m = 0; m < M; ++m) {
                    float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16 + o * 8;
                    vst1q_f32(out_row + 0, vmulq_f32(vld1q_f32(facc[m] + 0), sa));
                    vst1q_f32(out_row + 4, vmulq_f32(vld1q_f32(facc[m] + 4), sb));
                }
            }
        }
    }
}

template <typename Dec, bool RawMacOnly>
FITQ2_TARGET_I8MM
void kernel_usmmla_arm_i8mm(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    if (M == 2) {
        kernel_usmmla_m2_arm_i8mm<Dec, RawMacOnly>(mat, a8, dst_f32, dst_raw_s32, nt_begin, nt_end);
        return;
    }
    if (M == 3 || M == 4) {
        kernel_usmmla_m4_arm_i8mm<Dec, RawMacOnly>(mat, a8, dst_f32, dst_raw_s32, nt_begin, nt_end);
        return;
    }
    if (M >= 5 && M <= 8) {
        kernel_usmmla_m8_arm_i8mm<Dec, RawMacOnly>(mat, a8, dst_f32, dst_raw_s32, nt_begin, nt_end);
        return;
    }

    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16; // 8 tiles for 128-wide block
    const int n_blk = a8.blocks_per_row;
    const int m_pairs = a8.m_pairs;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;
    const size_t mp_stride = static_cast<size_t>(K) * 2u;
    const size_t blk_stride = static_cast<size_t>(a8.a8_block) * 2u;

    // L1D-resident unpacked 2x8 weight micro-tile buffer for up to 8 tiles (128 cols x 16 rows = 2 KiB)
    alignas(16) uint8_t w_zipped[8][8][2][16];
    const uint32x4_t vk0 = vld1q_u32(kFitqK0Mul);
    const uint32x4_t vk1 = vld1q_u32(kFitqK1Mul);
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);

    const int nt_total = N / 16;
    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;
        const bool is_last_nt = (nt + 1 == nt_total);

        // Zero output slice for this 16-row tile across all M tokens
        for (int m = 0; m < M; ++m) {
            if constexpr (RawMacOnly) {
                fitq2_zero_bytes(dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(int32_t));
            } else {
                fitq2_zero_bytes(dst_f32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(float));
            }
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            const int kt_base = kb * tiles_per_blk;

            auto unpack_sub = [&](int sub, auto check_last_ic) __attribute__((always_inline)) {
                constexpr bool kCheckLast = decltype(check_last_ic)::value;
                const int kt = kt_base + sub;
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                prefetch_fitq2_tile<Dec>(tw, kt, kt_total, W);
                decode_tile_pairs_neon<Dec, kCheckLast>(tw, vk0, vk1, v0f, [&](auto RP_ic, uint8x16_t r0, uint8x16_t r1) __attribute__((always_inline)) {
                    constexpr int RP = static_cast<int>(RP_ic);
                    const uint64x2_t vq0 = vreinterpretq_u64_u8(r0);
                    const uint64x2_t vq1 = vreinterpretq_u64_u8(r1);
                    vst1q_u8(w_zipped[sub][RP][0], vreinterpretq_u8_u64(vzip1q_u64(vq0, vq1)));
                    vst1q_u8(w_zipped[sub][RP][1], vreinterpretq_u8_u64(vzip2q_u64(vq0, vq1)));
                });
            };

            // Step 1: Pure-NEON SWAR unpack all tiles in this K-block ONCE and zip adjacent rows into 2x8 USMMLA micro-tiles!
            if constexpr (kNeedsTailGuard<Dec>) {
                const int hot_subs = (is_last_nt && kb + 1 == n_blk) ? (tiles_per_blk - 1) : tiles_per_blk;
                for (int sub = 0; sub < hot_subs; ++sub) {
                    unpack_sub(sub, std::false_type{});
                }
                if (__builtin_expect(hot_subs < tiles_per_blk, 0)) {
                    unpack_sub(tiles_per_blk - 1, std::true_type{});
                }
            } else {
                (void)is_last_nt;
                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    unpack_sub(sub, std::false_type{});
                }
            }

            // Step 2: Sweep all M token-pairs in 2-pair (4-token) x 8-row-pair (16-row) register panels (16 Q-accumulators, 0 spills)
            for (int mp0 = 0; mp0 < m_pairs; mp0 += 2) {
                const bool has_mp1 = (mp0 + 1) < m_pairs;
                int32x4_t acc0[8], acc1[8];
                for (int rp = 0; rp < 8; ++rp) {
                    acc0[rp] = vdupq_n_s32(0);
                    acc1[rp] = vdupq_n_s32(0);
                }

                const int8_t* act0 = a8.q8_mm2x8.data() + static_cast<size_t>(mp0 + 0) * mp_stride + static_cast<size_t>(kb) * blk_stride;
                const int8_t* act1 = has_mp1
                    ? (a8.q8_mm2x8.data() + static_cast<size_t>(mp0 + 1) * mp_stride + static_cast<size_t>(kb) * blk_stride)
                    : act0;

                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    const int8x16_t vb0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                    const int8x16_t vb0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                    const int8x16_t vb1_h0 = has_mp1 ? vld1q_s8(act1 + (2 * sub + 0) * 16) : vdupq_n_s8(0);
                    const int8x16_t vb1_h1 = has_mp1 ? vld1q_s8(act1 + (2 * sub + 1) * 16) : vdupq_n_s8(0);

                    for (int rp = 0; rp < 8; ++rp) {
                        const uint8x16_t va_h0 = vld1q_u8(w_zipped[sub][rp][0]);
                        const uint8x16_t va_h1 = vld1q_u8(w_zipped[sub][rp][1]);
                        acc0[rp] = vusmmlaq_s32(acc0[rp], va_h0, vb0_h0);
                        acc0[rp] = vusmmlaq_s32(acc0[rp], va_h1, vb0_h1);
                        if (has_mp1) {
                            acc1[rp] = vusmmlaq_s32(acc1[rp], va_h0, vb1_h0);
                            acc1[rp] = vusmmlaq_s32(acc1[rp], va_h1, vb1_h1);
                        }
                    }
                }

                // Commit 2x2 tiles [c00, c01, c10, c11] vectorized 4-rows-at-a-time via vuzp1q/vuzp2q
                for (int pair_i = 0; pair_i < (has_mp1 ? 2 : 1); ++pair_i) {
                    const int mp = mp0 + pair_i;
                    const int m_a = 2 * mp + 0;
                    const int m_b = 2 * mp + 1;
                    const int32x4_t* p_acc = (pair_i == 0) ? acc0 : acc1;
                    const int32x4_t vbias_a = vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m_a) * n_blk + kb]);
                    const float32x4_t vsx_a = vdupq_n_f32(a8.sx[static_cast<size_t>(m_a) * n_blk + kb]);
                    const int32x4_t vbias_b = (m_b < M) ? vdupq_n_s32(c2 * a8.sum_a[static_cast<size_t>(m_b) * n_blk + kb]) : vdupq_n_s32(0);
                    const float32x4_t vsx_b = (m_b < M) ? vdupq_n_f32(a8.sx[static_cast<size_t>(m_b) * n_blk + kb]) : vdupq_n_f32(0.0f);

                    for (int q = 0; q < 4; ++q) {
                        const int r_off = nt * 16 + 4 * q;
                        const int32x4_t va = vuzp1q_s32(p_acc[2 * q + 0], p_acc[2 * q + 1]);
                        if constexpr (RawMacOnly) {
                            int32_t* dst_a = dst_raw_s32 + static_cast<size_t>(m_a) * N + r_off;
                            vst1q_s32(dst_a, vaddq_s32(vld1q_s32(dst_a), va));
                            if (m_b < M) {
                                const int32x4_t vb = vuzp2q_s32(p_acc[2 * q + 0], p_acc[2 * q + 1]);
                                int32_t* dst_b = dst_raw_s32 + static_cast<size_t>(m_b) * N + r_off;
                                vst1q_s32(dst_b, vaddq_s32(vld1q_s32(dst_b), vb));
                            }
                        } else {
                            float* dst_a = dst_f32 + static_cast<size_t>(m_a) * N + r_off;
                            const int32x4_t diff_a = vsubq_s32(vshlq_n_s32(va, 1), vbias_a);
                            vst1q_f32(dst_a, vfmaq_f32(vld1q_f32(dst_a), vcvtq_f32_s32(diff_a), vsx_a));
                            if (m_b < M) {
                                const int32x4_t vb = vuzp2q_s32(p_acc[2 * q + 0], p_acc[2 * q + 1]);
                                float* dst_b = dst_f32 + static_cast<size_t>(m_b) * N + r_off;
                                const int32x4_t diff_b = vsubq_s32(vshlq_n_s32(vb, 1), vbias_b);
                                vst1q_f32(dst_b, vfmaq_f32(vld1q_f32(dst_b), vcvtq_f32_s32(diff_b), vsx_b));
                            }
                        }
                    }
                }
            }
        }

        if constexpr (!RawMacOnly) {
            const float32x4_t vhu = vdupq_n_f32(0.5f * mat.unit);
            const float* srow_ptr = mat.srow_f32 + nt * 16;
            const float32x4_t s0 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 0));
            const float32x4_t s1 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 4));
            const float32x4_t s2 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 8));
            const float32x4_t s3 = vmulq_f32(vhu, vld1q_f32(srow_ptr + 12));
            for (int m = 0; m < M; ++m) {
                float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                vst1q_f32(out_row +  0, vmulq_f32(vld1q_f32(out_row +  0), s0));
                vst1q_f32(out_row +  4, vmulq_f32(vld1q_f32(out_row +  4), s1));
                vst1q_f32(out_row +  8, vmulq_f32(vld1q_f32(out_row +  8), s2));
                vst1q_f32(out_row + 12, vmulq_f32(vld1q_f32(out_row + 12), s3));
            }
        }
    }
}

#endif // __ARM_FEATURE_MATMUL_INT8 && __ARM_FEATURE_DOTPROD

// ARMv8.4 FEAT_DotProd Hardware Kernels (SDOT exact 0-error lowering for M1 Max & ARMv8.4/v8.5 CPUs)
// Uses FORMAT.md §9.3 identity: for q_max <= 127 (`fq0p5..fq4p5`), q is already non-negative int8 (`0` XOR cost!);
// for q_max > 127 (`fq5..fq6, plain8`), `q_s8 = int8(q ^ 0x80) = q - 128`, shifting raw sum by `+128 * sum_a` and `c2' = c2 - 256`!
template <typename Dec, bool NeedsSignBias, bool RawMacOnly>
FITQ2_TARGET_DOTPROD
void kernel_sdot_gemv_arm_dotprod(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2_eff = NeedsSignBias ? (mat.centre_x2 - 256) : mat.centre_x2;
    const uint8x16_t vbias = vdupq_n_u8(0x80u);

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;

        for (int m0 = 0; m0 < M; m0 += 3) {
            const int m_cnt = std::min(3, M - m0);
            float facc[3][16];
            int32_t raw_tot[3][16];
            fitq2_zero_bytes(facc, sizeof(facc));
            fitq2_zero_bytes(raw_tot, sizeof(raw_tot));

            for (int kb = 0; kb < n_blk; ++kb) {
                int32x4_t vacc0[16], vacc1[16], vacc2[16];
                for (int f = 0; f < 16; ++f) {
                    vacc0[f] = vdupq_n_s32(0);
                    vacc1[f] = vdupq_n_s32(0);
                    vacc2[f] = vdupq_n_s32(0);
                }

                const int kt_base = kb * tiles_per_blk;
                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    const int kt = kt_base + sub;
                    const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * W;
                    const int8x16_t vx0 = vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 0) * K + kt * 16);
                    const int8x16_t vx1 = (m_cnt >= 2) ? vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 1) * K + kt * 16) : vdupq_n_s8(0);
                    const int8x16_t vx2 = (m_cnt >= 3) ? vld1q_s8(a8.q8_linear.data() + static_cast<size_t>(m0 + 2) * K + kt * 16) : vdupq_n_s8(0);

                    for (int f = 0; f < 16; ++f) {
                        uint32_t qw[4];
                        Dec::decode_row(tw, f, qw);
                        uint8x16_t vqu = vreinterpretq_u8_u32(vld1q_u32(qw));
                        if constexpr (NeedsSignBias) {
                            vqu = veorq_u8(vqu, vbias);
                        }
                        const int8x16_t vqs = vreinterpretq_s8_u8(vqu);
                        vacc0[f] = vdotq_s32(vacc0[f], vqs, vx0);
                        if (m_cnt >= 2) vacc1[f] = vdotq_s32(vacc1[f], vqs, vx1);
                        if (m_cnt >= 3) vacc2[f] = vdotq_s32(vacc2[f], vqs, vx2);
                    }
                }

                for (int f = 0; f < 16; ++f) {
                    const int32_t s0  = vaddvq_s32(vacc0[f]);
                    const int32_t sa0 = a8.sum_a[static_cast<size_t>(m0 + 0) * n_blk + kb];
                    if constexpr (RawMacOnly) {
                        raw_tot[0][f] += NeedsSignBias ? (s0 + 128 * sa0) : s0;
                        if (m_cnt >= 2) {
                            const int32_t s1  = vaddvq_s32(vacc1[f]);
                            const int32_t sa1 = a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb];
                            raw_tot[1][f] += NeedsSignBias ? (s1 + 128 * sa1) : s1;
                        }
                        if (m_cnt >= 3) {
                            const int32_t s2  = vaddvq_s32(vacc2[f]);
                            const int32_t sa2 = a8.sum_a[static_cast<size_t>(m0 + 2) * n_blk + kb];
                            raw_tot[2][f] += NeedsSignBias ? (s2 + 128 * sa2) : s2;
                        }
                    } else {
                        const float sx0 = a8.sx[static_cast<size_t>(m0 + 0) * n_blk + kb];
                        facc[0][f] += static_cast<float>(2 * s0 - c2_eff * sa0) * sx0;
                        if (m_cnt >= 2) {
                            const int32_t s1  = vaddvq_s32(vacc1[f]);
                            const int32_t sa1 = a8.sum_a[static_cast<size_t>(m0 + 1) * n_blk + kb];
                            const float   sx1 = a8.sx[static_cast<size_t>(m0 + 1) * n_blk + kb];
                            facc[1][f] += static_cast<float>(2 * s1 - c2_eff * sa1) * sx1;
                        }
                        if (m_cnt >= 3) {
                            const int32_t s2  = vaddvq_s32(vacc2[f]);
                            const int32_t sa2 = a8.sum_a[static_cast<size_t>(m0 + 2) * n_blk + kb];
                            const float   sx2 = a8.sx[static_cast<size_t>(m0 + 2) * n_blk + kb];
                            facc[2][f] += static_cast<float>(2 * s2 - c2_eff * sa2) * sx2;
                        }
                    }
                }
            }

            for (int mi = 0; mi < m_cnt; ++mi) {
                const int m = m0 + mi;
                if constexpr (RawMacOnly) {
                    fitq2_copy_bytes(dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16, raw_tot[mi], 16 * sizeof(int32_t));
                } else {
                    float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                    const float half_unit = 0.5f * mat.unit;
                    for (int f = 0; f < 16; ++f) {
                        out_row[f] = facc[mi][f] * (half_unit * mat.srow_f32[nt * 16 + f]);
                    }
                }
            }
        }
    }
}

// Exact 2x8 x 8x2 -> 2x2 micro-tile GEMM using hardware SDOT + ADDP (100% bit-identical to USMMLA!)
template <typename Dec, bool NeedsSignBias, bool RawMacOnly>
FITQ2_TARGET_DOTPROD
void kernel_sdot_mm2x8_arm_dotprod(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int m_pairs = a8.m_pairs;
    const int W = Dec::WORDS;
    const int32_t c2_eff = NeedsSignBias ? (mat.centre_x2 - 256) : mat.centre_x2;
    const size_t mp_stride = static_cast<size_t>(K) * 2u;
    const size_t blk_stride = static_cast<size_t>(a8.a8_block) * 2u;
    const uint8x16_t vbias = vdupq_n_u8(0x80u);

    // Pre-duplicated [A0, A0] and [A1, A1] int8x16_t vectors so each 2x2 micro-tile step is just 2x SDOT + 1x ADDP!
    alignas(16) int8_t w_dup0[8][8][2][16];
    alignas(16) int8_t w_dup1[8][8][2][16];

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;

        for (int m = 0; m < M; ++m) {
            if constexpr (RawMacOnly) {
                fitq2_zero_bytes(dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(int32_t));
            } else {
                fitq2_zero_bytes(dst_f32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(float));
            }
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            const int kt_base = kb * tiles_per_blk;

            // Unpack weights ONCE for all M tokens!
            for (int sub = 0; sub < tiles_per_blk; ++sub) {
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt_base + sub) * W;
                for (int rp = 0; rp < 8; ++rp) {
                    uint32_t q0_w[4], q1_w[4];
                    Dec::decode_row(tw, 2 * rp + 0, q0_w);
                    Dec::decode_row(tw, 2 * rp + 1, q1_w);
                    uint8x16_t vq0u = vreinterpretq_u8_u32(vld1q_u32(q0_w));
                    uint8x16_t vq1u = vreinterpretq_u8_u32(vld1q_u32(q1_w));
                    if constexpr (NeedsSignBias) {
                        vq0u = veorq_u8(vq0u, vbias);
                        vq1u = veorq_u8(vq1u, vbias);
                    }
                    const int8x16_t vq0 = vreinterpretq_s8_u8(vq0u);
                    const int8x16_t vq1 = vreinterpretq_s8_u8(vq1u);
                    vst1q_s8(w_dup0[sub][rp][0], vcombine_s8(vget_low_s8(vq0),  vget_low_s8(vq0)));
                    vst1q_s8(w_dup0[sub][rp][1], vcombine_s8(vget_high_s8(vq0), vget_high_s8(vq0)));
                    vst1q_s8(w_dup1[sub][rp][0], vcombine_s8(vget_low_s8(vq1),  vget_low_s8(vq1)));
                    vst1q_s8(w_dup1[sub][rp][1], vcombine_s8(vget_high_s8(vq1), vget_high_s8(vq1)));
                }
            }

            for (int mp0 = 0; mp0 < m_pairs; mp0 += 2) {
                const bool has_mp1 = (mp0 + 1) < m_pairs;
                int32x4_t d0_a[8], d1_a[8], d0_b[8], d1_b[8];
                for (int rp = 0; rp < 8; ++rp) {
                    d0_a[rp] = vdupq_n_s32(0);
                    d1_a[rp] = vdupq_n_s32(0);
                    d0_b[rp] = vdupq_n_s32(0);
                    d1_b[rp] = vdupq_n_s32(0);
                }

                const int8_t* act0 = a8.q8_mm2x8.data() + static_cast<size_t>(mp0 + 0) * mp_stride + static_cast<size_t>(kb) * blk_stride;
                const int8_t* act1 = has_mp1
                    ? (a8.q8_mm2x8.data() + static_cast<size_t>(mp0 + 1) * mp_stride + static_cast<size_t>(kb) * blk_stride)
                    : act0;

                for (int sub = 0; sub < tiles_per_blk; ++sub) {
                    const int8x16_t vb0_h0 = vld1q_s8(act0 + (2 * sub + 0) * 16);
                    const int8x16_t vb0_h1 = vld1q_s8(act0 + (2 * sub + 1) * 16);
                    const int8x16_t vb1_h0 = has_mp1 ? vld1q_s8(act1 + (2 * sub + 0) * 16) : vdupq_n_s8(0);
                    const int8x16_t vb1_h1 = has_mp1 ? vld1q_s8(act1 + (2 * sub + 1) * 16) : vdupq_n_s8(0);

                    for (int rp = 0; rp < 8; ++rp) {
                        const int8x16_t va0_h0 = vld1q_s8(w_dup0[sub][rp][0]);
                        const int8x16_t va0_h1 = vld1q_s8(w_dup0[sub][rp][1]);
                        const int8x16_t va1_h0 = vld1q_s8(w_dup1[sub][rp][0]);
                        const int8x16_t va1_h1 = vld1q_s8(w_dup1[sub][rp][1]);

                        d0_a[rp] = vdotq_s32(d0_a[rp], va0_h0, vb0_h0);
                        d0_a[rp] = vdotq_s32(d0_a[rp], va0_h1, vb0_h1);
                        d1_a[rp] = vdotq_s32(d1_a[rp], va1_h0, vb0_h0);
                        d1_a[rp] = vdotq_s32(d1_a[rp], va1_h1, vb0_h1);

                        if (has_mp1) {
                            d0_b[rp] = vdotq_s32(d0_b[rp], va0_h0, vb1_h0);
                            d0_b[rp] = vdotq_s32(d0_b[rp], va0_h1, vb1_h1);
                            d1_b[rp] = vdotq_s32(d1_b[rp], va1_h0, vb1_h0);
                            d1_b[rp] = vdotq_s32(d1_b[rp], va1_h1, vb1_h1);
                        }
                    }
                }

                for (int pair_i = 0; pair_i < (has_mp1 ? 2 : 1); ++pair_i) {
                    const int mp = mp0 + pair_i;
                    const int m_a = 2 * mp + 0;
                    const int m_b = 2 * mp + 1;
                    const int32_t sa_a = a8.sum_a[static_cast<size_t>(m_a) * n_blk + kb];
                    const float   sx_a = a8.sx[static_cast<size_t>(m_a) * n_blk + kb];
                    const int32_t sa_b = (m_b < M) ? a8.sum_a[static_cast<size_t>(m_b) * n_blk + kb] : 0;
                    const float   sx_b = (m_b < M) ? a8.sx[static_cast<size_t>(m_b) * n_blk + kb] : 0.0f;

                    for (int rp = 0; rp < 8; ++rp) {
                        const int32x4_t vc = (pair_i == 0)
                            ? vpaddq_s32(d0_a[rp], d1_a[rp])
                            : vpaddq_s32(d0_b[rp], d1_b[rp]);
                        int32_t c2x2[4];
                        vst1q_s32(c2x2, vc);
                        const int r0 = nt * 16 + 2 * rp + 0;
                        const int r1 = nt * 16 + 2 * rp + 1;

                        if constexpr (RawMacOnly) {
                            const int32_t bias_a = NeedsSignBias ? (128 * sa_a) : 0;
                            dst_raw_s32[static_cast<size_t>(m_a) * N + r0] += c2x2[0] + bias_a;
                            dst_raw_s32[static_cast<size_t>(m_a) * N + r1] += c2x2[2] + bias_a;
                            if (m_b < M) {
                                const int32_t bias_b = NeedsSignBias ? (128 * sa_b) : 0;
                                dst_raw_s32[static_cast<size_t>(m_b) * N + r0] += c2x2[1] + bias_b;
                                dst_raw_s32[static_cast<size_t>(m_b) * N + r1] += c2x2[3] + bias_b;
                            }
                        } else {
                            dst_f32[static_cast<size_t>(m_a) * N + r0] += static_cast<float>(2 * c2x2[0] - c2_eff * sa_a) * sx_a;
                            dst_f32[static_cast<size_t>(m_a) * N + r1] += static_cast<float>(2 * c2x2[2] - c2_eff * sa_a) * sx_a;
                            if (m_b < M) {
                                dst_f32[static_cast<size_t>(m_b) * N + r0] += static_cast<float>(2 * c2x2[1] - c2_eff * sa_b) * sx_b;
                                dst_f32[static_cast<size_t>(m_b) * N + r1] += static_cast<float>(2 * c2x2[3] - c2_eff * sa_b) * sx_b;
                            }
                        }
                    }
                }
            }
        }

        if constexpr (!RawMacOnly) {
            const float half_unit = 0.5f * mat.unit;
            for (int m = 0; m < M; ++m) {
                float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                for (int f = 0; f < 16; ++f) {
                    out_row[f] *= (half_unit * mat.srow_f32[nt * 16 + f]);
                }
            }
        }
    }
}

#endif // __aarch64__

// =================================================================================================
// x86_64 AVX2 (`vpmaddubsw` u8 x s8 -> i16 -> `vpmaddwd` i32) & Portable Scalar Fallbacks
// =================================================================================================
template <typename Dec, bool RawMacOnly>
void kernel_portable_fitq2(
    const Fitq2SnapMatrixView& mat,
    const ggml_fitq2::Fitq2A8Activations& a8,
    float* dst_f32,
    int32_t* dst_raw_s32,
    int nt_begin,
    int nt_end) {

    const int M = a8.M;
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int tiles_per_blk = a8.a8_block / 16;
    const int n_blk = a8.blocks_per_row;
    const int W = Dec::WORDS;
    const int32_t c2 = mat.centre_x2;

    alignas(32) uint8_t tile_q[8][16][16];

    for (int nt = nt_begin; nt < nt_end; ++nt) {
        const uint32_t* nt_tiles = mat.tiles_u32 + static_cast<size_t>(nt) * kt_total * W;

        for (int m = 0; m < M; ++m) {
            if constexpr (RawMacOnly) {
                fitq2_zero_bytes(dst_raw_s32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(int32_t));
            } else {
                fitq2_zero_bytes(dst_f32 + static_cast<size_t>(m) * N + nt * 16, 16 * sizeof(float));
            }
        }

        for (int kb = 0; kb < n_blk; ++kb) {
            const int kt_base = kb * tiles_per_blk;
            for (int sub = 0; sub < tiles_per_blk; ++sub) {
                const uint32_t* tw = nt_tiles + static_cast<size_t>(kt_base + sub) * W;
                for (int f = 0; f < 16; ++f) {
                    uint32_t qw[4];
                    Dec::decode_row(tw, f, qw);
                    fitq2_copy_bytes(tile_q[sub][f], qw, 16);
                }
            }

            for (int m = 0; m < M; ++m) {
                const int8_t* x_blk = a8.q8_linear.data() + static_cast<size_t>(m) * K + kt_base * 16;
                const int32_t sa = a8.sum_a[static_cast<size_t>(m) * n_blk + kb];
                const float   sx = a8.sx[static_cast<size_t>(m) * n_blk + kb];

                for (int f = 0; f < 16; ++f) {
                    int32_t acc = 0;
#if defined(__AVX2__)
                    int sub = 0;
                    __m256i vacc = _mm256_setzero_si256();
                    const __m256i vones = _mm256_set1_epi16(1);
                    for (; sub + 1 < tiles_per_blk; sub += 2) {
                        const __m256i vu = _mm256_set_m128i(
                            _mm_load_si128(reinterpret_cast<const __m128i*>(tile_q[sub + 1][f])),
                            _mm_load_si128(reinterpret_cast<const __m128i*>(tile_q[sub + 0][f])));
                        const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_blk + sub * 16));
                        // Split bytes via even/odd mask to guarantee zero int16 saturation even when q=255, a=-127
                        const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
                        const __m256i p_even = _mm256_maddubs_epi16(_mm256_and_si256(vu, mask_lo), _mm256_srai_epi16(_mm256_slli_epi16(vs, 8), 8));
                        const __m256i p_odd  = _mm256_maddubs_epi16(_mm256_srli_epi16(vu, 8), _mm256_srai_epi16(vs, 8));
                        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_add_epi16(p_even, p_odd), vones));
                    }
                    alignas(32) int32_t lanes[8];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vacc);
                    for (int l = 0; l < 8; ++l) acc += lanes[l];
                    for (; sub < tiles_per_blk; ++sub) {
                        for (int k = 0; k < 16; ++k) {
                            acc += static_cast<int32_t>(tile_q[sub][f][k]) * static_cast<int32_t>(x_blk[sub * 16 + k]);
                        }
                    }
#else
                    for (int sub = 0; sub < tiles_per_blk; ++sub) {
                        for (int k = 0; k < 16; ++k) {
                            acc += static_cast<int32_t>(tile_q[sub][f][k]) * static_cast<int32_t>(x_blk[sub * 16 + k]);
                        }
                    }
#endif
                    if constexpr (RawMacOnly) {
                        dst_raw_s32[static_cast<size_t>(m) * N + nt * 16 + f] += acc;
                    } else {
                        dst_f32[static_cast<size_t>(m) * N + nt * 16 + f] += static_cast<float>(2 * acc - c2 * sa) * sx;
                    }
                }
            }
        }

        if constexpr (!RawMacOnly) {
            const float half_unit = 0.5f * mat.unit;
            for (int m = 0; m < M; ++m) {
                float* out_row = dst_f32 + static_cast<size_t>(m) * N + nt * 16;
                for (int f = 0; f < 16; ++f) {
                    out_row[f] *= (half_unit * mat.srow_f32[nt * 16 + f]);
                }
            }
        }
    }
}

// Output Hadamard + svh sign flip + optional svh_zero dead-row mask over assigned rows [r_begin, r_end)
inline void apply_output_unrotation(
    const Fitq2SnapMatrixView& mat,
    int M,
    float* dst_f32,
    int r_begin,
    int r_end) {

    const int N = mat.rows_n;
    const int rot_out = mat.rot_out;
    for (int m = 0; m < M; ++m) {
        float* y = dst_f32 + static_cast<size_t>(m) * N;
        if (rot_out > 1) {
            for (int r = r_begin; r < r_end; r += rot_out) {
                ggml_fitq2::fitq2_hadamard_inplace_f32(y + r, rot_out);
            }
        }
        if (mat.svh_bits || mat.svh_zero) {
#if defined(__aarch64__) || defined(_M_ARM64)
            if ((r_begin & 3) == 0 && ((r_end - r_begin) & 3) == 0) {
                for (int r = r_begin; r < r_end; r += 4) {
                    uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(y + r));
                    if (mat.svh_bits) {
                        const uint32_t sb = (mat.svh_bits[r >> 5] >> (r & 31)) & 0xFu;
                        v = veorq_u32(v, vld1q_u32(kSignMask4[sb]));
                    }
                    if (mat.svh_zero) {
                        const uint32_t zb = (mat.svh_zero[r >> 5] >> (r & 31)) & 0xFu;
                        v = vandq_u32(v, vld1q_u32(kKeepMask4[zb]));
                    }
                    vst1q_f32(y + r, vreinterpretq_f32_u32(v));
                }
                continue;
            }
#endif
            for (int r = r_begin; r < r_end; ++r) {
                if (mat.svh_zero && read_bit(mat.svh_zero, r)) {
                    y[r] = 0.0f;
                } else if (mat.svh_bits && read_bit(mat.svh_bits, r)) {
                    y[r] = -y[r];
                }
            }
        }
    }
}

// Compute thread partition aligned to output rotation blocks (e.g. 128 rows = 8 tiles)
inline void partition_output_tiles(const Fitq2SnapMatrixView& mat, int ith, int nth, int& nt_begin, int& nt_end) {
    const int nt_total = mat.rows_n / 16;
    const int group_tiles = (mat.rot_out >= 16) ? (mat.rot_out / 16) : 1;
    const int n_groups = nt_total / group_tiles;
    const int g0 = (ith * n_groups) / nth;
    const int g1 = ((ith + 1) * n_groups) / nth;
    nt_begin = g0 * group_tiles;
    nt_end   = g1 * group_tiles;
}

} // namespace

// =================================================================================================
// Public C / C++ API Implementation
// =================================================================================================

extern "C" bool ggml_fitq2_cpu_has_i8mm(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__APPLE__)
    static int cached = -1;
    if (cached < 0) {
        int val = 0;
        size_t sz = sizeof(val);
        cached = (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0 && val != 0) ? 1 : 0;
    }
    return cached == 1;
  #elif defined(__linux__)
    static int cached = -1;
    if (cached < 0) {
      #ifdef HWCAP2_I8MM
        cached = ((getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0) ? 1 : 0;
      #else
        cached = ((getauxval(26) & (1UL << 13)) != 0) ? 1 : 0;
      #endif
    }
    return cached == 1;
  #else
    #if defined(__ARM_FEATURE_MATMUL_INT8)
    return true;
    #else
    return false;
    #endif
  #endif
#else
    return false;
#endif
}

extern "C" bool ggml_fitq2_cpu_has_dotprod(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__APPLE__)
    static int cached = -1;
    if (cached < 0) {
        int val = 0;
        size_t sz = sizeof(val);
        cached = (sysctlbyname("hw.optional.arm.FEAT_DotProd", &val, &sz, nullptr, 0) == 0 && val != 0) ? 1 : 0;
    }
    return cached == 1;
  #elif defined(__linux__)
    static int cached = -1;
    if (cached < 0) {
      #ifdef HWCAP_ASIMDDP
        cached = ((getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0) ? 1 : 0;
      #else
        cached = ((getauxval(16) & (1UL << 20)) != 0) ? 1 : 0;
      #endif
    }
    return cached == 1;
  #else
    #if defined(__ARM_FEATURE_DOTPROD)
    return true;
    #else
    return false;
    #endif
  #endif
#else
    return false;
#endif
}

extern "C" const char* ggml_fitq2_active_isa_name(void) {
    if (ggml_fitq2_cpu_has_i8mm() && ggml_fitq2_cpu_has_dotprod()) {
        return "ARMv8.6-I8MM(USMMLA+USDOT)";
    }
    if (ggml_fitq2_cpu_has_dotprod()) {
        return "ARMv8.4-NEON-DotProd(SDOT+ADDP)";
    }
#if defined(__AVX2__)
    return "x86_64-AVX2(VPMADDUBSW)";
#else
    return "Portable-C++20-Scalar";
#endif
}

extern "C" bool fitq2_snap_validate_matrix_slab(const void* slab_data, size_t max_bytes, Fitq2SnapMatrixView* out_view) {
    if (!slab_data || max_bytes < sizeof(Fitq2SnapMatrixHeader) || !out_view) return false;
    Fitq2SnapMatrixHeader hdr{};
    fitq2_copy_bytes(&hdr, slab_data, sizeof(hdr));
    if (hdr.magic != FITQ2_SNAP_MATRIX_MAGIC || hdr.version != FITQ2_SNAP_VERSION) return false;
    if (hdr.swizzle_kind != FITQ2_SWIZZLE_ORYON_NT_KT_V1) return false;
    const int cidx = fitq2::code_index_from_id(hdr.code_id);
    if (cidx < 0) return false;
    const auto& meta = fitq2::kCodeTable[cidx];
    if (hdr.words_per_tile != static_cast<uint16_t>(meta.words_u32)) return false;
    if (hdr.rows_n == 0 || hdr.cols_k == 0 || (hdr.rows_n % 16) != 0 || (hdr.cols_k % 16) != 0) return false;
    if (hdr.total_bytes > max_bytes) return false;

    const size_t suh_bytes   = ((static_cast<size_t>(hdr.cols_k) + 31u) / 32u) * sizeof(uint32_t);
    const size_t svh_bytes   = ((static_cast<size_t>(hdr.rows_n) + 31u) / 32u) * sizeof(uint32_t);
    const size_t srow_bytes  = static_cast<size_t>(hdr.rows_n) * sizeof(float);
    const size_t tiles_bytes = (static_cast<size_t>(hdr.rows_n) / 16u) *
                               (static_cast<size_t>(hdr.cols_k) / 16u) *
                               static_cast<size_t>(hdr.words_per_tile) * sizeof(uint32_t);

    if ((hdr.off_srow_f32 % 4u) != 0u || (hdr.off_tiles_u32 % 4u) != 0u) return false;
    if (static_cast<size_t>(hdr.off_srow_f32) + srow_bytes > hdr.total_bytes) return false;
    if (static_cast<size_t>(hdr.off_tiles_u32) + tiles_bytes > hdr.total_bytes) return false;
    if (hdr.off_suh_bits != 0 && (hdr.off_suh_bits % 4u != 0u || static_cast<size_t>(hdr.off_suh_bits) + suh_bytes > hdr.total_bytes)) return false;
    if (hdr.off_svh_bits != 0 && (hdr.off_svh_bits % 4u != 0u || static_cast<size_t>(hdr.off_svh_bits) + svh_bytes > hdr.total_bytes)) return false;
    if (hdr.off_svh_zero != 0 && (hdr.off_svh_zero % 4u != 0u || static_cast<size_t>(hdr.off_svh_zero) + svh_bytes > hdr.total_bytes)) return false;

    const auto* base = static_cast<const uint8_t*>(slab_data);
    out_view->code_id        = hdr.code_id;
    out_view->rows_n         = static_cast<int>(hdr.rows_n);
    out_view->cols_k         = static_cast<int>(hdr.cols_k);
    out_view->words_per_tile = static_cast<int>(hdr.words_per_tile);
    out_view->centre_x2      = static_cast<int>(hdr.centre_x2);
    out_view->unit           = fitq2::bits_to_f32(hdr.unit_bits);
    out_view->rot_in         = static_cast<int>(hdr.rot_in ? hdr.rot_in : 1);
    out_view->rot_out        = static_cast<int>(hdr.rot_out ? hdr.rot_out : 1);
    out_view->flags          = hdr.flags;
    out_view->suh_bits       = hdr.off_suh_bits ? reinterpret_cast<const uint32_t*>(base + hdr.off_suh_bits) : nullptr;
    out_view->svh_bits       = hdr.off_svh_bits ? reinterpret_cast<const uint32_t*>(base + hdr.off_svh_bits) : nullptr;
    out_view->svh_zero       = hdr.off_svh_zero ? reinterpret_cast<const uint32_t*>(base + hdr.off_svh_zero) : nullptr;
    out_view->srow_f32       = reinterpret_cast<const float*>(base + hdr.off_srow_f32);
    out_view->tiles_u32      = reinterpret_cast<const uint32_t*>(base + hdr.off_tiles_u32);
    return true;
}

extern "C" bool fitq2_snap_validate_pair_slab(
    const void* slab_data,
    size_t max_bytes,
    Fitq2SnapMatrixView* out_w1,
    Fitq2SnapMatrixView* out_w2,
    float* out_relu2_cap) {

    if (!slab_data || max_bytes < sizeof(Fitq2SnapExpertPairHeader) || !out_w1 || !out_w2) return false;
    Fitq2SnapExpertPairHeader ph{};
    fitq2_copy_bytes(&ph, slab_data, sizeof(ph));
    if (ph.magic != FITQ2_SNAP_PAIR_MAGIC || ph.version != FITQ2_SNAP_VERSION) return false;
    if (ph.total_aligned_bytes > max_bytes || (ph.total_aligned_bytes % 4096u) != 0u) return false;
    if (static_cast<size_t>(ph.w1_offset) + ph.w1_bytes > ph.total_aligned_bytes) return false;
    if (static_cast<size_t>(ph.w2_offset) + ph.w2_bytes > ph.total_aligned_bytes) return false;

    const auto* base = static_cast<const uint8_t*>(slab_data);
    if (!fitq2_snap_validate_matrix_slab(base + ph.w1_offset, ph.w1_bytes, out_w1)) return false;
    if (!fitq2_snap_validate_matrix_slab(base + ph.w2_offset, ph.w2_bytes, out_w2)) return false;
    if (out_w1->cols_k != static_cast<int>(ph.latent_dim) || out_w1->rows_n != static_cast<int>(ph.ffn_dim)) return false;
    if (out_w2->cols_k != static_cast<int>(ph.ffn_dim)    || out_w2->rows_n != static_cast<int>(ph.latent_dim)) return false;
    if (out_relu2_cap) *out_relu2_cap = ph.relu2_cap;
    return true;
}

namespace ggml_fitq2 {

void fitq2_hadamard_inplace_f32(float* x, int block_size) {
    if (block_size <= 1) return;
#if defined(__aarch64__) || defined(_M_ARM64)
    if (ggml_fitq2_cpu_has_dotprod() && (block_size % 4) == 0) {
        hadamard_neon_f32(x, block_size);
        return;
    }
#endif
    hadamard_scalar_f32(x, block_size);
}

void fitq2_prepare_activations_a8(
    int M,
    int K,
    int rot_in,
    Fitq2A8Activations& out_a8,
    bool build_mm2x8) {

    const int B = choose_a8_block(K, rot_in);
    const int n_blk = K / B;
    const int m_pairs = (M + 1) / 2;
    out_a8.M = M;
    out_a8.K = K;
    out_a8.a8_block = B;
    out_a8.blocks_per_row = n_blk;
    out_a8.m_pairs = m_pairs;
    out_a8.q8_linear.resize(static_cast<size_t>(M) * K);
    out_a8.sx.resize(static_cast<size_t>(M) * n_blk);
    out_a8.sum_a.resize(static_cast<size_t>(M) * n_blk);
    if (build_mm2x8) {
        out_a8.q8_mm2x8.resize(static_cast<size_t>(m_pairs) * static_cast<size_t>(K) * 2u);
    }
}

void fitq2_quantize_activations_a8_rows(
    const float* x_f32,
    size_t x_stride_floats,
    int M,
    int K,
    int rot_in,
    const uint32_t* suh_bits,
    Fitq2A8Activations& out_a8,
    int m_begin,
    int m_end,
    bool build_mm2x8) {

    const int B = out_a8.a8_block;
    const int n_blk = out_a8.blocks_per_row;
    const int clamped_end = std::min(M, m_end);
    if (m_begin >= clamped_end) return;

    alignas(16) float buf[128];
    for (int m = m_begin; m < clamped_end; ++m) {
        const float* x_row = x_f32 + static_cast<size_t>(m) * x_stride_floats;
        int8_t* q_row = out_a8.q8_linear.data() + static_cast<size_t>(m) * K;

        for (int b = 0; b < n_blk; ++b) {
            const int k0 = b * B;
#if defined(__aarch64__) || defined(_M_ARM64)
            if ((B & 3) == 0 && (k0 & 3) == 0) {
                for (int j = 0; j < B; j += 4) {
                    uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(x_row + k0 + j));
                    if (suh_bits) {
                        const uint32_t sb = (suh_bits[(k0 + j) >> 5] >> ((k0 + j) & 31)) & 0xFu;
                        v = veorq_u32(v, vld1q_u32(kSignMask4[sb]));
                    }
                    vst1q_f32(buf + j, vreinterpretq_f32_u32(v));
                }
            } else
#endif
            {
                for (int j = 0; j < B; ++j) {
                    const float v = x_row[k0 + j];
                    buf[j] = (suh_bits && read_bit(suh_bits, k0 + j)) ? -v : v;
                }
            }
            if (rot_in > 1) {
                for (int r = 0; r < B; r += rot_in) {
                    fitq2_hadamard_inplace_f32(buf + r, rot_in);
                }
            }
#if defined(__aarch64__) || defined(_M_ARM64)
            if (ggml_fitq2_cpu_has_dotprod() && (B % 16) == 0) {
                quantize_block_neon_a8(
                    buf, B,
                    q_row + k0,
                    &out_a8.sx[static_cast<size_t>(m) * n_blk + b],
                    &out_a8.sum_a[static_cast<size_t>(m) * n_blk + b]);
                continue;
            }
#endif
            quantize_block_scalar_a8(
                buf, B,
                q_row + k0,
                &out_a8.sx[static_cast<size_t>(m) * n_blk + b],
                &out_a8.sum_a[static_cast<size_t>(m) * n_blk + b]);
        }
    }
    if (build_mm2x8) {
        const int mp_begin = m_begin / 2;
        const int mp_end   = (clamped_end + 1) / 2;
        pack_mm2x8_microtiles_range(out_a8, mp_begin, mp_end);
    }
}

void fitq2_quantize_activations_a8(
    const float* x_f32,
    int M,
    int K,
    int rot_in,
    const uint32_t* suh_bits,
    Fitq2A8Activations& out_a8,
    bool build_mm2x8) {

    fitq2_prepare_activations_a8(M, K, rot_in, out_a8, build_mm2x8);
    fitq2_quantize_activations_a8_rows(
        x_f32, static_cast<size_t>(K), M, K, rot_in, suh_bits, out_a8, 0, M, build_mm2x8);
}

void fitq2_pack_raw_int8_activations(
    const int8_t* a_s8,
    const float* sx_opt,
    int M,
    int K,
    int a8_block,
    Fitq2A8Activations& out_a8) {

    const int B = (a8_block >= 16 && (K % a8_block) == 0) ? a8_block : choose_a8_block(K, 128);
    const int n_blk = K / B;
    out_a8.M = M;
    out_a8.K = K;
    out_a8.a8_block = B;
    out_a8.blocks_per_row = n_blk;
    out_a8.q8_linear.assign(a_s8, a_s8 + static_cast<size_t>(M) * K);
    out_a8.sx.resize(static_cast<size_t>(M) * n_blk);
    out_a8.sum_a.resize(static_cast<size_t>(M) * n_blk);

    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n_blk; ++b) {
            int32_t s = 0;
            for (int j = 0; j < B; ++j) {
                s += static_cast<int32_t>(a_s8[static_cast<size_t>(m) * K + b * B + j]);
            }
            out_a8.sum_a[static_cast<size_t>(m) * n_blk + b] = s;
            out_a8.sx[static_cast<size_t>(m) * n_blk + b] = sx_opt ? sx_opt[static_cast<size_t>(m) * n_blk + b] : 1.0f;
        }
    }
    pack_mm2x8_microtiles(out_a8);
}

void fitq2_raw_mac_oracle_s32(
    const Fitq2SnapMatrixView& mat,
    const int8_t* a_s8,
    int M,
    int32_t* out_acc_s32) {

    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int nt_total = N / 16;
    const int W = mat.words_per_tile;
    uint8_t q256[256];

    fitq2_zero_bytes(out_acc_s32, static_cast<size_t>(M) * N * sizeof(int32_t));
    for (int nt = 0; nt < nt_total; ++nt) {
        for (int kt = 0; kt < kt_total; ++kt) {
            const uint32_t* tw = mat.tiles_u32 + (static_cast<size_t>(nt) * kt_total + kt) * W;
            fitq2::decode_tile_u8(mat.code_id, tw, q256);
            for (int m = 0; m < M; ++m) {
                const int8_t* x_sub = a_s8 + static_cast<size_t>(m) * K + kt * 16;
                int32_t* dst_sub = out_acc_s32 + static_cast<size_t>(m) * N + nt * 16;
                for (int f = 0; f < 16; ++f) {
                    int32_t s = 0;
                    for (int k = 0; k < 16; ++k) {
                        s += static_cast<int32_t>(q256[16 * f + k]) * static_cast<int32_t>(x_sub[k]);
                    }
                    dst_sub[f] += s;
                }
            }
        }
    }
}

void fitq2_raw_mac_usdot_s32(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    int32_t* out_acc_s32,
    int ith,
    int nth) {

    int nt_begin = 0, nt_end = 0;
    partition_output_tiles(mat, ith, nth, nt_begin, nt_end);
    if (nt_begin >= nt_end) return;

    dispatch_fitq2_decoder(mat.code_id, [&]<typename Dec, bool NeedsBias>() {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (ggml_fitq2_cpu_has_i8mm() && ggml_fitq2_cpu_has_dotprod()) {
            kernel_usdot_arm_i8mm<Dec, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
            return;
        }
  #endif
        if (ggml_fitq2_cpu_has_dotprod()) {
            kernel_sdot_gemv_arm_dotprod<Dec, NeedsBias, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
            return;
        }
#endif
        (void)NeedsBias;
        kernel_portable_fitq2<Dec, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
    });
}

void fitq2_raw_mac_usmmla_s32(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    int32_t* out_acc_s32,
    int ith,
    int nth) {

    int nt_begin = 0, nt_end = 0;
    partition_output_tiles(mat, ith, nth, nt_begin, nt_end);
    if (nt_begin >= nt_end) return;

    dispatch_fitq2_decoder(mat.code_id, [&]<typename Dec, bool NeedsBias>() {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (ggml_fitq2_cpu_has_i8mm() && ggml_fitq2_cpu_has_dotprod()) {
            kernel_usmmla_arm_i8mm<Dec, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
            return;
        }
  #endif
        if (ggml_fitq2_cpu_has_dotprod()) {
            kernel_sdot_mm2x8_arm_dotprod<Dec, NeedsBias, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
            return;
        }
#endif
        (void)NeedsBias;
        kernel_portable_fitq2<Dec, true>(mat, a8, nullptr, out_acc_s32, nt_begin, nt_end);
    });
}

void ggml_vec_dot_fitq2_q8_usdot_range(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,
    int nt_begin,
    int nt_end) {

    if (nt_begin >= nt_end) return;
    if (snapfit_repack_try_usdot_range(mat, a8, dst_f32, nt_begin, nt_end)) {
        apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
        return;
    }

    dispatch_fitq2_decoder(mat.code_id, [&]<typename Dec, bool NeedsBias>() {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (ggml_fitq2_cpu_has_i8mm() && ggml_fitq2_cpu_has_dotprod()) {
            kernel_usdot_arm_i8mm<Dec, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
            apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
            return;
        }
  #endif
        if (ggml_fitq2_cpu_has_dotprod()) {
            kernel_sdot_gemv_arm_dotprod<Dec, NeedsBias, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
            apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
            return;
        }
#endif
        (void)NeedsBias;
        kernel_portable_fitq2<Dec, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
        apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
    });
}

void ggml_vec_dot_fitq2_q8_usdot(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,
    int ith,
    int nth) {

    int nt_begin = 0, nt_end = 0;
    partition_output_tiles(mat, ith, nth, nt_begin, nt_end);
    ggml_vec_dot_fitq2_q8_usdot_range(mat, a8, dst_f32, nt_begin, nt_end);
}

void ggml_gemm_fitq2_q8_usmmla_range(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,
    int nt_begin,
    int nt_end) {

    if (nt_begin >= nt_end) return;
    if (snapfit_repack_try_usmmla_range(mat, a8, dst_f32, nt_begin, nt_end)) {
        apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
        return;
    }

    dispatch_fitq2_decoder(mat.code_id, [&]<typename Dec, bool NeedsBias>() {
#if defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
        if (ggml_fitq2_cpu_has_i8mm() && ggml_fitq2_cpu_has_dotprod()) {
            kernel_usmmla_arm_i8mm<Dec, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
            apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
            return;
        }
  #endif
        if (ggml_fitq2_cpu_has_dotprod()) {
            kernel_sdot_mm2x8_arm_dotprod<Dec, NeedsBias, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
            apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
            return;
        }
#endif
        (void)NeedsBias;
        kernel_portable_fitq2<Dec, false>(mat, a8, dst_f32, nullptr, nt_begin, nt_end);
        apply_output_unrotation(mat, a8.M, dst_f32, nt_begin * 16, nt_end * 16);
    });
}

void ggml_gemm_fitq2_q8_usmmla(
    const Fitq2SnapMatrixView& mat,
    const Fitq2A8Activations& a8,
    float* dst_f32,
    int ith,
    int nth) {

    int nt_begin = 0, nt_end = 0;
    partition_output_tiles(mat, ith, nth, nt_begin, nt_end);
    ggml_gemm_fitq2_q8_usmmla_range(mat, a8, dst_f32, nt_begin, nt_end);
}

void ggml_mul_mat_fitq2_f32(
    const Fitq2SnapMatrixView& mat,
    const float* x_f32,
    int M,
    float* dst_f32,
    Fitq2A8Activations* scratch,
    int ith,
    int nth) {

    Fitq2A8Activations local_a8;
    Fitq2A8Activations& a8 = scratch ? *scratch : local_a8;
    if (ith == 0 || scratch == nullptr) {
        fitq2_quantize_activations_a8(x_f32, M, mat.cols_k, mat.rot_in, mat.suh_bits, a8, M >= 2);
    }
    if (M == 1) {
        ggml_vec_dot_fitq2_q8_usdot(mat, a8, dst_f32, ith, nth);
    } else {
        ggml_gemm_fitq2_q8_usmmla(mat, a8, dst_f32, ith, nth);
    }
}

void ggml_fitq2_expert_ffn_clamped_relu2(
    const Fitq2SnapMatrixView& w1,
    const Fitq2SnapMatrixView& w2,
    const float* x_latent_f32,
    int M,
    float* dst_latent_f32,
    float relu2_cap,
    float routing_scale,
    bool accumulate_into_dst,
    int n_threads) {

    const int K1 = w1.cols_k; // 768
    const int N1 = w1.rows_n; // 4096 == w2.cols_k
    const int N2 = w2.rows_n; // 768
    const int nth = std::max(1, n_threads);

    // 1. Rotate & quantize input x [M, 768] once
    Fitq2A8Activations a8_in;
    fitq2_quantize_activations_a8(x_latent_f32, M, K1, w1.rot_in, w1.suh_bits, a8_in, M >= 2);

    // 2. Allocate intermediate buffer & pre-initialize w2's A8 workspace so each thread fuses
    //    w1 output Hadamard + svh1 -> clamped_relu2 -> w2 suh2 + Hadamard + A8 quantize directly in L1D!
    std::vector<float> y1_buf(static_cast<size_t>(M) * N1);
    const int B2 = choose_a8_block(N1, w2.rot_in);
    const int n_blk2 = N1 / B2;

    Fitq2A8Activations a8_mid;
    a8_mid.M = M;
    a8_mid.K = N1;
    a8_mid.a8_block = B2;
    a8_mid.blocks_per_row = n_blk2;
    a8_mid.q8_linear.resize(static_cast<size_t>(M) * N1);
    a8_mid.sx.resize(static_cast<size_t>(M) * n_blk2);
    a8_mid.sum_a.resize(static_cast<size_t>(M) * n_blk2);

    auto run_w1_and_fuse_relu2_a8 = [&](int ith) {
        if (M == 1) {
            ggml_vec_dot_fitq2_q8_usdot(w1, a8_in, y1_buf.data(), ith, nth);
        } else {
            ggml_gemm_fitq2_q8_usmmla(w1, a8_in, y1_buf.data(), ith, nth);
        }

        int nt_begin = 0, nt_end = 0;
        partition_output_tiles(w1, ith, nth, nt_begin, nt_end);
        const int r_begin = nt_begin * 16;
        const int r_end   = nt_end * 16;
        if (r_begin >= r_end) return;

        // Fused L1D pass over this thread's disjoint [r_begin, r_end) blocks (multiples of 128):
        // clamped_relu2(x) = max(0, cap * tanh(x / cap))^2 -> w2 suh2 -> w2 Hadamard -> w2 A8 quantize!
        const float inv_cap = (relu2_cap > 0.0f) ? (1.0f / relu2_cap) : 0.0f;
        alignas(16) float blk_buf[128];

        for (int m = 0; m < M; ++m) {
            const float* y1_row = y1_buf.data() + static_cast<size_t>(m) * N1;
            int8_t* q2_row = a8_mid.q8_linear.data() + static_cast<size_t>(m) * N1;

            for (int r0 = r_begin; r0 < r_end; r0 += B2) {
                const int b = r0 / B2;
                for (int j = 0; j < B2; ++j) {
                    const float x = y1_row[r0 + j];
                    float act = 0.0f;
                    if (x > 0.0f) {
                        const float v = (relu2_cap > 0.0f) ? (relu2_cap * std::tanh(x * inv_cap)) : x;
                        act = v * v;
                    }
                    blk_buf[j] = (w2.suh_bits && read_bit(w2.suh_bits, r0 + j)) ? -act : act;
                }
                if (w2.rot_in > 1) {
                    for (int sub = 0; sub < B2; sub += w2.rot_in) {
                        fitq2_hadamard_inplace_f32(blk_buf + sub, w2.rot_in);
                    }
                }
#if defined(__aarch64__) || defined(_M_ARM64)
                if (ggml_fitq2_cpu_has_dotprod() && (B2 % 16) == 0) {
                    quantize_block_neon_a8(
                        blk_buf, B2,
                        q2_row + r0,
                        &a8_mid.sx[static_cast<size_t>(m) * n_blk2 + b],
                        &a8_mid.sum_a[static_cast<size_t>(m) * n_blk2 + b]);
                    continue;
                }
#endif
                quantize_block_scalar_a8(
                    blk_buf, B2,
                    q2_row + r0,
                    &a8_mid.sx[static_cast<size_t>(m) * n_blk2 + b],
                    &a8_mid.sum_a[static_cast<size_t>(m) * n_blk2 + b]);
            }
        }
    };

    if (nth == 1) {
        run_w1_and_fuse_relu2_a8(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nth - 1));
        for (int t = 1; t < nth; ++t) pool.emplace_back(run_w1_and_fuse_relu2_a8, t);
        run_w1_and_fuse_relu2_a8(0);
        for (auto& th : pool) th.join();
    }

    if (M >= 2) {
        pack_mm2x8_microtiles(a8_mid);
    }

    // 3. Stage 2: w2 [768, 4096]
    std::vector<float> y2_tmp;
    float* y2_out = (!accumulate_into_dst && routing_scale == 1.0f) ? dst_latent_f32 : nullptr;
    if (!y2_out) {
        y2_tmp.resize(static_cast<size_t>(M) * N2);
        y2_out = y2_tmp.data();
    }

    auto run_w2 = [&](int ith) {
        if (M == 1) {
            ggml_vec_dot_fitq2_q8_usdot(w2, a8_mid, y2_out, ith, nth);
        } else {
            ggml_gemm_fitq2_q8_usmmla(w2, a8_mid, y2_out, ith, nth);
        }
    };

    if (nth == 1) {
        run_w2(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nth - 1));
        for (int t = 1; t < nth; ++t) pool.emplace_back(run_w2, t);
        run_w2(0);
        for (auto& th : pool) th.join();
    }

    if (y2_out != dst_latent_f32) {
        const size_t total = static_cast<size_t>(M) * N2;
        if (accumulate_into_dst) {
            for (size_t i = 0; i < total; ++i) dst_latent_f32[i] += routing_scale * y2_out[i];
        } else {
            for (size_t i = 0; i < total; ++i) dst_latent_f32[i] = routing_scale * y2_out[i];
        }
    }
}

void hadamard_fp64_inplace(double* x, int B) {
    if (B <= 1) return;
    for (int h = 1; h < B; h <<= 1) {
        for (int i = 0; i < B; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                const double u = x[j];
                const double v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(B));
    for (int i = 0; i < B; ++i) x[i] *= inv_sqrt;
}

void fitq2_dequantize_matrix_fp64(const Fitq2SnapMatrixView& mat, double* out_w_nk_f64) {
    const int N = mat.rows_n;
    const int K = mat.cols_k;
    const int nt_total = N / 16;
    const int kt_total = K / 16;
    const int W = mat.words_per_tile;
    const double centre = 0.5 * static_cast<double>(mat.centre_x2);
    const double unit = static_cast<double>(mat.unit);
    uint8_t q256[256];

    // 1. Reconstruct rotated W_tilde [N, K] in FP64
    for (int nt = 0; nt < nt_total; ++nt) {
        for (int kt = 0; kt < kt_total; ++kt) {
            const uint32_t* tw = mat.tiles_u32 + (static_cast<size_t>(nt) * kt_total + kt) * W;
            fitq2::decode_tile_u8(mat.code_id, tw, q256);
            for (int f = 0; f < 16; ++f) {
                const int r = nt * 16 + f;
                const double row_scale = unit * static_cast<double>(mat.srow_f32[r]);
                for (int k = 0; k < 16; ++k) {
                    const int c = kt * 16 + k;
                    out_w_nk_f64[static_cast<size_t>(r) * K + c] = (static_cast<double>(q256[16 * f + k]) - centre) * row_scale;
                }
            }
        }
    }

    // 2. Unrotate input axis (right-multiply by H_{rot_in} * diag(suh))
    if (mat.rot_in > 1 || mat.suh_bits) {
        for (int r = 0; r < N; ++r) {
            double* row = out_w_nk_f64 + static_cast<size_t>(r) * K;
            if (mat.rot_in > 1) {
                for (int c0 = 0; c0 < K; c0 += mat.rot_in) {
                    hadamard_fp64_inplace(row + c0, mat.rot_in);
                }
            }
            if (mat.suh_bits) {
                for (int c = 0; c < K; ++c) {
                    if (read_bit(mat.suh_bits, c)) row[c] = -row[c];
                }
            }
        }
    }

    // 3. Unrotate output axis (left-multiply by diag(svh) * H_{rot_out})
    if (mat.rot_out > 1 || mat.svh_bits || mat.svh_zero) {
        std::vector<double> col(static_cast<size_t>(N));
        for (int c = 0; c < K; ++c) {
            for (int r = 0; r < N; ++r) col[r] = out_w_nk_f64[static_cast<size_t>(r) * K + c];
            if (mat.rot_out > 1) {
                for (int r0 = 0; r0 < N; r0 += mat.rot_out) {
                    hadamard_fp64_inplace(col.data() + r0, mat.rot_out);
                }
            }
            for (int r = 0; r < N; ++r) {
                double v = col[r];
                if (mat.svh_zero && read_bit(mat.svh_zero, r)) {
                    v = 0.0;
                } else if (mat.svh_bits && read_bit(mat.svh_bits, r)) {
                    v = -v;
                }
                out_w_nk_f64[static_cast<size_t>(r) * K + c] = v;
            }
        }
    }
}

} // namespace ggml_fitq2

extern "C" bool ggml_fitq2_dequant_group128_f32(
    const void* ftq2_blob,
    size_t blob_bytes,
    int group128,
    float* dst_128xK) {

    if (!ftq2_blob || !dst_128xK || group128 < 0) return false;
    Fitq2SnapMatrixView mat{};
    if (!fitq2_snap_validate_matrix_slab(ftq2_blob, blob_bytes, &mat)) return false;
    if ((mat.rows_n % 128) != 0 || group128 >= mat.rows_n / 128) return false;
    if (mat.rot_out > 128 || (128 % mat.rot_out) != 0) return false;

    const int K = mat.cols_k;
    const int kt_total = K / 16;
    const int W = mat.words_per_tile;
    const int r_base = group128 * 128;
    const int nt_base = group128 * 8;
    const double centre = 0.5 * static_cast<double>(mat.centre_x2);
    const double unit = static_cast<double>(mat.unit);
    uint8_t q256[256];

    std::vector<double> tmp(static_cast<size_t>(128) * static_cast<size_t>(K));

    // 1. Decode the 8 x (K/16) tiles belonging to this 128-row output group into FP64
    for (int ntl = 0; ntl < 8; ++ntl) {
        const int nt = nt_base + ntl;
        for (int kt = 0; kt < kt_total; ++kt) {
            const uint32_t* tw = mat.tiles_u32 + (static_cast<size_t>(nt) * kt_total + kt) * W;
            fitq2::decode_tile_u8(mat.code_id, tw, q256);
            for (int f = 0; f < 16; ++f) {
                const int rl = ntl * 16 + f;
                const int r = r_base + rl;
                const double row_scale = unit * static_cast<double>(mat.srow_f32[r]);
                double* row_dst = tmp.data() + static_cast<size_t>(rl) * K + kt * 16;
                for (int k = 0; k < 16; ++k) {
                    row_dst[k] = (static_cast<double>(q256[16 * f + k]) - centre) * row_scale;
                }
            }
        }
    }

    // 2. Unrotate input axis (right-multiply by H_{rot_in} * diag(suh))
    if (mat.rot_in > 1 || mat.suh_bits) {
        for (int rl = 0; rl < 128; ++rl) {
            double* row = tmp.data() + static_cast<size_t>(rl) * K;
            if (mat.rot_in > 1) {
                for (int c0 = 0; c0 < K; c0 += mat.rot_in) {
                    ggml_fitq2::hadamard_fp64_inplace(row + c0, mat.rot_in);
                }
            }
            if (mat.suh_bits) {
                for (int c = 0; c < K; ++c) {
                    if (read_bit(mat.suh_bits, c)) row[c] = -row[c];
                }
            }
        }
    }

    // 3. Unrotate output axis within this 128-row group and write FP32
    double col[128];
    for (int c = 0; c < K; ++c) {
        for (int rl = 0; rl < 128; ++rl) {
            col[rl] = tmp[static_cast<size_t>(rl) * K + c];
        }
        if (mat.rot_out > 1) {
            for (int r0 = 0; r0 < 128; r0 += mat.rot_out) {
                ggml_fitq2::hadamard_fp64_inplace(col + r0, mat.rot_out);
            }
        }
        for (int rl = 0; rl < 128; ++rl) {
            const int r = r_base + rl;
            double v = col[rl];
            if (mat.svh_zero && read_bit(mat.svh_zero, r)) {
                v = 0.0;
            } else if (mat.svh_bits && read_bit(mat.svh_bits, r)) {
                v = -v;
            }
            dst_128xK[static_cast<size_t>(rl) * K + c] = static_cast<float>(v);
        }
    }
    return true;
}

#define FITQG_MAGIC 0x47515446u
struct FitqgHeader { uint32_t magic, version, count; uint32_t reserved; };
extern "C" void ggml_barrier(struct ggml_threadpool * tp);

bool ggml_fitq2_compute_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!params || !dst) return false;
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    if (!w || !x || x->type != GGML_TYPE_F32) return false;
    const bool prof0 = (params->ith == 0 && snapfit_profile_enabled());
    thread_local ggml_fitq2::Fitq2A8Activations tl_a8;
    if (dst->op == GGML_OP_MUL_MAT) {
        if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
            return false;
        }
        Fitq2SnapMatrixView view{};
        if (!fitq2_snap_validate_matrix_slab(w->data, ggml_nbytes(w), &view)) return false;
        const int M = int(x->ne[1]);
        const int N = view.rows_n;
        const int K = view.cols_k;
        if (x->ne[0] != K || dst->ne[0] != N || dst->ne[1] != M || M < 1) return false;
        if (x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
        if ((x->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0) return false;
        const size_t x_stride = x->nb[1] / sizeof(float);
        const size_t y_stride = dst->nb[1] / sizeof(float);
        const float * x_ptr = static_cast<const float *>(x->data);
        float * dst_ptr = static_cast<float *>(dst->data);
        const bool reorder_24x3 = (view.flags & FITQ2_FLAG_REORDER_DELTANET_24x3) != 0;
        if (reorder_24x3 && (N % 72) != 0) return false;

        if (M <= 8 && !reorder_24x3 && y_stride == size_t(N)) {
            const uint64_t tp0 = prof0 ? snapfit_profile_now_ns() : 0;
            ggml_fitq2::fitq2_prepare_activations_a8(M, K, view.rot_in, tl_a8, M >= 2);
            ggml_fitq2::fitq2_quantize_activations_a8_rows(
                x_ptr, x_stride, M, K, view.rot_in, view.suh_bits, tl_a8, 0, M, M >= 2);
            const uint64_t tk0 = prof0 ? snapfit_profile_now_ns() : 0;
            if (prof0) snapfit_profile_fitq2_pack(x_ptr, M, K, view.rot_in, view.suh_bits, tk0 - tp0);
            if (M == 1) {
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(view, tl_a8, dst_ptr, params->ith, params->nth);
            } else {
                ggml_fitq2::ggml_gemm_fitq2_q8_usmmla(view, tl_a8, dst_ptr, params->ith, params->nth);
            }
            if (prof0) {
                snapfit_profile_fitq2_kernel(M, false, snapfit_profile_now_ns() - tk0);
                snapfit_profile_set_node_tag(SF_PROF_TAG_FITQ2_DENSE);
            }
            return true;
        }

        const bool need_scratch = reorder_24x3 || (y_stride != size_t(N));
        const bool build_mm2x8 = (M >= 2);
        static ggml_fitq2::Fitq2A8Activations g_dense_a8;
        static std::vector<float> g_reorder_y;
        thread_local std::vector<float> tl_reorder_y;

        const uint64_t tp0 = prof0 ? snapfit_profile_now_ns() : 0;
        if (M > 8) {
            if (params->ith == 0) {
                ggml_fitq2::fitq2_prepare_activations_a8(M, K, view.rot_in, g_dense_a8, build_mm2x8);
                if (need_scratch) {
                    g_reorder_y.resize(size_t(M) * size_t(N));
                }
            }
            if (params->nth > 1) ggml_barrier(params->threadpool);
            const int m_pairs = g_dense_a8.m_pairs;
            const int mp0 = (params->ith * m_pairs) / params->nth;
            const int mp1 = ((params->ith + 1) * m_pairs) / params->nth;
            if (mp0 < mp1) {
                ggml_fitq2::fitq2_quantize_activations_a8_rows(
                    x_ptr, x_stride, M, K, view.rot_in, view.suh_bits,
                    g_dense_a8, 2 * mp0, std::min(M, 2 * mp1), build_mm2x8);
            }
            if (params->nth > 1) ggml_barrier(params->threadpool);
        } else {
            ggml_fitq2::fitq2_prepare_activations_a8(M, K, view.rot_in, tl_a8, build_mm2x8);
            ggml_fitq2::fitq2_quantize_activations_a8_rows(
                x_ptr, x_stride, M, K, view.rot_in, view.suh_bits, tl_a8, 0, M, build_mm2x8);
            if (need_scratch) {
                tl_reorder_y.resize(size_t(M) * size_t(N));
            }
        }
        const uint64_t tk0 = prof0 ? snapfit_profile_now_ns() : 0;
        if (prof0) snapfit_profile_fitq2_pack(x_ptr, M, K, view.rot_in, view.suh_bits, tk0 - tp0);

        const ggml_fitq2::Fitq2A8Activations & a8_ref = (M > 8) ? g_dense_a8 : tl_a8;
        const int nt_total = N / 16;
        const int group_tiles = (view.rot_out >= 16) ? (view.rot_out / 16) : 1;
        const int n_groups = nt_total / group_tiles;
        const int g0 = (params->ith * n_groups) / params->nth;
        const int g1 = ((params->ith + 1) * n_groups) / params->nth;
        const int nt_begin = g0 * group_tiles;
        const int nt_end   = g1 * group_tiles;

        if (!need_scratch) {
            if (nt_begin < nt_end) {
                if (M == 1) {
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, a8_ref, dst_ptr, nt_begin, nt_end);
                } else {
                    ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(view, a8_ref, dst_ptr, nt_begin, nt_end);
                }
            }
            if (prof0) snapfit_profile_fitq2_kernel(M, false, snapfit_profile_now_ns() - tk0);
        } else {
            float * tmp_y = (M > 8) ? g_reorder_y.data() : tl_reorder_y.data();
            if (nt_begin < nt_end) {
                if (M == 1) {
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, a8_ref, tmp_y, nt_begin, nt_end);
                } else {
                    ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(view, a8_ref, tmp_y, nt_begin, nt_end);
                }
                const uint64_t tr0 = prof0 ? snapfit_profile_now_ns() : 0;
                if (prof0) snapfit_profile_fitq2_kernel(M, false, tr0 - tk0);
                const int r_begin = nt_begin * 16;
                const int r_end   = nt_end * 16;
                if (reorder_24x3) {
                    const int block = N / 72;
                    for (int m = 0; m < M; ++m) {
                        const float * src_row = tmp_y + size_t(m) * size_t(N);
                        float * dst_row = dst_ptr + size_t(m) * y_stride;
                        for (int r = r_begin; r < r_end; r += block) {
                            const int c_in = r / block;
                            const int c_out = (c_in % 3) * 24 + (c_in / 3);
                            std::memcpy(dst_row + size_t(c_out) * size_t(block), src_row + r, size_t(block) * sizeof(float));
                        }
                    }
                } else {
                    const size_t copy_floats = size_t(r_end - r_begin);
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(
                            dst_ptr + size_t(m) * y_stride + r_begin,
                            tmp_y + size_t(m) * size_t(N) + r_begin,
                            copy_floats * sizeof(float));
                    }
                }
                if (prof0) snapfit_profile_fitq2_kernel(M, true, snapfit_profile_now_ns() - tr0);
            }
        }
        if (M > 8 && params->nth > 1) {
            ggml_barrier(params->threadpool);
        }
        if (prof0) snapfit_profile_set_node_tag(SF_PROF_TAG_FITQ2_DENSE);
        return true;
    }
    if (dst->op != GGML_OP_MUL_MAT_ID || w->ne[2] < 1 || w->ne[3] != 1 ||
        x->ne[0] != w->ne[0] || dst->ne[0] != w->ne[1]) return false;
    const ggml_tensor * ids = dst->src[2];
    const int64_t n_ids = ids->ne[0], n_tok = ids->ne[1];
    // FITQ2 slabs carry the physical 4 KiB O_DIRECT stride in their header;
    // GGML's IQ row-size is only an allocation envelope and is not the slab
    // stride used by the packer.
    if (x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    const uint8_t * base = static_cast<const uint8_t *>(w->data);
    if (ggml_nbytes(w) < 4096 || *reinterpret_cast<const uint32_t *>(base) != FITQG_MAGIC) return false;
    const auto * gh = reinterpret_cast<const FitqgHeader *>(base);
    if (gh->version != 1 || gh->count != uint32_t(w->ne[2])) return false;
    const uint32_t * offsets = reinterpret_cast<const uint32_t *>(base + 12);
    const size_t table_end = 16 + size_t(gh->count + 1) * sizeof(uint32_t);
    if (table_end > 4096 || offsets[0] != 4096 || offsets[gh->count] > ggml_nbytes(w)) return false;

    if (prof0) snapfit_profile_set_node_tag(SF_PROF_TAG_FITQ2_EXP);
    thread_local std::vector<float> tl_x, tl_y;
    thread_local std::vector<int32_t> tl_counts, tl_offsets, tl_fill, tl_active;
    thread_local std::vector<uint32_t> tl_jobs;

    if (n_tok == 1 && (w->ne[1] % 128) == 0 && n_ids > 0 && n_ids <= 64) {
        Fitq2SnapMatrixView views[64];
        int32_t eids[64];
        bool split_ok = true;
        for (int64_t ie = 0; ie < n_ids; ++ie) {
            const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0]);
            eids[ie] = eid;
            if (eid < 0 || uint32_t(eid) >= gh->count) continue;
            if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
            const uint8_t * slab = base + offsets[eid];
            const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
            if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &views[ie]) ||
                views[ie].cols_k != w->ne[0] || views[ie].rows_n != w->ne[1]) {
                return false;
            }
            const int rot = std::max(1, views[ie].rot_out);
            if (rot > 128 || (128 % rot) != 0) split_ok = false;
        }
        if (split_ok) {
            const int64_t n_groups = w->ne[1] / 128;
            const int64_t total_groups = n_ids * n_groups;
            const int64_t g0 = (int64_t(params->ith) * total_groups) / params->nth;
            const int64_t g1 = (int64_t(params->ith + 1) * total_groups) / params->nth;
            if (g0 < g1) {
                const int64_t ie_begin = g0 / n_groups;
                const int64_t ie_end = (g1 - 1) / n_groups;
                for (int64_t ie = ie_begin; ie <= ie_end; ++ie) {
                    const int64_t lg0 = (ie == ie_begin) ? (g0 % n_groups) : 0;
                    const int64_t lg1 = (ie == ie_end) ? (((g1 - 1) % n_groups) + 1) : n_groups;
                    float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1]);
                    if (eids[ie] < 0 || uint32_t(eids[ie]) >= gh->count) {
                        std::memset(y + lg0 * 128, 0, size_t(lg1 - lg0) * 128 * sizeof(float));
                        continue;
                    }
                    const Fitq2SnapMatrixView & view = views[ie];
                    const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1];
                    const uint64_t tp0 = prof0 ? snapfit_profile_now_ns() : 0;
                    ggml_fitq2::fitq2_quantize_activations_a8(
                        reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
                    const uint64_t tk0 = prof0 ? snapfit_profile_now_ns() : 0;
                    if (prof0) snapfit_profile_fitq2_pack(xp_bytes, 1, view.cols_k, view.rot_in, view.suh_bits, tk0 - tp0);
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, tl_a8, y, int(lg0 * 8), int(lg1 * 8));
                    if (prof0) snapfit_profile_fitq2_kernel(1, false, snapfit_profile_now_ns() - tk0);
                }
            }
            return true;
        }
    }

    const int64_t jobs = n_tok * n_ids;
    const int K = int(w->ne[0]), N = int(w->ne[1]);

    // Deduplicate MoE expert routing setup on ith==0 when nth > 1, and balance uneven
    // expert sizes via atomic active-expert work stealing when tile splitting is not used.
    static std::vector<int32_t> s_counts, s_offsets, s_fill, s_active;
    static std::vector<uint32_t> s_jobs;
    static Fitq2SnapMatrixView s_views[32];
    static bool s_split_ok = false;
    static bool s_valid_ok = true;
    static std::atomic<size_t> s_next_ai{0};

    std::vector<int32_t> * p_counts = &tl_counts;
    std::vector<int32_t> * p_offsets = &tl_offsets;
    std::vector<int32_t> * p_active = &tl_active;
    std::vector<uint32_t> * p_jobs = &tl_jobs;
    Fitq2SnapMatrixView local_views[32];
    Fitq2SnapMatrixView * p_views = local_views;
    bool split_ok = false;

    if (params->nth > 1) {
        if (params->ith == 0) {
            s_counts.assign(gh->count, 0);
            uint32_t valid_jobs = 0;
            for (int64_t job = 0; job < jobs; ++job) {
                const int64_t it = job / n_ids, ie = job % n_ids;
                const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
                if (eid < 0 || uint32_t(eid) >= gh->count) {
                    float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                    std::memset(y, 0, size_t(dst->ne[0]) * sizeof(float));
                } else {
                    s_counts[uint32_t(eid)] += 1;
                    valid_jobs += 1;
                }
            }
            s_active.clear();
            for (uint32_t e = 0; e < gh->count; ++e) {
                if (s_counts[e] > 0) s_active.push_back(int32_t(e));
            }
            std::sort(s_active.begin(), s_active.end(), [&](int32_t a, int32_t b) {
                const int32_t ca = s_counts[uint32_t(a)], cb = s_counts[uint32_t(b)];
                return (ca != cb) ? (ca > cb) : (a < b);
            });
            s_offsets.resize(gh->count);
            s_fill.resize(gh->count);
            int32_t prefix = 0;
            for (int32_t eid : s_active) {
                s_offsets[uint32_t(eid)] = prefix;
                s_fill[uint32_t(eid)] = prefix;
                prefix += s_counts[uint32_t(eid)];
            }
            s_jobs.resize(valid_jobs);
            for (int64_t job = 0; job < jobs; ++job) {
                const int64_t it = job / n_ids, ie = job % n_ids;
                const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
                if (eid >= 0 && uint32_t(eid) < gh->count) {
                    s_jobs[size_t(s_fill[uint32_t(eid)]++)] = uint32_t(job);
                }
            }
            s_valid_ok = true;
            s_split_ok = (!s_active.empty() && s_active.size() < 32 && (N % 128) == 0);
            if (s_split_ok) {
                for (size_t ai = 0; ai < s_active.size(); ++ai) {
                    const uint32_t eid = uint32_t(s_active[ai]);
                    if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) {
                        s_valid_ok = false;
                        break;
                    }
                    const uint8_t * slab = base + offsets[eid];
                    const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
                    if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &s_views[ai]) ||
                        s_views[ai].cols_k != K || s_views[ai].rows_n != N) {
                        s_valid_ok = false;
                        break;
                    }
                    const int rot = std::max(1, s_views[ai].rot_out);
                    if (rot > 128 || (128 % rot) != 0) s_split_ok = false;
                }
            }
            s_next_ai.store(0, std::memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
        if (!s_valid_ok) return false;
        p_counts = &s_counts;
        p_offsets = &s_offsets;
        p_active = &s_active;
        p_jobs = &s_jobs;
        p_views = s_views;
        split_ok = s_split_ok;
    } else {
        tl_counts.assign(gh->count, 0);
        uint32_t valid_jobs = 0;
        for (int64_t job = 0; job < jobs; ++job) {
            const int64_t it = job / n_ids, ie = job % n_ids;
            const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
            if (eid < 0 || uint32_t(eid) >= gh->count) {
                float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                std::memset(y, 0, size_t(dst->ne[0]) * sizeof(float));
            } else {
                tl_counts[uint32_t(eid)] += 1;
                valid_jobs += 1;
            }
        }
        tl_active.clear();
        for (uint32_t e = 0; e < gh->count; ++e) {
            if (tl_counts[e] > 0) tl_active.push_back(int32_t(e));
        }
        std::sort(tl_active.begin(), tl_active.end(), [&](int32_t a, int32_t b) {
            const int32_t ca = tl_counts[uint32_t(a)], cb = tl_counts[uint32_t(b)];
            return (ca != cb) ? (ca > cb) : (a < b);
        });
        tl_offsets.resize(gh->count);
        tl_fill.resize(gh->count);
        int32_t prefix = 0;
        for (int32_t eid : tl_active) {
            tl_offsets[uint32_t(eid)] = prefix;
            tl_fill[uint32_t(eid)] = prefix;
            prefix += tl_counts[uint32_t(eid)];
        }
        tl_jobs.resize(valid_jobs);
        for (int64_t job = 0; job < jobs; ++job) {
            const int64_t it = job / n_ids, ie = job % n_ids;
            const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
            if (eid >= 0 && uint32_t(eid) < gh->count) {
                tl_jobs[size_t(tl_fill[uint32_t(eid)]++)] = uint32_t(job);
            }
        }
        split_ok = (!tl_active.empty() && tl_active.size() < 32 && (N % 128) == 0);
        if (split_ok) {
            for (size_t ai = 0; ai < tl_active.size(); ++ai) {
                const uint32_t eid = uint32_t(tl_active[ai]);
                if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
                const uint8_t * slab = base + offsets[eid];
                const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
                if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &local_views[ai]) ||
                    local_views[ai].cols_k != K || local_views[ai].rows_n != N) return false;
                const int rot = std::max(1, local_views[ai].rot_out);
                if (rot > 128 || (128 % rot) != 0) split_ok = false;
            }
        }
    }

    const auto & g_counts = *p_counts;
    const auto & g_offsets = *p_offsets;
    const auto & g_active = *p_active;
    const auto & g_jobs = *p_jobs;

    if (split_ok) {
        const int64_t n_groups = N / 128;
        const int64_t total_groups = int64_t(g_active.size()) * n_groups;
        const int64_t g0 = (int64_t(params->ith) * total_groups) / params->nth;
        const int64_t g1 = (int64_t(params->ith + 1) * total_groups) / params->nth;
        if (g0 < g1) {
            const int64_t ae_begin = g0 / n_groups;
            const int64_t ae_end = (g1 - 1) / n_groups;
            for (int64_t ae = ae_begin; ae <= ae_end; ++ae) {
                const int64_t lg0 = (ae == ae_begin) ? (g0 % n_groups) : 0;
                const int64_t lg1 = (ae == ae_end) ? (((g1 - 1) % n_groups) + 1) : n_groups;
                const uint32_t eid = uint32_t(g_active[size_t(ae)]);
                const int M_e = g_counts[eid];
                const int32_t base_pos = g_offsets[eid];
                const Fitq2SnapMatrixView & view = p_views[size_t(ae)];
                if (M_e == 1) {
                    const int64_t job = g_jobs[size_t(base_pos)];
                    const int64_t it = job / n_ids, ie = job % n_ids;
                    const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                    float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                    const uint64_t tp0 = prof0 ? snapfit_profile_now_ns() : 0;
                    ggml_fitq2::fitq2_quantize_activations_a8(
                        reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
                    const uint64_t tk0 = prof0 ? snapfit_profile_now_ns() : 0;
                    if (prof0) snapfit_profile_fitq2_pack(xp_bytes, 1, view.cols_k, view.rot_in, view.suh_bits, tk0 - tp0);
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, tl_a8, y, int(lg0 * 8), int(lg1 * 8));
                    if (prof0) snapfit_profile_fitq2_kernel(1, false, snapfit_profile_now_ns() - tk0);
                } else {
                    tl_x.resize(size_t(M_e) * size_t(K));
                    tl_y.resize(size_t(M_e) * size_t(N));
                    for (int m = 0; m < M_e; ++m) {
                        const int64_t job = g_jobs[size_t(base_pos + m)];
                        const int64_t it = job / n_ids, ie = job % n_ids;
                        const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                        std::memcpy(tl_x.data() + size_t(m) * size_t(K), xp_bytes, size_t(K) * sizeof(float));
                    }
                    const uint64_t tp0 = prof0 ? snapfit_profile_now_ns() : 0;
                    ggml_fitq2::fitq2_quantize_activations_a8(
                        tl_x.data(), M_e, view.cols_k, view.rot_in, view.suh_bits, tl_a8, true);
                    const uint64_t tk0 = prof0 ? snapfit_profile_now_ns() : 0;
                    if (prof0) snapfit_profile_fitq2_pack(tl_x.data(), M_e, view.cols_k, view.rot_in, view.suh_bits, tk0 - tp0);
                    ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(view, tl_a8, tl_y.data(), int(lg0 * 8), int(lg1 * 8));
                    if (prof0) snapfit_profile_fitq2_kernel(M_e, false, snapfit_profile_now_ns() - tk0);
                    const size_t row_off = size_t(lg0) * 128u;
                    const size_t copy_floats = size_t(lg1 - lg0) * 128u;
                    for (int m = 0; m < M_e; ++m) {
                        const int64_t job = g_jobs[size_t(base_pos + m)];
                        const int64_t it = job / n_ids, ie = job % n_ids;
                        float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                        std::memcpy(y + row_off, tl_y.data() + size_t(m) * size_t(N) + row_off, copy_floats * sizeof(float));
                    }
                }
            }
        }
        return true;
    }

    auto next_ai = [&]() -> size_t {
        if (params->nth > 1) return s_next_ai.fetch_add(1, std::memory_order_relaxed);
        static thread_local size_t tl_ai = 0;
        return tl_ai++;
    };
    if (params->nth == 1) {
        for (size_t ai = 0; ai < g_active.size(); ++ai) {
            const uint32_t eid = uint32_t(g_active[ai]);
            const int M_e = g_counts[eid];
            if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
            const uint8_t * slab = base + offsets[eid];
            const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
            Fitq2SnapMatrixView view{};
            if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &view) || view.cols_k != K || view.rows_n != N) return false;
            const int32_t base_pos = g_offsets[eid];
            if (M_e == 1) {
                const int64_t job = g_jobs[size_t(base_pos)];
                const int64_t it = job / n_ids, ie = job % n_ids;
                const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                ggml_fitq2::fitq2_quantize_activations_a8(
                    reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(view, tl_a8, y, 0, 1);
                continue;
            }
            tl_x.resize(size_t(M_e) * size_t(K));
            tl_y.resize(size_t(M_e) * size_t(N));
            for (int m = 0; m < M_e; ++m) {
                const int64_t job = g_jobs[size_t(base_pos + m)];
                const int64_t it = job / n_ids, ie = job % n_ids;
                const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                std::memcpy(tl_x.data() + size_t(m) * size_t(K), xp_bytes, size_t(K) * sizeof(float));
            }
            ggml_fitq2::ggml_mul_mat_fitq2_f32(view, tl_x.data(), M_e, tl_y.data(), &tl_a8, 0, 1);
            for (int m = 0; m < M_e; ++m) {
                const int64_t job = g_jobs[size_t(base_pos + m)];
                const int64_t it = job / n_ids, ie = job % n_ids;
                float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                std::memcpy(y, tl_y.data() + size_t(m) * size_t(N), size_t(N) * sizeof(float));
            }
        }
        return true;
    }

    (void)next_ai;
    for (size_t ai = s_next_ai.fetch_add(1, std::memory_order_relaxed);
         ai < g_active.size();
         ai = s_next_ai.fetch_add(1, std::memory_order_relaxed)) {
        const uint32_t eid = uint32_t(g_active[ai]);
        const int M_e = g_counts[eid];
        if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
        const uint8_t * slab = base + offsets[eid];
        const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
        Fitq2SnapMatrixView view{};
        if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &view) || view.cols_k != K || view.rows_n != N) return false;
        const int32_t base_pos = g_offsets[eid];
        if (M_e == 1) {
            const int64_t job = g_jobs[size_t(base_pos)];
            const int64_t it = job / n_ids, ie = job % n_ids;
            const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
            float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
            ggml_fitq2::fitq2_quantize_activations_a8(
                reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
            ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(view, tl_a8, y, 0, 1);
            continue;
        }
        tl_x.resize(size_t(M_e) * size_t(K));
        tl_y.resize(size_t(M_e) * size_t(N));
        for (int m = 0; m < M_e; ++m) {
            const int64_t job = g_jobs[size_t(base_pos + m)];
            const int64_t it = job / n_ids, ie = job % n_ids;
            const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
            std::memcpy(tl_x.data() + size_t(m) * size_t(K), xp_bytes, size_t(K) * sizeof(float));
        }
        ggml_fitq2::ggml_mul_mat_fitq2_f32(view, tl_x.data(), M_e, tl_y.data(), &tl_a8, 0, 1);
        for (int m = 0; m < M_e; ++m) {
            const int64_t job = g_jobs[size_t(base_pos + m)];
            const int64_t it = job / n_ids, ie = job % n_ids;
            float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
            std::memcpy(y, tl_y.data() + size_t(m) * size_t(N), size_t(N) * sizeof(float));
        }
    }
    return true;
}
