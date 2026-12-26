#!/usr/bin/env python3
"""Apply build8 patches cleanly & idempotently on top of a patched llama.cpp tree.

Covers:
  1A. Vectorized NEON TANH + fused GGML_UNARY_OP_CLAMPED_RELU2 (ggml_clamped_relu2)
      wired into src/llama-graph.cpp (build_ffn & build_moe_ffn LLM_FFN_RELU_SQR).
  1C. SNAPFIT_DRAFT_VOCAB / SNAPFIT_DRAFT_VOCAB_TYPE (default q4_0) using
      ggml_fitq2_dequant_group128_f32 for H_128-rotated FTQ2 output slabs and
      supporting both raw-logits scatter and backend sampling.
  1D. src/models/inkling2.cpp fallback to separate ffn_gate_exps + ffn_up_exps
      when ffn_gate_up_exps is absent (native FTQG Inkling-2-Mini).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path.home() / "ip609-build.6BtgjA"


def replace_once(path: Path, old: str, new: str, marker: str) -> None:
    text = path.read_text()
    if marker in text:
        print(f"skip (already present): {path.relative_to(ROOT)} [{marker[:40]}]")
        return
    if old not in text:
        raise RuntimeError(f"Anchor not found in {path}: {old[:120]!r}")
    path.write_text(text.replace(old, new, 1))
    print(f"patched: {path.relative_to(ROOT)} [{marker[:40]}]")


# ---------------------------------------------------------------------------
# 1A. GGML_UNARY_OP_CLAMPED_RELU2 + vectorized NEON TANH
# ---------------------------------------------------------------------------
def patch_clamped_relu2() -> None:
    # ggml/include/ggml.h
    p_h = ROOT / "ggml/include/ggml.h"
    replace_once(
        p_h,
        "        GGML_UNARY_OP_TRUNC,\n\n        GGML_UNARY_OP_COUNT,",
        "        GGML_UNARY_OP_TRUNC,\n        GGML_UNARY_OP_CLAMPED_RELU2,\n\n        GGML_UNARY_OP_COUNT,",
        "GGML_UNARY_OP_CLAMPED_RELU2,",
    )
    replace_once(
        p_h,
        "    GGML_API struct ggml_tensor * ggml_relu_inplace(\n"
        "            struct ggml_context * ctx,\n"
        "            struct ggml_tensor  * a);\n",
        "    GGML_API struct ggml_tensor * ggml_relu_inplace(\n"
        "            struct ggml_context * ctx,\n"
        "            struct ggml_tensor  * a);\n\n"
        "    GGML_API struct ggml_tensor * ggml_clamped_relu2(\n"
        "            struct ggml_context * ctx,\n"
        "            struct ggml_tensor  * a,\n"
        "            float                 limit);\n",
        "ggml_clamped_relu2(",
    )

    # ggml/src/ggml.c
    p_c = ROOT / "ggml/src/ggml.c"
    replace_once(
        p_c,
        '    "TRUNC",\n};\n\nstatic_assert(GGML_UNARY_OP_COUNT == 22, "GGML_UNARY_OP_COUNT != 22");',
        '    "TRUNC",\n    "CLAMPED_RELU2",\n};\n\nstatic_assert(GGML_UNARY_OP_COUNT == 23, "GGML_UNARY_OP_COUNT != 23");',
        '"CLAMPED_RELU2"',
    )
    replace_once(
        p_c,
        "struct ggml_tensor * ggml_relu_inplace(\n"
        "        struct ggml_context * ctx,\n"
        "        struct ggml_tensor  * a) {\n"
        "    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_RELU);\n"
        "}\n",
        "struct ggml_tensor * ggml_relu_inplace(\n"
        "        struct ggml_context * ctx,\n"
        "        struct ggml_tensor  * a) {\n"
        "    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_RELU);\n"
        "}\n\n"
        "// ggml_clamped_relu2: max(0, limit * tanh(x / limit))^2 (or max(0, x)^2 when limit <= 0)\n"
        "struct ggml_tensor * ggml_clamped_relu2(\n"
        "        struct ggml_context * ctx,\n"
        "        struct ggml_tensor  * a,\n"
        "        float                 limit) {\n"
        "    struct ggml_tensor * result = ggml_unary(ctx, a, GGML_UNARY_OP_CLAMPED_RELU2);\n"
        "    ggml_set_op_params_f32(result, 1, limit);\n"
        "    return result;\n"
        "}\n",
        "struct ggml_tensor * ggml_clamped_relu2(",
    )

    # ggml/src/ggml-cpu/ggml-cpu.c (multi-threaded TANH and CLAMPED_RELU2, matching SILU/GELU/XIELU)
    p_cpu = ROOT / "ggml/src/ggml-cpu/ggml-cpu.c"
    replace_once(
        p_cpu,
        "                case GGML_UNARY_OP_TANH:\n",
        "",
        "case GGML_UNARY_OP_CLAMPED_RELU2:\n                case GGML_UNARY_OP_XIELU:",
    )
    replace_once(
        p_cpu,
        "                case GGML_UNARY_OP_XIELU:\n"
        "                    {\n"
        "                        n_tasks = n_threads;\n",
        "                case GGML_UNARY_OP_TANH:\n"
        "                case GGML_UNARY_OP_CLAMPED_RELU2:\n"
        "                case GGML_UNARY_OP_XIELU:\n"
        "                    {\n"
        "                        n_tasks = n_threads;\n",
        "case GGML_UNARY_OP_TANH:\n                case GGML_UNARY_OP_CLAMPED_RELU2:\n                case GGML_UNARY_OP_XIELU:",
    )

    # ggml/src/ggml-cpu/ops.cpp
    p_ops = ROOT / "ggml/src/ggml-cpu/ops.cpp"
    replace_once(
        p_ops,
        "        case GGML_UNARY_OP_RELU:\n"
        "            {\n"
        "                ggml_compute_forward_relu(params, dst);\n"
        "            } break;\n",
        "        case GGML_UNARY_OP_RELU:\n"
        "            {\n"
        "                ggml_compute_forward_relu(params, dst);\n"
        "            } break;\n"
        "        case GGML_UNARY_OP_CLAMPED_RELU2:\n"
        "            {\n"
        "                ggml_compute_forward_clamped_relu2(params, dst);\n"
        "            } break;\n",
        "ggml_compute_forward_clamped_relu2",
    )

    # ggml/src/ggml-cpu/unary-ops.h
    p_uh = ROOT / "ggml/src/ggml-cpu/unary-ops.h"
    replace_once(
        p_uh,
        "void ggml_compute_forward_xielu(const struct ggml_compute_params * params, struct ggml_tensor * dst);\n",
        "void ggml_compute_forward_xielu(const struct ggml_compute_params * params, struct ggml_tensor * dst);\n"
        "void ggml_compute_forward_clamped_relu2(const struct ggml_compute_params * params, struct ggml_tensor * dst);\n",
        "ggml_compute_forward_clamped_relu2",
    )

    # ggml/src/ggml-cpu/unary-ops.cpp (vectorized NEON TANH + fused CLAMPED_RELU2)
    p_uc = ROOT / "ggml/src/ggml-cpu/unary-ops.cpp"
    s_uc = p_uc.read_text()
    if "ggml_compute_forward_clamped_relu2" not in s_uc:
        neon_block = r'''
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

// Fast vectorized exp(t) for t <= 0 (degree-5 minimax polynomial on [-ln2/2, ln2/2], exact IEEE 2^n scaling).
static inline float32x4_t ggml_neon_exp_neg(float32x4_t t) {
    const float32x4_t v_min   = vdupq_n_f32(-87.0f);
    const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t v_ln2lo = vdupq_n_f32(1.4286067653301870e-6f);
    const float32x4_t c1      = vdupq_n_f32(1.0f);
    const float32x4_t c2      = vdupq_n_f32(0.5f);
    const float32x4_t c3      = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4      = vdupq_n_f32(0.0416666679084301f);
    const float32x4_t c5      = vdupq_n_f32(0.008333333767950535f);
    const float32x4_t c6      = vdupq_n_f32(0.0013888889225199819f);

    t = vmaxq_f32(t, v_min);
    const float32x4_t fx = vrndnq_f32(vmulq_f32(t, v_log2e));
    const float32x4_t r  = vfmsq_f32(vfmsq_f32(t, fx, v_ln2hi), fx, v_ln2lo);

    float32x4_t p = vfmaq_f32(c5, r, c6);
    p = vfmaq_f32(c4, r, p);
    p = vfmaq_f32(c3, r, p);
    p = vfmaq_f32(c2, r, p);
    p = vfmaq_f32(c1, r, p);
    p = vfmaq_f32(c1, r, p);

    const int32x4_t n    = vcvtq_s32_f32(fx);
    const int32x4_t pow2 = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2));
    // Underflow clamp: exp(-87) ~ 1.6e-38, if original t <= -87 return 0
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), vcgtq_f32(t, vdupq_n_f32(-87.0f))));
}

// Fast vectorized tanh(x) = sgn(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|)) (~1e-6 max error).
static inline float32x4_t ggml_neon_tanh(float32x4_t x) {
    const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000u);
    const uint32x4_t sign_bits   = vandq_u32(vreinterpretq_u32_f32(x), v_sign_mask);
    const float32x4_t ax         = vabsq_f32(x);
    const float32x4_t v_one      = vdupq_n_f32(1.0f);
    const float32x4_t v_sat      = vdupq_n_f32(9.5f);
    const float32x4_t e          = ggml_neon_exp_neg(vmulq_f32(ax, vdupq_n_f32(-2.0f)));
    const float32x4_t num        = vsubq_f32(v_one, e);
    const float32x4_t den        = vaddq_f32(v_one, e);
    // One Newton-Raphson step on reciprocal for full FP32 accuracy
    float32x4_t inv = vrecpeq_f32(den);
    inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
    float32x4_t y = vmulq_f32(num, inv);
    y = vbslq_f32(vcgeq_f32(ax, v_sat), v_one, y);
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(y), sign_bits));
}

static inline void ggml_vec_tanh_f32_neon(int64_t n, float * y, const float * x) {
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f32(y + i, ggml_neon_tanh(vld1q_f32(x + i)));
    }
    for (; i < n; ++i) {
        y[i] = tanhf(x[i]);
    }
}

static inline void ggml_vec_clamped_relu2_f32_neon(int64_t n, float * y, const float * x, float limit) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    if (limit > 0.0f) {
        const float32x4_t v_lim  = vdupq_n_f32(limit);
        const float32x4_t v_m2l  = vdupq_n_f32(-2.0f / limit);
        const float32x4_t v_one  = vdupq_n_f32(1.0f);
        const float32x4_t v_sat  = vdupq_n_f32(9.5f * limit);
        int64_t i = 0;
        for (; i + 3 < n; i += 4) {
            const float32x4_t vx = vld1q_f32(x + i);
            const uint32x4_t pos = vcgtq_f32(vx, v_zero);
            // Skip exp/recip completely when all 4 lanes are <= 0 (common in NemoChonk MoE FFN)
            if (vmaxvq_u32(pos) == 0u) {
                vst1q_f32(y + i, v_zero);
                continue;
            }
            const float32x4_t e   = ggml_neon_exp_neg(vmulq_f32(vmaxq_f32(vx, v_zero), v_m2l));
            const float32x4_t num = vsubq_f32(v_one, e);
            const float32x4_t den = vaddq_f32(v_one, e);
            float32x4_t inv = vrecpeq_f32(den);
            inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
            inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
            float32x4_t th = vmulq_f32(num, inv);
            th = vbslq_f32(vcgeq_f32(vx, v_sat), v_one, th);
            const float32x4_t v  = vmulq_f32(v_lim, th);
            const float32x4_t v2 = vmulq_f32(v, v);
            vst1q_f32(y + i, vbslq_f32(pos, v2, v_zero));
        }
        for (; i < n; ++i) {
            const float xi = x[i];
            if (xi > 0.0f) {
                const float v = limit * tanhf(xi / limit);
                y[i] = v * v;
            } else {
                y[i] = 0.0f;
            }
        }
    } else {
        int64_t i = 0;
        for (; i + 3 < n; i += 4) {
            const float32x4_t vx = vmaxq_f32(vld1q_f32(x + i), v_zero);
            vst1q_f32(y + i, vmulq_f32(vx, vx));
        }
        for (; i < n; ++i) {
            const float xi = x[i];
            y[i] = (xi > 0.0f) ? (xi * xi) : 0.0f;
        }
    }
}
#endif // __aarch64__
'''
        old_tanh_fn = (
            "void ggml_compute_forward_tanh(const ggml_compute_params * params, ggml_tensor * dst) {\n"
            "    unary_op<op_tanh>(params, dst);\n"
            "}\n"
        )
        new_tanh_fn = (
            "void ggml_compute_forward_tanh(const ggml_compute_params * params, ggml_tensor * dst) {\n"
            "#if defined(__aarch64__) || defined(_M_ARM64)\n"
            "    const ggml_tensor * src0 = dst->src[0];\n"
            "    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&\n"
            "        ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {\n"
            "        GGML_TENSOR_UNARY_OP_LOCALS\n"
            "        GGML_ASSERT(nb0 == sizeof(float) && nb00 == sizeof(float));\n"
            "        const auto [ir0, ir1] = get_thread_range(params, src0);\n"
            "        for (int64_t ir = ir0; ir < ir1; ++ir) {\n"
            "            const int64_t i03 = ir / (ne02 * ne01);\n"
            "            const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;\n"
            "            const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);\n"
            "            float * dst_ptr = (float *) ((char *) dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);\n"
            "            const float * src0_ptr = (const float *) ((const char *) src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);\n"
            "            ggml_vec_tanh_f32_neon(ne0, dst_ptr, src0_ptr);\n"
            "        }\n"
            "        return;\n"
            "    }\n"
            "#endif\n"
            "    unary_op<op_tanh>(params, dst);\n"
            "}\n"
        )
        if old_tanh_fn not in s_uc:
            raise RuntimeError("Could not find ggml_compute_forward_tanh in unary-ops.cpp")
        s_uc = s_uc.replace('#include "unary-ops.h"\n', '#include "unary-ops.h"\n' + neon_block, 1)
        s_uc = s_uc.replace(old_tanh_fn, new_tanh_fn, 1)
        s_uc = s_uc.rstrip() + '''

void ggml_compute_forward_clamped_relu2(const ggml_compute_params * params, ggml_tensor * dst) {
    const float limit = ggml_get_op_params_f32(dst, 1);
#if defined(__aarch64__) || defined(_M_ARM64)
    const ggml_tensor * src0 = dst->src[0];
    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst)) {
        GGML_TENSOR_UNARY_OP_LOCALS
        GGML_ASSERT(nb0 == sizeof(float) && nb00 == sizeof(float));
        const auto [ir0, ir1] = get_thread_range(params, src0);
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t i03 = ir / (ne02 * ne01);
            const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
            const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);
            float * dst_ptr = (float *) ((char *) dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);
            const float * src0_ptr = (const float *) ((const char *) src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
            ggml_vec_clamped_relu2_f32_neon(ne0, dst_ptr, src0_ptr, limit);
        }
        return;
    }
#endif
    const auto clamped_relu2_fn = [limit](float x) -> float {
        if (x <= 0.0f) return 0.0f;
        const float v = (limit > 0.0f) ? (limit * tanhf(x / limit)) : x;
        return v * v;
    };
    unary_op_functor(params, dst, clamped_relu2_fn);
}
'''
        p_uc.write_text(s_uc)
        print("patched: ggml/src/ggml-cpu/unary-ops.cpp [NEON tanh + clamped_relu2]")
    else:
        print("skip (already present): ggml/src/ggml-cpu/unary-ops.cpp")

    # src/llama-graph.cpp
    p_lg = ROOT / "src/llama-graph.cpp"
    replace_once(
        p_lg,
        "        case LLM_FFN_RELU_SQR:\n"
        "            {\n"
        "                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);\n"
        '                cb(cur, "ffn_relu", il);\n'
        "\n"
        "                cur = ggml_sqr(ctx0, cur);\n"
        '                cb(cur, "ffn_sqr(relu)", il);\n'
        "            } break;\n",
        "        case LLM_FFN_RELU_SQR:\n"
        "            {\n"
        "                cur = ggml_clamped_relu2(ctx0, cur, hparams.relu_clamp);\n"
        '                cb(cur, "ffn_clamped_relu2", il);\n'
        "            } break;\n",
        '"ffn_clamped_relu2"',
    )
    replace_once(
        p_lg,
        "            case LLM_FFN_RELU_SQR:\n"
        "                if (has_gate) {\n"
        "                    // TODO: add support for gated squared relu\n"
        '                    GGML_ABORT("fatal error: gated squared relu not implemented");\n'
        "                } else {\n"
        "                    cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);\n"
        "                    cur = ggml_sqr(ctx0, cur);\n"
        '                    cb(cur, "ffn_moe_relu_sqr", il);\n'
        "                } break;\n",
        "            case LLM_FFN_RELU_SQR:\n"
        "                if (has_gate) {\n"
        "                    // TODO: add support for gated squared relu\n"
        '                    GGML_ABORT("fatal error: gated squared relu not implemented");\n'
        "                } else {\n"
        "                    cur = ggml_clamped_relu2(ctx0, cur, hparams.relu_clamp);\n"
        '                    cb(cur, "ffn_moe_relu_sqr", il);\n'
        "                } break;\n",
        "ggml_clamped_relu2(ctx0, cur, hparams.relu_clamp);\n                    cb(cur, \"ffn_moe_relu_sqr\"",
    )


# ---------------------------------------------------------------------------
# 1C. SNAPFIT_DRAFT_VOCAB / SNAPFIT_DRAFT_VOCAB_TYPE
# ---------------------------------------------------------------------------
def patch_draft_vocab() -> None:
    p_mh = ROOT / "src/llama-model.h"
    replace_once(
        p_mh,
        "    struct ggml_tensor * output          = nullptr;\n",
        "    struct ggml_tensor * output          = nullptr;\n"
        "    // snapFIT: trimmed draft-head output matrix and its full-vocab row ids\n"
        "    struct ggml_tensor * snapfit_draft_out = nullptr;\n"
        "    std::vector<int32_t> snapfit_draft_ids;\n",
        "snapfit_draft_out",
    )

    p_mc = ROOT / "src/llama-model.cpp"
    s_mc = p_mc.read_text()
    if "SNAPFIT_DRAFT_VOCAB" not in s_mc:
        inc_anchor = '#include "llama-model.h"\n'
        inc_add = (
            inc_anchor
            + '#include <cstdlib>\n'
            + '#include <cstdio>\n'
            + '#include <unordered_map>\n'
            + 'extern "C" bool ggml_fitq2_dequant_group128_f32(const void * ftq2_blob, size_t blob_bytes, int group128, float * dst_128xK);\n'
        )
        if inc_anchor not in s_mc:
            raise RuntimeError("Missing llama-model.h include in llama-model.cpp")
        s_mc = s_mc.replace(inc_anchor, inc_add, 1)

        loader_anchor = "    load_tensors_hadamard();\n\n    return true;\n"
        loader_code = r'''    load_tensors_hadamard();

    // snapFIT: optional trimmed MTP draft-head output table (SNAPFIT_DRAFT_VOCAB / SNAPFIT_DRAFT_VOCAB_TYPE)
    if (const char * dv = std::getenv("SNAPFIT_DRAFT_VOCAB"); dv && *dv && output && output->data &&
            output->buffer && ggml_backend_buffer_is_host(output->buffer) && hparams.n_layer_nextn > 0) {
        const int64_t K  = output->ne[0];
        const int64_t nv = output->ne[1];
        std::vector<char> keep((size_t) nv, 0);
        int n_file = 0;
        if (FILE * f = std::fopen(dv, "r")) {
            long v = 0;
            while (std::fscanf(f, "%ld", &v) == 1) {
                if (v >= 0 && v < nv && !keep[(size_t) v]) {
                    keep[(size_t) v] = 1;
                    ++n_file;
                }
            }
            std::fclose(f);
        } else {
            LLAMA_LOG_WARN("%s: SNAPFIT_DRAFT_VOCAB file not readable: %s\n", __func__, dv);
        }
        for (int64_t i = 0; i < nv; ++i) {
            const int a = (int) vocab.token_get_attr((llama_token) i);
            if (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
                keep[(size_t) i] = 1;
            }
        }
        size_t n_keep = 0;
        for (int64_t i = 0; i < nv; ++i) n_keep += (size_t) keep[(size_t) i];
        for (int64_t i = 0; (n_keep % 16) != 0 && i < nv; ++i) {
            if (!keep[(size_t) i]) {
                keep[(size_t) i] = 1;
                ++n_keep;
            }
        }
        ggml_type draft_type = GGML_TYPE_Q4_0;
        if (const char * dt_env = std::getenv("SNAPFIT_DRAFT_VOCAB_TYPE"); dt_env && *dt_env) {
            if      (std::strcmp(dt_env, "q4_0") == 0) draft_type = GGML_TYPE_Q4_0;
            else if (std::strcmp(dt_env, "q8_0") == 0) draft_type = GGML_TYPE_Q8_0;
            else if (std::strcmp(dt_env, "q6_k") == 0) draft_type = GGML_TYPE_Q6_K;
            else if (std::strcmp(dt_env, "f16")  == 0) draft_type = GGML_TYPE_F16;
            else LLAMA_LOG_WARN("%s: unknown SNAPFIT_DRAFT_VOCAB_TYPE=%s, using q4_0\n", __func__, dt_env);
        }
        if ((K % ggml_blck_size(draft_type)) != 0) {
            LLAMA_LOG_WARN("%s: K=%lld not divisible by block size of %s, falling back to q8_0\n",
                    __func__, (long long) K, ggml_type_name(draft_type));
            draft_type = GGML_TYPE_Q8_0;
        }
        if (n_file > 0 && (int64_t) n_keep < nv && (K % ggml_blck_size(draft_type)) == 0) {
            std::vector<int32_t> ids;
            ids.reserve(n_keep);
            for (int64_t i = 0; i < nv; ++i) {
                if (keep[(size_t) i]) ids.push_back((int32_t) i);
            }
            const size_t out_nbytes = ggml_nbytes(output);
            const bool is_ftq2 = out_nbytes >= 64 &&
                ((const uint32_t *) output->data)[0] == 0x32515446u &&
                ((const uint32_t *) output->data)[1] == 0x00010002u;

            ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
            ggml_context_ptr dctx(ggml_init(ip));
            ggml_tensor * t = ggml_new_tensor_2d(dctx.get(), draft_type, K, (int64_t) ids.size());
            ggml_set_name(t, "snapfit_draft_output.weight");
            ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
            ggml_backend_buffer_ptr dbuf(ggml_backend_alloc_ctx_tensors_from_buft(dctx.get(), buft));
            if (!dbuf) {
                throw std::runtime_error("failed to allocate snapfit_draft_output buffer");
            }
            ggml_backend_buffer_set_usage(dbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            const size_t dst_rs = ggml_row_size(draft_type, K);
            const size_t src_rs = ggml_row_size(output->type, K);
            const auto * traits = ggml_get_type_traits(output->type);
            std::vector<float> row_f32((size_t) K);
            bool ok = true;

            if (is_ftq2) {
                // FITQ2 applies H_128 across output rows, so decode each touched 128-row group once.
                std::vector<float> grp_buf((size_t) 128 * (size_t) K);
                int cur_grp = -1;
                for (size_t idx = 0; idx < ids.size(); ++idx) {
                    const int32_t tid = ids[idx];
                    const int grp = tid / 128;
                    if (grp != cur_grp) {
                        if (!ggml_fitq2_dequant_group128_f32(output->data, out_nbytes, grp, grp_buf.data())) {
                            LLAMA_LOG_WARN("%s: ggml_fitq2_dequant_group128_f32 failed for group %d\n", __func__, grp);
                            ok = false;
                            break;
                        }
                        cur_grp = grp;
                    }
                    const float * src_row = grp_buf.data() + (size_t) (tid % 128) * (size_t) K;
                    ggml_quantize_chunk(draft_type, src_row, (char *) t->data + idx * dst_rs, 0, 1, K, nullptr);
                }
            } else if (output->type == draft_type) {
                for (size_t idx = 0; idx < ids.size(); ++idx) {
                    std::memcpy((char *) t->data + idx * dst_rs, (const char *) output->data + (size_t) ids[idx] * src_rs, src_rs);
                }
            } else if (traits && traits->to_float) {
                for (size_t idx = 0; idx < ids.size(); ++idx) {
                    traits->to_float((const char *) output->data + (size_t) ids[idx] * src_rs, row_f32.data(), K);
                    ggml_quantize_chunk(draft_type, row_f32.data(), (char *) t->data + idx * dst_rs, 0, 1, K, nullptr);
                }
            } else {
                ok = false;
            }

            if (ok) {
                std::vector<ggml_backend_buffer_ptr> bufs;
                bufs.emplace_back(std::move(dbuf));
                pimpl->ctxs_bufs.emplace_back(std::move(dctx), std::move(bufs));
                snapfit_draft_out = t;
                snapfit_draft_ids = std::move(ids);
                LLAMA_LOG_INFO("%s: snapFIT draft head output: %zu of %lld rows (%d from %s), src=%s (%s) -> %s, %.1f MB\n",
                        __func__, snapfit_draft_ids.size(), (long long) nv, n_file, dv,
                        ggml_type_name(output->type), is_ftq2 ? "FTQ2" : "plain",
                        ggml_type_name(draft_type), ggml_nbytes(t) / 1e6);
            }
        }
    }

    return true;
'''
        if loader_anchor not in s_mc:
            raise RuntimeError("Missing load_tensors_hadamard return anchor in llama-model.cpp")
        s_mc = s_mc.replace(loader_anchor, loader_code, 1)
        p_mc.write_text(s_mc)
        print("patched: src/llama-model.cpp [SNAPFIT_DRAFT_VOCAB]")
    else:
        print("skip (already present): src/llama-model.cpp")

    # src/models/nemochonk.cpp
    replace_once(
        ROOT / "src/models/nemochonk.cpp",
        "    res->t_logits = build_lora_mm(model.output, x);\n",
        "    res->t_logits = build_lora_mm((draft && model.snapfit_draft_out) ? model.snapfit_draft_out : model.output, x);\n",
        "model.snapfit_draft_out",
    )

    # src/models/qwen35.cpp (MTP head)
    replace_once(
        ROOT / "src/models/qwen35.cpp",
        "    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;\n",
        "    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : (model.snapfit_draft_out ? model.snapfit_draft_out : model.output);\n",
        "model.snapfit_draft_out",
    )

    # src/llama-context.cpp
    p_ctx = ROOT / "src/llama-context.cpp"
    replace_once(
        p_ctx,
        "    // Initialize the full vocabulary token ids for backend samplers.\n"
        "    {\n"
        "        const int n_vocab = model.vocab.n_tokens();\n"
        "\n"
        "        sampling.token_ids_full_vocab.resize(n_vocab);\n"
        "        for (int i = 0; i < n_vocab; ++i) {\n"
        "            sampling.token_ids_full_vocab[i] = i;\n"
        "        }\n"
        "    }\n",
        "    // Initialize token ids for backend samplers (trimmed draft vocabulary for MTP when active).\n"
        "    {\n"
        "        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.snapfit_draft_out && !model.snapfit_draft_ids.empty()) {\n"
        "            sampling.token_ids_full_vocab.assign(model.snapfit_draft_ids.begin(), model.snapfit_draft_ids.end());\n"
        "        } else {\n"
        "            const int n_vocab = model.vocab.n_tokens();\n"
        "\n"
        "            sampling.token_ids_full_vocab.resize(n_vocab);\n"
        "            for (int i = 0; i < n_vocab; ++i) {\n"
        "                sampling.token_ids_full_vocab[i] = i;\n"
        "            }\n"
        "        }\n"
        "    }\n",
        "model.snapfit_draft_ids.begin()",
    )
    replace_once(
        p_ctx,
        "            if (n_outputs) {\n"
        "                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);\n"
        "                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);\n"
        "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n"
        "            }\n",
        "            if (n_outputs) {\n"
        "                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);\n"
        "                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);\n"
        "                if (t_logits->ne[0] != n_vocab) {\n"
        "                    const auto & dids = model.snapfit_draft_ids;\n"
        "                    const int64_t nk = t_logits->ne[0];\n"
        "                    GGML_ASSERT((size_t) nk == dids.size());\n"
        "                    ggml_backend_synchronize(backend_res);\n"
        "                    std::vector<float> tmp((size_t) n_outputs * (size_t) nk);\n"
        "                    ggml_backend_tensor_get(t_logits, tmp.data(), 0, tmp.size() * sizeof(float));\n"
        "                    for (int64_t r = 0; r < n_outputs; ++r) {\n"
        "                        float * d = logits_out + r * n_vocab;\n"
        "                        std::fill(d, d + n_vocab, -INFINITY);\n"
        "                        const float * s = tmp.data() + r * nk;\n"
        "                        for (int64_t k = 0; k < nk; ++k) {\n"
        "                            d[dids[(size_t) k]] = s[k];\n"
        "                        }\n"
        "                    }\n"
        '                } else {\n'
        '                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n'
        '                }\n'
        '            }\n',
        "const auto & dids = model.snapfit_draft_ids;",
    )
    replace_once(
        p_ctx,
        "        if (has_samplers) {\n"
        "            const auto stride = n_vocab;\n"
        "\n"
        "            // async copy the sampling data from the backend to the host\n"
        "            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());\n"
        "            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);\n"
        "            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);\n"
        "            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);\n"
        "        }\n",
        "        if (has_samplers) {\n"
        "            const auto stride = n_vocab;\n"
        "\n"
        "            // async copy the sampling data from the backend to the host\n"
        "            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());\n"
        "            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);\n"
        "            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);\n"
        "            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);\n"
        "\n"
        "            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.snapfit_draft_out && !model.snapfit_draft_ids.empty()) {\n"
        "                ggml_backend_sched_synchronize(sched.get());\n"
        "                const auto & dids = model.snapfit_draft_ids;\n"
        "                for (int64_t r = 0; r < n_outputs; ++r) {\n"
        "                    const int64_t out_row = n_outputs_prev + r;\n"
        "                    if (sampling.sampled.has_data() && out_row < (int64_t) sampling.sampled.size) {\n"
        "                        const llama_token k = sampling.sampled.data[out_row];\n"
        "                        if (k >= 0 && (size_t) k < dids.size()) {\n"
        "                            sampling.sampled.data[out_row] = dids[(size_t) k];\n"
        "                        }\n"
        "                    }\n"
        "                    if (sampling.candidates.has_data() && (size_t) out_row < sampling.candidates_count.size()) {\n"
        "                        const size_t cnt = sampling.candidates_count[(size_t) out_row];\n"
        "                        llama_token * row_ptr = sampling.candidates.data + out_row * stride;\n"
        "                        for (size_t j = 0; j < cnt; ++j) {\n"
        "                            if (row_ptr[j] >= 0 && (size_t) row_ptr[j] < dids.size()) {\n"
        "                                row_ptr[j] = dids[(size_t) row_ptr[j]];\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n",
        "ggml_backend_sched_synchronize(sched.get());\n                const auto & dids = model.snapfit_draft_ids;",
    )


# ---------------------------------------------------------------------------
# 1D. Inkling-2-Mini separate ffn_gate_exps + ffn_up_exps fallback
# ---------------------------------------------------------------------------
def patch_inkling2() -> None:
    p_ink = ROOT / "src/models/inkling2.cpp"
    replace_once(
        p_ink,
        "        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, \"weight\", i), {n_embd, 2*n_ff_exp, n_expert}, 0);\n",
        "        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, \"weight\", i), {n_embd, 2*n_ff_exp, n_expert}, TENSOR_NOT_REQUIRED);\n"
        "        if (!layer.ffn_gate_up_exps) {\n"
        "            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, \"weight\", i), {n_embd, n_ff_exp, n_expert}, 0);\n"
        "            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   \"weight\", i), {n_embd, n_ff_exp, n_expert}, 0);\n"
        "        }\n",
        "if (!layer.ffn_gate_up_exps)",
    )
    replace_once(
        p_ink,
        "    cur = build_moe_ffn(cur,\n"
        "            layer.ffn_gate_inp,\n"
        "            nullptr,\n"
        "            nullptr,\n"
        "            layer.ffn_down_exps,\n"
        "            layer.ffn_exp_probs_b,\n"
        "            hparams.n_expert,\n"
        "            hparams.n_expert_used(il),\n"
        "            LLM_FFN_SITU, true,\n"
        "            hparams.expert_weights_scale,\n"
        "            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,\n"
        "            il,\n"
        "            nullptr,\n"
        "            layer.ffn_gate_up_exps);\n",
        "    cur = build_moe_ffn(cur,\n"
        "            layer.ffn_gate_inp,\n"
        "            layer.ffn_up_exps,\n"
        "            layer.ffn_gate_exps,\n"
        "            layer.ffn_down_exps,\n"
        "            layer.ffn_exp_probs_b,\n"
        "            hparams.n_expert,\n"
        "            hparams.n_expert_used(il),\n"
        "            LLM_FFN_SITU, true,\n"
        "            hparams.expert_weights_scale,\n"
        "            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,\n"
        "            il,\n"
        "            nullptr,\n"
        "            layer.ffn_gate_up_exps);\n",
        "layer.ffn_up_exps,\n            layer.ffn_gate_exps,",
    )


if __name__ == "__main__":
    patch_clamped_relu2()
    patch_draft_vocab()
    patch_inkling2()
    print("patch_build8: OK")
