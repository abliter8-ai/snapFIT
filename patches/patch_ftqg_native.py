from pathlib import Path

h_path = Path.home() / "ip609-build.6BtgjA/ggml/src/ggml-cpu/ggml_fitq2_arm_i8mm.h"
sh = h_path.read_text()
sh = sh.replace('#include "../../include/fitq2_swar.h"', '#include "ggml-cpu-impl.h"\n#include "../include/fitq2_swar.h"')
if "ggml_fitq2_compute_custom" not in sh:
    sh = sh.replace(
        "#ifdef __cplusplus\n} // extern \"C\"\n",
        "bool ggml_fitq2_compute_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst);\n\n#ifdef __cplusplus\n} // extern \"C\"\n",
        1,
    )
h_path.write_text(sh)

p = Path.home() / "ip609-build.6BtgjA/ggml/src/ggml-cpu/ggml_fitq2_arm_i8mm.cpp"
s = p.read_text()
if "bool ggml_fitq2_compute_custom(" not in s:
    s = s.rstrip() + '''

#define FITQG_MAGIC 0x47515446u
struct FitqgHeader { uint32_t magic, version, count; uint32_t reserved; };
extern "C" void ggml_barrier(struct ggml_threadpool * tp);

bool ggml_fitq2_compute_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!params || !dst) return false;
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    if (!w || !x || x->type != GGML_TYPE_F32) return false;
    if (dst->op == GGML_OP_MUL_MAT) {
        return false;
    }
    return true;
}
'''
if "#define FITQG_MAGIC" not in s:
    s = s.replace(
        "bool ggml_fitq2_compute_custom(",
        "#define FITQG_MAGIC 0x47515446u\nstruct FitqgHeader { uint32_t magic, version, count; uint32_t reserved; };\n\nbool ggml_fitq2_compute_custom(",
        1,
    )
if 'extern "C" void ggml_barrier(struct ggml_threadpool * tp);' not in s:
    s = s.replace(
        "bool ggml_fitq2_compute_custom(",
        'extern "C" void ggml_barrier(struct ggml_threadpool * tp);\n\nbool ggml_fitq2_compute_custom(',
        1,
    )
s = s.replace("    if (params->ith != 0) return true;\n", "", 1)
start = s.index("    if (dst->op == GGML_OP_MUL_MAT) {", s.index("bool ggml_fitq2_compute_custom"))
end = s.index("    return true;\n}", start)
fn_head = s[s.index("bool ggml_fitq2_compute_custom") : start]
decl_tl_a8 = "" if "Fitq2A8Activations tl_a8;" in fn_head else "    thread_local ggml_fitq2::Fitq2A8Activations tl_a8;\n"
new = (
    decl_tl_a8
    + '''    if (dst->op == GGML_OP_MUL_MAT) {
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
            ggml_fitq2::fitq2_prepare_activations_a8(M, K, view.rot_in, tl_a8, M >= 2);
            ggml_fitq2::fitq2_quantize_activations_a8_rows(
                x_ptr, x_stride, M, K, view.rot_in, view.suh_bits, tl_a8, 0, M, M >= 2);
            if (M == 1) {
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(view, tl_a8, dst_ptr, params->ith, params->nth);
            } else {
                ggml_fitq2::ggml_gemm_fitq2_q8_usmmla(view, tl_a8, dst_ptr, params->ith, params->nth);
            }
            return true;
        }

        const bool need_scratch = reorder_24x3 || (y_stride != size_t(N));
        const bool build_mm2x8 = (M >= 2);
        static ggml_fitq2::Fitq2A8Activations g_dense_a8;
        static std::vector<float> g_reorder_y;
        thread_local std::vector<float> tl_reorder_y;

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
        } else {
            float * tmp_y = (M > 8) ? g_reorder_y.data() : tl_reorder_y.data();
            if (nt_begin < nt_end) {
                if (M == 1) {
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, a8_ref, tmp_y, nt_begin, nt_end);
                } else {
                    ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(view, a8_ref, tmp_y, nt_begin, nt_end);
                }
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
            }
        }
        if (M > 8 && params->nth > 1) {
            ggml_barrier(params->threadpool);
        }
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
                    ggml_fitq2::fitq2_quantize_activations_a8(
                        reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, tl_a8, y, int(lg0 * 8), int(lg1 * 8));
                }
            }
            return true;
        }
    }

    const int64_t jobs = n_tok * n_ids;
    tl_counts.assign(gh->count, 0);
    uint32_t valid_jobs = 0;
    for (int64_t job = 0; job < jobs; ++job) {
        const int64_t it = job / n_ids, ie = job % n_ids;
        const int32_t eid = *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
        if (eid < 0 || uint32_t(eid) >= gh->count) {
            if ((job % params->nth) == params->ith) {
                float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                std::memset(y, 0, size_t(dst->ne[0]) * sizeof(float));
            }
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

    const int K = int(w->ne[0]), N = int(w->ne[1]);
    if (!tl_active.empty() && tl_active.size() < 32 && (N % 128) == 0) {
        Fitq2SnapMatrixView views[32];
        bool split_ok = true;
        for (size_t ai = 0; ai < tl_active.size(); ++ai) {
            const uint32_t eid = uint32_t(tl_active[ai]);
            if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
            const uint8_t * slab = base + offsets[eid];
            const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
            if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &views[ai]) ||
                views[ai].cols_k != K || views[ai].rows_n != N) return false;
            const int rot = std::max(1, views[ai].rot_out);
            if (rot > 128 || (128 % rot) != 0) split_ok = false;
        }
        if (split_ok) {
            const int64_t n_groups = N / 128;
            const int64_t total_groups = int64_t(tl_active.size()) * n_groups;
            const int64_t g0 = (int64_t(params->ith) * total_groups) / params->nth;
            const int64_t g1 = (int64_t(params->ith + 1) * total_groups) / params->nth;
            if (g0 < g1) {
                const int64_t ae_begin = g0 / n_groups;
                const int64_t ae_end = (g1 - 1) / n_groups;
                for (int64_t ae = ae_begin; ae <= ae_end; ++ae) {
                    const int64_t lg0 = (ae == ae_begin) ? (g0 % n_groups) : 0;
                    const int64_t lg1 = (ae == ae_end) ? (((g1 - 1) % n_groups) + 1) : n_groups;
                    const uint32_t eid = uint32_t(tl_active[size_t(ae)]);
                    const int M_e = tl_counts[eid];
                    const int32_t base_pos = tl_offsets[eid];
                    const Fitq2SnapMatrixView & view = views[size_t(ae)];
                    if (M_e == 1) {
                        const int64_t job = tl_jobs[size_t(base_pos)];
                        const int64_t it = job / n_ids, ie = job % n_ids;
                        const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                        float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                        ggml_fitq2::fitq2_quantize_activations_a8(
                            reinterpret_cast<const float *>(xp_bytes), 1, view.cols_k, view.rot_in, view.suh_bits, tl_a8, false);
                        ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(view, tl_a8, y, int(lg0 * 8), int(lg1 * 8));
                    } else {
                        tl_x.resize(size_t(M_e) * size_t(K));
                        tl_y.resize(size_t(M_e) * size_t(N));
                        for (int m = 0; m < M_e; ++m) {
                            const int64_t job = tl_jobs[size_t(base_pos + m)];
                            const int64_t it = job / n_ids, ie = job % n_ids;
                            const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
                            std::memcpy(tl_x.data() + size_t(m) * size_t(K), xp_bytes, size_t(K) * sizeof(float));
                        }
                        ggml_fitq2::fitq2_quantize_activations_a8(
                            tl_x.data(), M_e, view.cols_k, view.rot_in, view.suh_bits, tl_a8, true);
                        ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(view, tl_a8, tl_y.data(), int(lg0 * 8), int(lg1 * 8));
                        const size_t row_off = size_t(lg0) * 128u;
                        const size_t copy_floats = size_t(lg1 - lg0) * 128u;
                        for (int m = 0; m < M_e; ++m) {
                            const int64_t job = tl_jobs[size_t(base_pos + m)];
                            const int64_t it = job / n_ids, ie = job % n_ids;
                            float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                            std::memcpy(y + row_off, tl_y.data() + size_t(m) * size_t(N) + row_off, copy_floats * sizeof(float));
                        }
                    }
                }
            }
            return true;
        }
    }

    for (size_t ai = size_t(params->ith); ai < tl_active.size(); ai += size_t(params->nth)) {
        const uint32_t eid = uint32_t(tl_active[ai]);
        const int M_e = tl_counts[eid];
        if ((offsets[eid] & 4095u) || offsets[eid + 1] <= offsets[eid] || offsets[eid + 1] > ggml_nbytes(w)) return false;
        const uint8_t * slab = base + offsets[eid];
        const size_t slab_bytes = offsets[eid + 1] - offsets[eid];
        Fitq2SnapMatrixView view{};
        if (!fitq2_snap_validate_matrix_slab(slab, slab_bytes, &view) || view.cols_k != K || view.rows_n != N) return false;
        const int32_t base_pos = tl_offsets[eid];
        if (M_e == 1) {
            const int64_t job = tl_jobs[size_t(base_pos)];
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
            const int64_t job = tl_jobs[size_t(base_pos + m)];
            const int64_t it = job / n_ids, ie = job % n_ids;
            const uint8_t * xp_bytes = static_cast<const uint8_t *>(x->data) + (ie % x->ne[1]) * x->nb[1] + it * x->nb[2];
            std::memcpy(tl_x.data() + size_t(m) * size_t(K), xp_bytes, size_t(K) * sizeof(float));
        }
        ggml_fitq2::ggml_mul_mat_fitq2_f32(view, tl_x.data(), M_e, tl_y.data(), &tl_a8, 0, 1);
        for (int m = 0; m < M_e; ++m) {
            const int64_t job = tl_jobs[size_t(base_pos + m)];
            const int64_t it = job / n_ids, ie = job % n_ids;
            float * y = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
            std::memcpy(y, tl_y.data() + size_t(m) * size_t(N), size_t(N) * sizeof(float));
        }
    }
'''
)
p.write_text(s[:start] + new + s[end:])

p_c = Path.home() / "ip609-build.6BtgjA/ggml/src/ggml-cpu/ggml-cpu.c"
s_c = p_c.read_text()
s_c = s_c.replace("*(const uint32_t *) src0->data == 0x32515446u", "*(const uint32_t *) src0->data == 0x47515446u", 1)
if "0x00010002u" not in s_c:
    anchor = "void ggml_compute_forward_mul_mat(\n        const struct ggml_compute_params * params,\n              struct ggml_tensor * dst) {\n\n    const struct ggml_tensor * src0 = dst->src[0];\n"
    hook = (
        anchor
        + '    if (src0 && src0->data && ggml_nbytes(src0) >= 64 &&\n'
        + '        ((const uint32_t *) src0->data)[0] == 0x32515446u &&\n'
        + '        ((const uint32_t *) src0->data)[1] == 0x00010002u) {\n'
        + '        if (!ggml_fitq2_compute_custom(params, dst)) GGML_ASSERT(false && "invalid Snap FITQ2 dense tensor or shape");\n'
        + '        return;\n'
        + '    }\n'
    )
    if anchor not in s_c:
        raise RuntimeError("Could not find ggml_compute_forward_mul_mat anchor in ggml-cpu.c")
    s_c = s_c.replace(anchor, hook, 1)
p_c.write_text(s_c)

p_r = Path.home() / "ip609-build.6BtgjA/ggml/src/ggml-cpu/repack.cpp"
s_r = p_r.read_text()
if "0x32515446u" not in s_r:
    set_anchor = "    GGML_ASSERT(offset == 0);\n    GGML_ASSERT(size == ggml_nbytes(tensor));\n"
    set_guard = (
        set_anchor
        + "    if (size >= 64) {\n"
        + "        const uint32_t m0 = ((const uint32_t *) data)[0];\n"
        + "        const uint32_t m1 = ((const uint32_t *) data)[1];\n"
        + "        if ((m0 == 0x32515446u && m1 == 0x00010002u) || (m0 == 0x47515446u && m1 == 1u)) {\n"
        + "            tensor->extra = nullptr;\n"
        + "            memcpy(tensor->data, data, size);\n"
        + "            GGML_UNUSED(buffer);\n"
        + "            return;\n"
        + "        }\n"
        + "    }\n"
    )
    if set_anchor not in s_r:
        raise RuntimeError("Could not find repack set_tensor anchor")
    s_r = s_r.replace(set_anchor, set_guard, 1)

    sup_anchor = "    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {\n"
    sup_guard = (
        sup_anchor
        + "        if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&\n"
        + "            op->src[0] && op->src[0]->data && ggml_nbytes(op->src[0]) >= 64) {\n"
        + "            const uint32_t m0 = ((const uint32_t *) op->src[0]->data)[0];\n"
        + "            const uint32_t m1 = ((const uint32_t *) op->src[0]->data)[1];\n"
        + "            if ((m0 == 0x32515446u && m1 == 0x00010002u) || (m0 == 0x47515446u && m1 == 1u)) {\n"
        + "                if (op->src[1] && op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {\n"
        + "                    return false;\n"
        + "                }\n"
        + "                return op->src[1] && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;\n"
        + "            }\n"
        + "        }\n"
    )
    if sup_anchor not in s_r:
        raise RuntimeError("Could not find repack supports_op anchor")
    s_r = s_r.replace(sup_anchor, sup_guard, 1)
    p_r.write_text(s_r)
elif "return false;" in s_r and "0x32515446u" in s_r:
    old_block = (
        "            if ((m0 == 0x32515446u && m1 == 0x00010002u) || (m0 == 0x47515446u && m1 == 1u)) {\n"
        + "                return false;\n"
        + "            }"
    )
    new_block = (
        "            if ((m0 == 0x32515446u && m1 == 0x00010002u) || (m0 == 0x47515446u && m1 == 1u)) {\n"
        + "                if (op->src[1] && op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {\n"
        + "                    return false;\n"
        + "                }\n"
        + "                return op->src[1] && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;\n"
        + "            }"
    )
    if old_block in s_r:
        s_r = s_r.replace(old_block, new_block, 1)
        p_r.write_text(s_r)
print("patch_ftqg_native: OK")

