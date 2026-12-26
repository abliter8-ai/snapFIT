// SPDX-License-Identifier: Apache-2.0
// Standalone Adreno X1-45 Vulkan FITQ 2.0 M=1 parity & concurrent CPU+GPU bandwidth test.
// Verifies FQ2, PLAIN6, and PLAIN8 shaders bit-closely against CPU ggml_vec_dot_fitq2_q8_usdot_range
// BEFORE any llama.cpp build9 integration.

#include "snapfit_vk_decode.h"
#include "snapfit_repack.h"
#include "ggml_fitq2_arm_i8mm.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

namespace {

std::vector<uint8_t> build_synthetic_ftq2_slab(
    int32_t code_id, int N, int K, uint32_t seed, Fitq2SnapMatrixView & out_view) {

    const int ci = fitq2::code_index_from_id(code_id);
    const auto & cm = fitq2::kCodeTable[ci];
    const size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
    const size_t tiles_bytes = n_tiles * static_cast<size_t>(cm.words_u32) * 4u;
    const size_t srow_bytes = static_cast<size_t>(N) * sizeof(float);
    const size_t suh_bytes = static_cast<size_t>(K / 8);
    const size_t svh_bytes = static_cast<size_t>(N / 8);

    const size_t hdr_sz = 64u;
    const size_t off_tiles = hdr_sz;
    const size_t off_srow  = (off_tiles + tiles_bytes + 63u) & ~size_t(63u);
    const size_t off_suh   = (off_srow + srow_bytes + 63u) & ~size_t(63u);
    const size_t off_svh   = (off_suh + suh_bytes + 63u) & ~size_t(63u);
    const size_t total     = (off_svh + svh_bytes + 63u) & ~size_t(63u);

    std::vector<uint8_t> slab(total, 0);
    auto * hdr = reinterpret_cast<Fitq2SnapMatrixHeader *>(slab.data());
    hdr->magic          = FITQ2_SNAP_MATRIX_MAGIC;
    hdr->version        = FITQ2_SNAP_VERSION;
    hdr->swizzle_kind   = FITQ2_SWIZZLE_ORYON_NT_KT_V1;
    hdr->code_id        = code_id;
    hdr->rows_n         = static_cast<uint32_t>(N);
    hdr->cols_k         = static_cast<uint32_t>(K);
    hdr->words_per_tile = static_cast<uint16_t>(cm.words_u32);
    hdr->centre_x2      = static_cast<int16_t>(cm.centre_x2);
    hdr->unit_bits      = cm.unit_bits;
    hdr->rot_in         = 128;
    hdr->rot_out        = 128;
    hdr->off_suh_bits   = static_cast<uint32_t>(off_suh);
    hdr->off_svh_bits   = static_cast<uint32_t>(off_svh);
    hdr->off_svh_zero   = 0;
    hdr->off_srow_f32   = static_cast<uint32_t>(off_srow);
    hdr->off_tiles_u32  = static_cast<uint32_t>(off_tiles);
    hdr->total_bytes    = static_cast<uint32_t>(total);
    hdr->crc32_tag      = 0;
    hdr->flags          = 0;

    std::mt19937 rng(seed);
    auto * tw = reinterpret_cast<uint32_t *>(slab.data() + off_tiles);
    for (size_t i = 0; i < tiles_bytes / 4; ++i) tw[i] = rng();
    auto * sr = reinterpret_cast<float *>(slab.data() + off_srow);
    std::uniform_real_distribution<float> d_sr(0.01f, 0.25f);
    for (int i = 0; i < N; ++i) sr[i] = d_sr(rng);
    for (size_t i = 0; i < suh_bytes; ++i) slab[off_suh + i] = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < svh_bytes; ++i) slab[off_svh + i] = static_cast<uint8_t>(rng());

    if (!fitq2_snap_validate_matrix_slab(slab.data(), slab.size(), &out_view)) {
        std::fprintf(stderr, "FATAL: synthetic slab invalid for code_id=%d\n", code_id);
        std::exit(2);
    }
    return slab;
}

} // namespace

int main() {
    struct Case {
        const char * name;
        int32_t code_id;
        int N, K;
    };
    const Case cases[] = {
        { "fq2   (Gemma 15360x3840)", fitq2::CODE_FQ2,   15360, 3840 },
        { "fq4p5 (Qwen  17408x5120)", fitq2::CODE_FQ4P5, 17408, 5120 },
        { "fq6   (Gemma 15360x3840)", fitq2::CODE_FQ6,   15360, 3840 },
    };

    std::vector<std::vector<uint8_t>> slabs(3);
    Fitq2SnapMatrixView views[3]{};
    ggml_tensor tensors[3]{};
    const char * names[3] = { "t0", "t1", "t2" };
    ggml_tensor * tptrs[3] = { &tensors[0], &tensors[1], &tensors[2] };

    for (int i = 0; i < 3; ++i) {
        slabs[i] = build_synthetic_ftq2_slab(cases[i].code_id, cases[i].N, cases[i].K, 100u + i, views[i]);
        std::memset(&tensors[i], 0, sizeof(ggml_tensor));
        tensors[i].type = GGML_TYPE_I8;
        tensors[i].ne[0] = static_cast<int64_t>(slabs[i].size());
        tensors[i].ne[1] = 1;
        tensors[i].ne[2] = 1;
        tensors[i].ne[3] = 1;
        tensors[i].nb[0] = 1;
        tensors[i].nb[1] = slabs[i].size();
        tensors[i].nb[2] = slabs[i].size();
        tensors[i].nb[3] = slabs[i].size();
        tensors[i].data = slabs[i].data();
    }

    setenv("SNAPFIT_REPACK_MB", "4096", 0);
    setenv("SNAPFIT_REPACK_FQ2", "0", 0);
    setenv("SNAPFIT_VK_SPLIT", "20", 0);
    setenv("SNAPFIT_VK_MIN_ELEMS", "1000000", 0);

    snapfit_repack_init_model(names, tptrs, 3);
    const size_t n_vk = snapfit_vk_init_model(names, tptrs, 3);
    if (n_vk != 3) {
        std::fprintf(stderr, "FAIL: snapfit_vk_init_model staged %zu/3 matrices\n", n_vk);
        return 1;
    }

    bool all_ok = true;
    for (int i = 0; i < 3; ++i) {
        const auto & v = views[i];
        const int N = v.rows_n, K = v.cols_k;
        std::mt19937 rng(999u + i);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> x(K);
        for (int k = 0; k < K; ++k) x[k] = dist(rng);

        ggml_fitq2::Fitq2A8Activations a8;
        ggml_fitq2::fitq2_prepare_activations_a8(1, K, v.rot_in, a8, false);
        ggml_fitq2::fitq2_quantize_activations_a8_rows(x.data(), K, 1, K, v.rot_in, v.suh_bits, a8, 0, 1, false);

        // Reference: CPU raw dot product WITHOUT output unrotation (we compare raw before unrot)
        // Wait: ggml_vec_dot_fitq2_q8_usdot_range applies output unrotation, so apply same unrotation
        // to VK output OR compare full end-to-end output (VK + CPU tail + unrot vs CPU full).
        std::vector<float> y_ref(N, 0.0f);
        const int nt_total = N / 16;
        #pragma omp parallel num_threads(8)
        {
            const int ith = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const int n_groups = nt_total / 8;
            const int g0 = (ith * n_groups) / nth;
            const int g1 = ((ith + 1) * n_groups) / nth;
            ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(v, a8, y_ref.data(), g0 * 8, g1 * 8);
        }

        // Hybrid: VK rows [0, nt_vk*16) + CPU unrotation on [0, nt_vk*16), CPU on [nt_vk, nt_total)
        std::vector<float> y_hyb(N, 0.0f);
        const int nt_vk = ggml_fitq2::snapfit_vk_query_nt(v);
        ggml_fitq2::SnapfitVkDispatch disp{};
        if (!ggml_fitq2::snapfit_vk_begin_m1(v, a8, disp)) {
            std::fprintf(stderr, "FAIL: begin_m1 failed on %s\n", cases[i].name);
            return 1;
        }
        #pragma omp parallel num_threads(8)
        {
            const int ith = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const int n_cpu_groups = (nt_total - nt_vk) / 8;
            const int g0 = (ith * n_cpu_groups) / nth;
            const int g1 = ((ith + 1) * n_cpu_groups) / nth;
            ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(
                v, a8, y_hyb.data(), nt_vk + g0 * 8, nt_vk + g1 * 8);
        }
        ggml_fitq2::snapfit_vk_finish_m1(disp, y_hyb.data());
        // Apply exact output Hadamard + svh to VK slice [0, nt_vk*16)
        for (int r = 0; r < nt_vk * 16; r += v.rot_out) {
            ggml_fitq2::fitq2_hadamard_inplace_f32(y_hyb.data() + r, v.rot_out);
        }
        for (int r = 0; r < nt_vk * 16; ++r) {
            if (v.svh_bits && ((v.svh_bits[r >> 5] >> (r & 31)) & 1u)) {
                y_hyb[r] = -y_hyb[r];
            }
        }

        double maxdiff = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < N; ++r) {
            const double d = std::fabs(double(y_ref[r]) - double(y_hyb[r]));
            if (d > maxdiff) maxdiff = d;
            dot += double(y_ref[r]) * double(y_hyb[r]);
            na  += double(y_ref[r]) * double(y_ref[r]);
            nb  += double(y_hyb[r]) * double(y_hyb[r]);
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        const bool pass = (maxdiff <= 1e-4 && cos >= 0.999999);
        if (!pass) all_ok = false;

        // Benchmark: CPU-only (8T) vs Concurrent CPU(8T) + Adreno(30%)
        const int iters = 30;
        // Warmup
        for (int w = 0; w < 5; ++w) {
            #pragma omp parallel num_threads(8)
            {
                const int ith = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                const int n_groups = nt_total / 8;
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(
                    v, a8, y_ref.data(), ((ith * n_groups) / nth) * 8, (((ith + 1) * n_groups) / nth) * 8);
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            #pragma omp parallel num_threads(8)
            {
                const int ith = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                const int n_groups = nt_total / 8;
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(
                    v, a8, y_ref.data(), ((ith * n_groups) / nth) * 8, (((ith + 1) * n_groups) / nth) * 8);
            }
        }
        const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

        // Warmup hybrid
        for (int w = 0; w < 5; ++w) {
            ggml_fitq2::SnapfitVkDispatch wd{};
            #pragma omp parallel num_threads(8)
            {
                const int ith = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                if (ith == 0) ggml_fitq2::snapfit_vk_begin_m1(v, a8, wd);
                const int n_cpu_groups = (nt_total - nt_vk) / 8;
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(
                    v, a8, y_hyb.data(),
                    nt_vk + ((ith * n_cpu_groups) / nth) * 8,
                    nt_vk + (((ith + 1) * n_cpu_groups) / nth) * 8);
                if (ith == 0) ggml_fitq2::snapfit_vk_finish_m1(wd, y_hyb.data());
            }
        }
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            ggml_fitq2::SnapfitVkDispatch wd{};
            #pragma omp parallel num_threads(8)
            {
                const int ith = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                if (ith == 0) ggml_fitq2::snapfit_vk_begin_m1(v, a8, wd);
                const int n_cpu_groups = (nt_total - nt_vk) / 8;
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(
                    v, a8, y_hyb.data(),
                    nt_vk + ((ith * n_cpu_groups) / nth) * 8,
                    nt_vk + (((ith + 1) * n_cpu_groups) / nth) * 8);
                if (ith == 0) {
                    ggml_fitq2::snapfit_vk_finish_m1(wd, y_hyb.data());
                    for (int r = 0; r < nt_vk * 16; r += v.rot_out) {
                        ggml_fitq2::fitq2_hadamard_inplace_f32(y_hyb.data() + r, v.rot_out);
                    }
                    for (int r = 0; r < nt_vk * 16; ++r) {
                        if (v.svh_bits && ((v.svh_bits[r >> 5] >> (r & 31)) & 1u)) {
                            y_hyb[r] = -y_hyb[r];
                        }
                    }
                }
            }
        }
        const double hyb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

        // Also time VK-only on its 30% slice
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            ggml_fitq2::SnapfitVkDispatch wd{};
            ggml_fitq2::snapfit_vk_begin_m1(v, a8, wd);
            ggml_fitq2::snapfit_vk_finish_m1(wd, y_hyb.data());
        }
        const double vk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

        std::printf("VK %s | nt_vk=%d/%d | maxdiff=%.2e cos=%.8f %s | cpu=%.3fms hyb=%.3fms (%.2fx) vk_slice=%.3fms\n",
                    cases[i].name, nt_vk, nt_total, maxdiff, cos, pass ? "PASS" : "FAIL",
                    cpu_ms, hyb_ms, cpu_ms / hyb_ms, vk_ms);
    }

    snapfit_vk_shutdown();
    snapfit_repack_shutdown();
    return all_ok ? 0 : 1;
}
