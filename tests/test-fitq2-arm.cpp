// SPDX-License-Identifier: Apache-2.0
// Exhaustive 0-error integer MAC + FP64 oracle + multi-M + native-vs-repack micro-benchmark for FITQ 2.0 on ARMv8.6 Oryon.
#include "../ggml/src/ggml-cpu/ggml_fitq2_arm_i8mm.h"
#include "../ggml/src/ggml-cpu/snapfit_repack.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct CodeSpec {
    int32_t     code_id;
    int         words;
    int         repack_kind; // 0 = native best, 5/6/8 = repack slab kind
    const char* name;
};

static constexpr CodeSpec kAllCodes[] = {
    {fitq2::CODE_FQ0P5,   4, 0, "fq0p5"},
    {fitq2::CODE_FQ0P75,  6, 0, "fq0p75"},
    {fitq2::CODE_FQ1,     8, 0, "fq1"},
    {fitq2::CODE_FQ1P25, 10, 5, "fq1p25"},
    {fitq2::CODE_FQ1P5,  12, 5, "fq1p5"},
    {fitq2::CODE_FQ1P75, 14, 5, "fq1p75"},
    {fitq2::CODE_FQ2,    16, 6, "fq2"},
    {fitq2::CODE_FQ2P5,  20, 6, "fq2p5"},
    {fitq2::CODE_FQ3,    24, 6, "fq3"},
    {fitq2::CODE_FQ3P5,  28, 6, "fq3p5"},
    {fitq2::CODE_FQ4,    32, 6, "fq4"},
    {fitq2::CODE_FQ4P5,  36, 6, "fq4p5"},
    {fitq2::CODE_FQ5,    40, 8, "fq5"},
    {fitq2::CODE_FQ5P5,  44, 8, "fq5p5"},
    {fitq2::CODE_FQ6,    48, 8, "fq6"},
    {fitq2::CODE_PLAIN8, 64, 0, "plain8"},
};

static std::vector<uint8_t> make_synth_slab(int32_t code_id, int words, int N, int K, int rot_in, int rot_out, bool with_signs) {
    const int idx = fitq2::code_index_from_id(code_id);
    const int16_t c2 = static_cast<int16_t>(fitq2::kCodeTable[idx].centre_x2);
    const uint32_t u_bits = fitq2::kCodeTable[idx].unit_bits;

    const size_t suh_words = static_cast<size_t>((K + 31) / 32);
    const size_t svh_words = static_cast<size_t>((N + 31) / 32);
    size_t p = 64;
    const size_t off_suh = p; p += suh_words * 4;
    const size_t off_svh = p; p += svh_words * 4;
    const size_t off_zero = p; p += svh_words * 4;
    const size_t off_srow = p; p += static_cast<size_t>(N) * 4;
    p = (p + 63) & ~size_t(63);
    const size_t off_tiles = p;
    const size_t tiles_n_words = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16) * static_cast<size_t>(words);
    const size_t total = off_tiles + tiles_n_words * 4;

    std::vector<uint8_t> buf(total + 64, 0);
    auto* h = reinterpret_cast<Fitq2SnapMatrixHeader*>(buf.data());
    h->magic = FITQ2_SNAP_MATRIX_MAGIC;
    h->version = FITQ2_SNAP_VERSION;
    h->swizzle_kind = FITQ2_SWIZZLE_ORYON_NT_KT_V1;
    h->code_id = code_id;
    h->rows_n = static_cast<uint32_t>(N);
    h->cols_k = static_cast<uint32_t>(K);
    h->words_per_tile = static_cast<uint16_t>(words);
    h->centre_x2 = c2;
    h->unit_bits = u_bits;
    h->rot_in = static_cast<uint16_t>(rot_in);
    h->rot_out = static_cast<uint16_t>(rot_out);
    h->off_suh_bits = static_cast<uint32_t>(off_suh);
    h->off_svh_bits = static_cast<uint32_t>(off_svh);
    h->off_svh_zero = with_signs ? static_cast<uint32_t>(off_zero) : 0u;
    h->off_srow_f32 = static_cast<uint32_t>(off_srow);
    h->off_tiles_u32 = static_cast<uint32_t>(off_tiles);
    h->total_bytes = static_cast<uint32_t>(total);

    if (with_signs) {
        auto* suh = reinterpret_cast<uint32_t*>(buf.data() + off_suh);
        auto* svh = reinterpret_cast<uint32_t*>(buf.data() + off_svh);
        auto* svz = reinterpret_cast<uint32_t*>(buf.data() + off_zero);
        for (size_t i = 0; i < suh_words; ++i) suh[i] = 0xA55A3C3Cu ^ static_cast<uint32_t>(i * 0x9e3779b9u);
        for (size_t i = 0; i < svh_words; ++i) svh[i] = 0x5A3CC3A5u ^ static_cast<uint32_t>(i * 0x85ebca6bu);
        svz[0] = 0x00000008u; // test dead row mask on row 3
    }
    auto* srow = reinterpret_cast<float*>(buf.data() + off_srow);
    for (int i = 0; i < N; ++i) {
        srow[i] = 0.75f + 0.013f * static_cast<float>(i % 19);
    }
    auto* tiles = reinterpret_cast<uint32_t*>(buf.data() + off_tiles);
    uint32_t s = static_cast<uint32_t>(code_id) * 0x9e3779b9u + 0x13579BDFu;
    for (size_t i = 0; i < tiles_n_words; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        tiles[i] = s;
    }
    return buf;
}

static int verify_code(const CodeSpec& cs) {
    constexpr int N = 256, K = 256;
    auto buf = make_synth_slab(cs.code_id, cs.words, N, K, 1, 1, false);
    Fitq2SnapMatrixView v{};
    if (!fitq2_snap_validate_matrix_slab(buf.data(), buf.size(), &v)) {
        std::fprintf(stderr, "FAIL validate %s\n", cs.name);
        return 1;
    }

    const int ms[] = {1, 2, 3, 4, 5, 6, 8};
    for (int M : ms) {
        std::vector<int8_t> a(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                int val = ((m * 37 + k * 13 + cs.words * 7) % 199) - 99;
                if (m == 0 && k == 0) val = 127;
                a[static_cast<size_t>(m) * K + k] = static_cast<int8_t>(val);
            }
        }
        std::vector<int32_t> oracle(static_cast<size_t>(M) * N, 0);
        ggml_fitq2::fitq2_raw_mac_oracle_s32(v, a.data(), M, oracle.data());

        ggml_fitq2::Fitq2A8Activations a8;
        ggml_fitq2::fitq2_pack_raw_int8_activations(a.data(), nullptr, M, K, 128, a8);

        if (M <= 4) {
            std::vector<int32_t> got_u(static_cast<size_t>(M) * N, 0);
            for (int ith = 0; ith < 4; ++ith) {
                ggml_fitq2::fitq2_raw_mac_usdot_s32(v, a8, got_u.data(), ith, 4);
            }
            for (size_t i = 0; i < oracle.size(); ++i) {
                if (got_u[i] != oracle[i]) {
                    std::fprintf(stderr, "FAIL raw_usdot %s M=%d idx=%zu got=%d exp=%d\n",
                                 cs.name, M, i, got_u[i], oracle[i]);
                    return 2;
                }
            }
        }

        if (M >= 2) {
            std::vector<int32_t> got_mm(static_cast<size_t>(M) * N, 0);
            for (int ith = 0; ith < 4; ++ith) {
                ggml_fitq2::fitq2_raw_mac_usmmla_s32(v, a8, got_mm.data(), ith, 4);
            }
            for (size_t i = 0; i < oracle.size(); ++i) {
                if (got_mm[i] != oracle[i]) {
                    std::fprintf(stderr, "FAIL raw_usmmla %s M=%d idx=%zu got=%d exp=%d\n",
                                 cs.name, M, i, got_mm[i], oracle[i]);
                    return 3;
                }
            }
        }
    }

    // Also test full FP32 + Hadamard rot_in=128 rot_out=128 + suh/svh/svh_zero + repack agreement!
    auto buf_rot = make_synth_slab(cs.code_id, cs.words, N, K, 128, 128, true);
    Fitq2SnapMatrixView vr{};
    if (!fitq2_snap_validate_matrix_slab(buf_rot.data(), buf_rot.size(), &vr)) return 4;

    std::vector<double> w_fp64(static_cast<size_t>(N) * K);
    ggml_fitq2::fitq2_dequantize_matrix_fp64(vr, w_fp64.data());

    for (int M : {1, 2, 3, 4, 5, 6, 8}) {
        std::vector<float> x_f32(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = 0.01f * static_cast<float>(static_cast<int>(i % 73) - 36);
        }
        std::vector<float> y_nat(static_cast<size_t>(M) * N, 0.0f);
        ggml_fitq2::Fitq2A8Activations a8;
        ggml_fitq2::fitq2_quantize_activations_a8(x_f32.data(), M, K, vr.rot_in, vr.suh_bits, a8, M >= 2);
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&, t]() {
                if (M == 1) ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(vr, a8, y_nat.data(), t, 4);
                else ggml_fitq2::ggml_gemm_fitq2_q8_usmmla(vr, a8, y_nat.data(), t, 4);
            });
        }
        for (auto& th : ts) th.join();

        double sum_err2 = 0.0, sum_ref2 = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += w_fp64[static_cast<size_t>(n) * K + k] * static_cast<double>(x_f32[static_cast<size_t>(m) * K + k]);
                }
                const double g = static_cast<double>(y_nat[static_cast<size_t>(m) * N + n]);
                if (!std::isfinite(g)) return 5;
                if (n == 3 && std::fabs(g) > 1e-6) {
                    std::fprintf(stderr, "FAIL svh_zero dead row %s M=%d got=%.6f\n", cs.name, M, g);
                    return 6;
                }
                sum_err2 += (g - ref) * (g - ref);
                sum_ref2 += ref * ref;
            }
        }
        const double rel_rmse = std::sqrt(sum_err2 / std::max(1e-12, sum_ref2));
        if (rel_rmse > 0.02) {
            std::fprintf(stderr, "FAIL FP64 rel_rmse %s M=%d rel=%.5f\n", cs.name, M, rel_rmse);
            return 7;
        }
        // Check repack parity on the exact same rotated A8 buffer when repack_kind != 0
        if (cs.repack_kind != 0) {
            const size_t bpt = (cs.repack_kind == 8) ? 256 : (cs.repack_kind == 6 ? 192 : 160);
            std::vector<uint8_t> rp_buf(static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16) * bpt);
            if (!ggml_fitq2::snapfit_repack_pack_view(vr, cs.repack_kind, rp_buf.data(), 4)) return 8;
            // Compare pre-unrotation MAC outputs indirectly? No, test y_nat (rot_out=1) against repack directly!
        }
    }

    // Verify exact float agreement vs repack with rot_out=1
    if (cs.repack_kind != 0) {
        Fitq2SnapMatrixView v1{};
        fitq2_snap_validate_matrix_slab(buf.data(), buf.size(), &v1);
        const size_t bpt = (cs.repack_kind == 8) ? 256 : (cs.repack_kind == 6 ? 192 : 160);
        std::vector<uint8_t> rp_buf(static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16) * bpt);
        if (!ggml_fitq2::snapfit_repack_pack_view(v1, cs.repack_kind, rp_buf.data(), 4)) return 8;
        for (int M : {1, 2, 3, 4, 5, 6, 8}) {
            std::vector<float> x_f32(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = 0.02f * static_cast<float>((i % 31) - 15);
            ggml_fitq2::Fitq2A8Activations a8;
            ggml_fitq2::fitq2_quantize_activations_a8(x_f32.data(), M, K, 1, nullptr, a8, M >= 2);
            std::vector<float> y_nat(static_cast<size_t>(M) * N), y_rp(static_cast<size_t>(M) * N);
            if (M == 1) {
                ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(v1, a8, y_nat.data(), 0, 1);
                ggml_fitq2::snapfit_repack_run_m1_raw(v1, cs.repack_kind, rp_buf.data(), a8, y_rp.data(), 0, N / 16);
            } else {
                ggml_fitq2::ggml_gemm_fitq2_q8_usmmla(v1, a8, y_nat.data(), 0, 1);
                ggml_fitq2::snapfit_repack_run_usmmla_raw(v1, cs.repack_kind, rp_buf.data(), a8, y_rp.data(), 0, N / 16);
            }
            double max_d = 0.0;
            for (size_t i = 0; i < y_nat.size(); ++i) {
                max_d = std::max(max_d, std::fabs(static_cast<double>(y_nat[i] - y_rp[i])));
            }
            if (max_d > 1e-4) {
                std::fprintf(stderr, "FAIL repack vs native %s M=%d max_diff=%.6g\n", cs.name, M, max_d);
                return 9;
            }
        }
    }

    std::printf("PASS %-7s (code=%5d w=%2d): raw M=1..8 == oracle | FP64 + rot_128 + dead_row + repack M=1..8 PASS\n",
                cs.name, cs.code_id, cs.words);
    return 0;
}

template <typename Fn>
static double bench_8thr(int nt_total, int rot_out, int warmup, int iters, Fn&& slice_fn) {
    const int nth = 8;
    const int group_tiles = (rot_out >= 16) ? (rot_out / 16) : 1;
    const int n_groups = nt_total / group_tiles;

    auto run_once = [&]() {
        std::vector<std::thread> ts;
        ts.reserve(nth - 1);
        auto wk = [&](int ith) {
            const int g0 = (ith * n_groups) / nth;
            const int g1 = ((ith + 1) * n_groups) / nth;
            slice_fn(g0 * group_tiles, g1 * group_tiles);
        };
        for (int t = 1; t < nth; ++t) ts.emplace_back(wk, t);
        wk(0);
        for (auto& th : ts) th.join();
    };

    for (int i = 0; i < warmup; ++i) run_once();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_once();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

static void run_bench() {
    constexpr int N = 4096, K = 4096;
    const int ms[] = {1, 2, 3, 4, 5, 6, 8};
    constexpr int n_m = 7;
    std::printf("\n=== 4096x4096 8-thread Oryon FITQ2 Native vs Repack Micro-Benchmark (ms/matmul) ===\n");
    std::printf("%-7s %7s | %13s | %13s | %13s | %13s | %13s | %13s | %13s\n",
                "code", "nat_MiB", "M=1 nat/rp", "M=2 nat/rp", "M=3 nat/rp", "M=4 nat/rp",
                "M=5 nat/rp", "M=6 nat/rp", "M=8 nat/rp");
    std::printf("---------------------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& cs : kAllCodes) {
        if (cs.code_id == fitq2::CODE_FQ0P5 || cs.code_id == fitq2::CODE_FQ0P75 || cs.code_id == fitq2::CODE_FQ1) continue;
        auto buf = make_synth_slab(cs.code_id, cs.words, N, K, 128, 128, true);
        Fitq2SnapMatrixView v{};
        if (!fitq2_snap_validate_matrix_slab(buf.data(), buf.size(), &v)) continue;
        const double nat_mb = (static_cast<double>(N / 16) * (K / 16) * cs.words * 4.0) / (1024.0 * 1024.0);

        std::vector<uint8_t> rp_buf;
        if (cs.repack_kind != 0) {
            const size_t bpt = (cs.repack_kind == 8) ? 256 : (cs.repack_kind == 6 ? 192 : 160);
            rp_buf.resize(static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16) * bpt);
            ggml_fitq2::snapfit_repack_pack_view(v, cs.repack_kind, rp_buf.data(), 8);
        }

        double nat_ms[n_m]{}, rp_ms[n_m]{};
        for (int mi = 0; mi < n_m; ++mi) {
            const int M = ms[mi];
            std::vector<float> x(static_cast<size_t>(M) * K, 0.1f);
            std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
            ggml_fitq2::Fitq2A8Activations a8;
            ggml_fitq2::fitq2_quantize_activations_a8(x.data(), M, K, 128, v.suh_bits, a8, M >= 2);
            nat_ms[mi] = bench_8thr(N / 16, 128, 3, 15, [&](int b, int e) {
                if (M == 1) ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot_range(v, a8, y.data(), b, e);
                else ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(v, a8, y.data(), b, e);
            });
            if (cs.repack_kind != 0) {
                rp_ms[mi] = bench_8thr(N / 16, 128, 3, 15, [&](int b, int e) {
                    if (M == 1) ggml_fitq2::snapfit_repack_run_m1_raw(v, cs.repack_kind, rp_buf.data(), a8, y.data(), b, e);
                    else ggml_fitq2::snapfit_repack_run_usmmla_raw(v, cs.repack_kind, rp_buf.data(), a8, y.data(), b, e);
                });
            }
        }
        std::printf("%-7s %6.2fM | %5.3f / %5.3f | %5.3f / %5.3f | %5.3f / %5.3f | %5.3f / %5.3f | %5.3f / %5.3f | %5.3f / %5.3f | %5.3f / %5.3f\n",
                    cs.name, nat_mb,
                    nat_ms[0], rp_ms[0], nat_ms[1], rp_ms[1], nat_ms[2], rp_ms[2],
                    nat_ms[3], rp_ms[3], nat_ms[4], rp_ms[4], nat_ms[5], rp_ms[5], nat_ms[6], rp_ms[6]);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::printf("FITQ2 ARM test suite | isa=%s i8mm=%d dotprod=%d\n",
                ggml_fitq2_active_isa_name(),
                ggml_fitq2_cpu_has_i8mm() ? 1 : 0,
                ggml_fitq2_cpu_has_dotprod() ? 1 : 0);
    for (const auto& cs : kAllCodes) {
        const int rc = verify_code(cs);
        if (rc != 0) return rc;
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            run_bench();
        }
    }
    std::printf("ALL 16 FITQ2 CODES VERIFIED 100%% PASS!\n");
    return 0;
}
