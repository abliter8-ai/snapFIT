// SPDX-License-Identifier: Apache-2.0
// snapFIT IP-623 Phase 0 (P0): Opt-in performance & traffic profiler implementation.
#include "snapfit_profile.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <time.h>
#include <unordered_map>
#include <vector>

namespace {

enum ProfCat {
    CAT_NPU_DENSE = 0,
    CAT_NPU_EXP,
    CAT_FITQ2_DENSE,
    CAT_FITQ2_EXP,
    CAT_LM_HEAD,
    CAT_DRAFT_HEAD,
    CAT_CPU_MUL_MAT,
    CAT_CPU_MUL_MAT_ID,
    CAT_ATTN_FA,
    CAT_GDN_SSM,
    CAT_COPY_ROWS,
    CAT_NORM_OTHER,
    CAT_COUNT,
};

const char * kCatNames[CAT_COUNT] = {
    "NPU_DENSE",
    "NPU_EXP",
    "FITQ2_DENSE",
    "FITQ2_EXP",
    "LM_HEAD",
    "DRAFT_HEAD",
    "CPU_MUL_MAT",
    "CPU_MUL_MAT_ID",
    "ATTN_FA",
    "GDN_SSM",
    "COPY_ROWS",
    "NORM_OTHER",
};

const char * kRegimeNames[SF_REGIME_COUNT] = {
    "decode_m1",
    "verify_m2_15",
    "prefill_m16p",
};

struct OpStat {
    uint64_t ns    = 0;
    uint64_t calls = 0;
    uint64_t bytes = 0;
};

struct PackSeen {
    const void * x_ptr;
    int          M;
    int          K;
    int          rot_in;
    uint64_t     suh_hash;
};

struct ProfState {
    std::atomic<int>  init_state{-1}; // -1=uninit, 0=off, 1=on
    std::mutex        mu;
    bool              atexit_done = false;
    bool              dumped      = false;
    int               cur_regime  = SF_REGIME_DECODE;
    uint64_t          cur_graph_t0 = 0;
    int               cur_node_tag = SF_PROF_TAG_NONE;

    uint64_t graphs[SF_REGIME_COUNT]        = {};
    uint64_t graph_total_ns[SF_REGIME_COUNT] = {};
    uint64_t cat_ns[SF_REGIME_COUNT][CAT_COUNT]    = {};
    uint64_t cat_calls[SF_REGIME_COUNT][CAT_COUNT] = {};
    uint64_t cat_bytes[SF_REGIME_COUNT][CAT_COUNT] = {};
    uint64_t serial_calls[SF_REGIME_COUNT]  = {};

    std::unordered_map<std::string, OpStat> op_map[SF_REGIME_COUNT];
    std::vector<PackSeen> pack_seen;

    // FITQ2 sub-breakdown
    uint64_t fq_pack_calls[SF_REGIME_COUNT]      = {};
    uint64_t fq_pack_rows[SF_REGIME_COUNT]       = {};
    uint64_t fq_pack_ns[SF_REGIME_COUNT]         = {};
    uint64_t fq_ptr_mk_dups[SF_REGIME_COUNT]     = {};
    uint64_t fq_suh_match_dups[SF_REGIME_COUNT]  = {};
    uint64_t fq_suh_diff_dups[SF_REGIME_COUNT]   = {};
    uint64_t fq_usdot_m1_ns[SF_REGIME_COUNT]     = {};
    uint64_t fq_usmmla_m2_ns[SF_REGIME_COUNT]    = {};
    uint64_t fq_reorder_ns[SF_REGIME_COUNT]      = {};

    // NPU sub-breakdown
    uint64_t npu_bg_calls   = 0;
    uint64_t npu_bg_ns      = 0;
    uint64_t npu_d_calls    = 0;
    uint64_t npu_d_ops      = 0;
    uint64_t npu_d_macs     = 0;
    uint64_t npu_d_cpy_in   = 0;
    uint64_t npu_d_rpc_ns   = 0;
    double   npu_d_dsp_in   = 0.0;
    double   npu_d_dsp_exec = 0.0;
    double   npu_d_dsp_out  = 0.0;
    uint64_t npu_d_cpy_out  = 0;

    uint64_t npu_e_calls    = 0;
    uint64_t npu_e_hot      = 0;
    uint64_t npu_e_cold_eid = 0;
    uint64_t npu_e_cpy_in   = 0;
    uint64_t npu_e_rpc_ns   = 0;
    double   npu_e_dsp_exec = 0.0;
    uint64_t npu_e_cold_ns  = 0;
    uint64_t npu_e_cpy_out  = 0;
};

ProfState g_prof;

uint64_t fnv1a_u32(const uint32_t * p, size_t n_words) {
    if (!p || n_words == 0) return 0;
    uint64_t h = 14695981039346656037ull;
    const uint8_t * b = reinterpret_cast<const uint8_t *>(p);
    const size_t nb = n_words * sizeof(uint32_t);
    for (size_t i = 0; i < nb; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h ? h : 1;
}

void norm_name(const char * src, char * dst, size_t cap) {
    if (!src || !*src) {
        std::snprintf(dst, cap, "(anon)");
        return;
    }
    size_t j = 0;
    bool in_num = false;
    for (const char * p = src; *p && j + 1 < cap; ++p) {
        if (*p >= '0' && *p <= '9') {
            if (!in_num) {
                dst[j++] = '#';
                in_num = true;
            }
        } else {
            dst[j++] = *p;
            in_num = false;
        }
    }
    dst[j] = '\0';
}

bool contains_ci(const char * hay, const char * needle) {
    if (!hay || !needle) return false;
    return std::strstr(hay, needle) != nullptr;
}

ProfCat classify_node(const struct ggml_tensor * node, int tag) {
    if (tag == SF_PROF_TAG_NPU_DENSE || tag == SF_PROF_TAG_NPU_FOLLOWER) return CAT_NPU_DENSE;
    if (tag == SF_PROF_TAG_NPU_EXP) return CAT_NPU_EXP;
    if (tag == SF_PROF_TAG_FITQ2_DENSE) return CAT_FITQ2_DENSE;
    if (tag == SF_PROF_TAG_FITQ2_EXP) return CAT_FITQ2_EXP;

    if (node->op == GGML_OP_MUL_MAT) {
        const char * s0n = (node->src[0] && node->src[0]->name[0]) ? node->src[0]->name : "";
        const char * v0n = (node->src[0] && node->src[0]->view_src && node->src[0]->view_src->name[0]) ? node->src[0]->view_src->name : "";
        if (contains_ci(s0n, "snapfit_draft_output") || contains_ci(v0n, "snapfit_draft_output") ||
            contains_ci(s0n, "shared_head") || contains_ci(v0n, "shared_head")) {
            return CAT_DRAFT_HEAD;
        }
        if (std::strcmp(s0n, "output.weight") == 0 ||
            std::strcmp(v0n, "output.weight") == 0 ||
            contains_ci(node->name, "result_output") ||
            contains_ci(s0n, "lm_head") || contains_ci(v0n, "lm_head")) {
            return CAT_LM_HEAD;
        }
        return CAT_CPU_MUL_MAT;
    }
    if (node->op == GGML_OP_MUL_MAT_ID) return CAT_CPU_MUL_MAT_ID;
    if (node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_SOFT_MAX) return CAT_ATTN_FA;
    if (node->op == GGML_OP_GATED_DELTA_NET || node->op == GGML_OP_SSM_CONV || node->op == GGML_OP_SSM_SCAN) {
        return CAT_GDN_SSM;
    }
    if (node->op == GGML_OP_CPY || node->op == GGML_OP_DUP || node->op == GGML_OP_CONT ||
        node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_SET_ROWS) {
        return CAT_COPY_ROWS;
    }
    return CAT_NORM_OTHER;
}

std::string json_escape(const char * s) {
    std::string out;
    out.reserve(std::strlen(s) + 8);
    for (const char * p = s; *p; ++p) {
        if (*p == '\\' || *p == '"') {
            out.push_back('\\');
            out.push_back(*p);
        } else if (static_cast<unsigned char>(*p) >= 0x20) {
            out.push_back(*p);
        }
    }
    return out;
}

} // namespace

extern "C" bool snapfit_profile_enabled(void) {
    int s = g_prof.init_state.load(std::memory_order_relaxed);
    if (s >= 0) return s == 1;
    const char * e = std::getenv("SNAPFIT_PROFILE");
    const int val = (e && e[0] == '1') ? 1 : 0;
    g_prof.init_state.store(val, std::memory_order_relaxed);
    if (val == 1) {
        std::lock_guard<std::mutex> lk(g_prof.mu);
        if (!g_prof.atexit_done) {
            std::atexit(snapfit_profile_dump);
            g_prof.atexit_done = true;
        }
    }
    return val == 1;
}

extern "C" uint64_t snapfit_profile_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

extern "C" void snapfit_profile_begin_graph(const struct ggml_cgraph * cgraph) {
    if (!snapfit_profile_enabled() || !cgraph) return;
    int64_t max_m = 1;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1]) {
            const struct ggml_tensor * w = n->src[0];
            const struct ggml_tensor * x = n->src[1];
            const char * wname = (w->name[0]) ? w->name : (w->view_src && w->view_src->name[0] ? w->view_src->name : "");
            if (w->ne[2] == 1 && w->ne[3] == 1 &&
                x->ne[2] == 1 && x->ne[3] == 1 &&
                w->ne[0] >= 256 && w->ne[1] >= 256 &&
                (std::strstr(wname, ".weight") != nullptr || std::strstr(wname, "output") != nullptr)) {
                if (x->ne[1] > max_m) max_m = x->ne[1];
            }
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[2]) {
            if (n->src[2]->ne[1] > max_m) max_m = n->src[2]->ne[1];
        }
    }
    const int reg = (max_m <= 1) ? SF_REGIME_DECODE : (max_m < 16 ? SF_REGIME_VERIFY : SF_REGIME_PREFILL);
    g_prof.cur_regime = reg;
    g_prof.cur_graph_t0 = snapfit_profile_now_ns();
    g_prof.cur_node_tag = SF_PROF_TAG_NONE;
    g_prof.graphs[reg] += 1;
    g_prof.pack_seen.clear();
}

extern "C" void snapfit_profile_end_graph(void) {
    if (!snapfit_profile_enabled()) return;
    if (g_prof.cur_graph_t0 > 0) {
        const uint64_t dt = snapfit_profile_now_ns() - g_prof.cur_graph_t0;
        g_prof.graph_total_ns[g_prof.cur_regime] += dt;
        g_prof.cur_graph_t0 = 0;
    }
}

extern "C" void snapfit_profile_set_node_tag(int tag) {
    g_prof.cur_node_tag = tag;
}

extern "C" void snapfit_profile_record_node(const struct ggml_tensor * node, uint64_t dt_ns, bool serial) {
    if (!node) return;
    const int reg = g_prof.cur_regime;
    const ProfCat cat = classify_node(node, g_prof.cur_node_tag);
    g_prof.cur_node_tag = SF_PROF_TAG_NONE;

    uint64_t bytes = 0;
    if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
        bytes = ggml_nbytes(node->src[0]);
    } else if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] && node->src[2]) {
        const int64_t ne_exp = std::max<int64_t>(1, node->src[0]->ne[2]);
        const int64_t active = node->src[2]->ne[0] * node->src[2]->ne[1];
        const size_t one_exp = ggml_nbytes(node->src[0]) / static_cast<size_t>(ne_exp);
        bytes = one_exp * static_cast<size_t>(std::min<int64_t>(active, ne_exp));
    } else {
        bytes = ggml_nbytes(node);
    }

    g_prof.cat_ns[reg][cat]    += dt_ns;
    g_prof.cat_calls[reg][cat] += 1;
    g_prof.cat_bytes[reg][cat] += bytes;
    if (serial) g_prof.serial_calls[reg] += 1;

    char wnorm[96];
    const struct ggml_tensor * wt = node->src[0];
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && wt) {
        norm_name(wt->name[0] ? wt->name : node->name, wnorm, sizeof(wnorm));
        const char * rtag = wt->extra ? "+repack" : "";
        char key[192];
        std::snprintf(key, sizeof(key), "%s|%s%s|%s",
                      kCatNames[cat], ggml_type_name(wt->type), rtag, wnorm);
        OpStat & st = g_prof.op_map[reg][key];
        st.ns += dt_ns;
        st.calls += 1;
        st.bytes += bytes;
    } else {
        norm_name(node->name, wnorm, sizeof(wnorm));
        char key[192];
        std::snprintf(key, sizeof(key), "%s|%s|%s",
                      kCatNames[cat], ggml_op_name(node->op), wnorm);
        OpStat & st = g_prof.op_map[reg][key];
        st.ns += dt_ns;
        st.calls += 1;
        st.bytes += bytes;
    }
}

extern "C" void snapfit_profile_fitq2_pack(
    const void * x_ptr, int M, int K, int rot_in,
    const uint32_t * suh_bits, uint64_t dt_ns) {

    const int reg = g_prof.cur_regime;
    g_prof.fq_pack_calls[reg] += 1;
    g_prof.fq_pack_rows[reg]  += static_cast<uint64_t>(std::max(1, M));
    g_prof.fq_pack_ns[reg]    += dt_ns;

    const size_t suh_words = static_cast<size_t>((K + 31) / 32);
    const uint64_t sh = fnv1a_u32(suh_bits, suh_words);
    bool ptr_dup = false;
    bool suh_match = false;
    for (const auto & prev : g_prof.pack_seen) {
        if (prev.x_ptr == x_ptr && prev.M == M && prev.K == K && prev.rot_in == rot_in) {
            ptr_dup = true;
            if (prev.suh_hash == sh) {
                suh_match = true;
                break;
            }
        }
    }
    if (ptr_dup) {
        g_prof.fq_ptr_mk_dups[reg] += 1;
        if (suh_match) {
            g_prof.fq_suh_match_dups[reg] += 1;
        } else {
            g_prof.fq_suh_diff_dups[reg] += 1;
        }
    } else if (g_prof.pack_seen.size() < 2048) {
        g_prof.pack_seen.push_back(PackSeen{x_ptr, M, K, rot_in, sh});
    }
}

extern "C" void snapfit_profile_fitq2_kernel(int M, bool is_reorder, uint64_t dt_ns) {
    const int reg = g_prof.cur_regime;
    if (is_reorder) {
        g_prof.fq_reorder_ns[reg] += dt_ns;
    } else if (M == 1) {
        g_prof.fq_usdot_m1_ns[reg] += dt_ns;
    } else {
        g_prof.fq_usmmla_m2_ns[reg] += dt_ns;
    }
}

extern "C" void snapfit_profile_npu_begin_graph(uint64_t dt_ns) {
    g_prof.npu_bg_calls += 1;
    g_prof.npu_bg_ns += dt_ns;
}

extern "C" void snapfit_profile_npu_dense(
    uint64_t copy_in_ns, uint64_t rpc_wait_ns,
    double dsp_in_ms, double dsp_exec_ms, double dsp_out_ms,
    uint64_t copy_out_ns, int np, uint64_t macs) {

    g_prof.npu_d_calls    += 1;
    g_prof.npu_d_ops      += static_cast<uint64_t>(std::max(1, np));
    g_prof.npu_d_macs     += macs;
    g_prof.npu_d_cpy_in   += copy_in_ns;
    g_prof.npu_d_rpc_ns   += rpc_wait_ns;
    g_prof.npu_d_dsp_in   += dsp_in_ms;
    g_prof.npu_d_dsp_exec += dsp_exec_ms;
    g_prof.npu_d_dsp_out  += dsp_out_ms;
    g_prof.npu_d_cpy_out  += copy_out_ns;
}

extern "C" void snapfit_profile_npu_exp(
    uint64_t copy_in_ns, uint64_t rpc_wait_ns,
    double dsp_exec_ms, uint64_t cold_cpu_ns, uint64_t copy_out_ns,
    int n_hot, int n_cold_eids) {

    g_prof.npu_e_calls    += 1;
    g_prof.npu_e_hot      += static_cast<uint64_t>(std::max(0, n_hot));
    g_prof.npu_e_cold_eid += static_cast<uint64_t>(std::max(0, n_cold_eids));
    g_prof.npu_e_cpy_in   += copy_in_ns;
    g_prof.npu_e_rpc_ns   += rpc_wait_ns;
    g_prof.npu_e_dsp_exec += dsp_exec_ms;
    g_prof.npu_e_cold_ns  += cold_cpu_ns;
    g_prof.npu_e_cpy_out  += copy_out_ns;
}

static const char * get_experts_out_path(void) {
    static const char * p = []() -> const char * {
        const char * e = std::getenv("SNAPFIT_PROFILE_EXPERTS");
        return (e && *e) ? e : nullptr;
    }();
    return p;
}

static std::mutex g_exp_prof_mu;
static std::unordered_map<std::string, std::unordered_map<int32_t, uint64_t>> g_exp_prof_counts;
static uint64_t g_exp_prof_calls = 0;

static void snapfit_profile_dump_experts_locked(const char * path) {
    if (!path || !*path || g_exp_prof_counts.empty()) return;
    struct Row {
        std::string tensor;
        int32_t     eid;
        uint64_t    count;
    };
    std::vector<Row> rows;
    for (const auto & tkv : g_exp_prof_counts) {
        for (const auto & ekv : tkv.second) {
            rows.push_back(Row{tkv.first, ekv.first, ekv.second});
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row & a, const Row & b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.tensor != b.tensor) return a.tensor < b.tensor;
        return a.eid < b.eid;
    });
    std::string tmp_path = std::string(path) + ".tmp";
    FILE * f = std::fopen(tmp_path.c_str(), "w");
    if (!f) return;
    for (const auto & r : rows) {
        std::fprintf(f, "%s\t%d\t%llu\n",
                     r.tensor.c_str(), r.eid, static_cast<unsigned long long>(r.count));
    }
    std::fclose(f);
    std::rename(tmp_path.c_str(), path);
}

static void snapfit_profile_dump_experts_atexit(void) {
    const char * path = get_experts_out_path();
    if (!path) return;
    std::lock_guard<std::mutex> lk(g_exp_prof_mu);
    snapfit_profile_dump_experts_locked(path);
}

extern "C" void snapfit_profile_expert_use(const struct ggml_tensor * node) {
    const char * path = get_experts_out_path();
    if (!path || !node || node->op != GGML_OP_MUL_MAT_ID) return;
    const struct ggml_tensor * wt  = node->src[0];
    const struct ggml_tensor * ids = node->src[2];
    if (!wt || !ids || !ids->data) return;

    const char * tname = wt->name[0] ? wt->name : node->name;
    if (!tname || !*tname) return;

    static std::once_flag once_atexit;
    std::call_once(once_atexit, []() { std::atexit(snapfit_profile_dump_experts_atexit); });

    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    std::lock_guard<std::mutex> lk(g_exp_prof_mu);
    auto & emap = g_exp_prof_counts[std::string(tname)];
    for (int64_t it = 0; it < n_tok; ++it) {
        for (int64_t ie = 0; ie < n_ids; ++ie) {
            const int32_t eid = *reinterpret_cast<const int32_t *>(
                static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
            if (eid >= 0) {
                emap[eid] += 1;
            }
        }
    }
    if ((++g_exp_prof_calls % 4096u) == 0u) {
        snapfit_profile_dump_experts_locked(path);
    }
}

extern "C" void snapfit_profile_dump(void) {
    {
        const char * exp_path = get_experts_out_path();
        if (exp_path) {
            std::lock_guard<std::mutex> lk(g_exp_prof_mu);
            snapfit_profile_dump_experts_locked(exp_path);
        }
    }
    if (!snapfit_profile_enabled()) return;
    std::lock_guard<std::mutex> lk(g_prof.mu);
    uint64_t any_graphs = 0;
    for (int r = 0; r < SF_REGIME_COUNT; ++r) any_graphs += g_prof.graphs[r];
    if (any_graphs == 0 || g_prof.dumped) return;
    g_prof.dumped = true;

    std::fprintf(stderr, "\n[snapfit-profile] ===== P0 PARETO SUMMARY =====\n");
    for (int r = 0; r < SF_REGIME_COUNT; ++r) {
        if (g_prof.graphs[r] == 0) continue;
        const double tot_ms = g_prof.graph_total_ns[r] / 1e6;
        std::fprintf(stderr, "  Regime %-12s: graphs=%llu total=%.2f ms (%.3f ms/graph)\n",
                     kRegimeNames[r],
                     static_cast<unsigned long long>(g_prof.graphs[r]),
                     tot_ms, tot_ms / static_cast<double>(g_prof.graphs[r]));
        std::vector<int> cats;
        for (int c = 0; c < CAT_COUNT; ++c) {
            if (g_prof.cat_calls[r][c] > 0) cats.push_back(c);
        }
        std::sort(cats.begin(), cats.end(), [&](int a, int b) {
            return g_prof.cat_ns[r][a] > g_prof.cat_ns[r][b];
        });
        for (int c : cats) {
            const double cms = g_prof.cat_ns[r][c] / 1e6;
            const double pct = tot_ms > 0.0 ? (100.0 * cms / tot_ms) : 0.0;
            std::fprintf(stderr, "    %-16s %8.2f ms (%5.1f%%) calls=%llu\n",
                         kCatNames[c], cms, pct,
                         static_cast<unsigned long long>(g_prof.cat_calls[r][c]));
        }
    }
    if (g_prof.fq_pack_calls[0] + g_prof.fq_pack_calls[1] + g_prof.fq_pack_calls[2] > 0) {
        for (int r = 0; r < SF_REGIME_COUNT; ++r) {
            if (g_prof.fq_pack_calls[r] == 0) continue;
            std::fprintf(stderr,
                "  FITQ2[%s]: pack=%.2f ms (%llu calls, %llu rows) | ptr_dups=%llu (suh_match=%llu, suh_diff=%llu) | usdot=%.2f ms | usmmla=%.2f ms | reorder=%.2f ms\n",
                kRegimeNames[r],
                g_prof.fq_pack_ns[r] / 1e6,
                static_cast<unsigned long long>(g_prof.fq_pack_calls[r]),
                static_cast<unsigned long long>(g_prof.fq_pack_rows[r]),
                static_cast<unsigned long long>(g_prof.fq_ptr_mk_dups[r]),
                static_cast<unsigned long long>(g_prof.fq_suh_match_dups[r]),
                static_cast<unsigned long long>(g_prof.fq_suh_diff_dups[r]),
                g_prof.fq_usdot_m1_ns[r] / 1e6,
                g_prof.fq_usmmla_m2_ns[r] / 1e6,
                g_prof.fq_reorder_ns[r] / 1e6);
        }
    }
    if (g_prof.npu_d_calls > 0 || g_prof.npu_e_calls > 0) {
        std::fprintf(stderr,
            "  NPU: begin_graph=%.2f ms (%llu) | dense calls=%llu ops=%llu (%.2fx grp) cpy_in=%.2f ms rpc=%.2f ms (dsp_in=%.2f exec=%.2f out=%.2f) cpy_out=%.2f ms | exp calls=%llu hot=%llu cold_eids=%llu rpc=%.2f ms cold_cpu=%.2f ms\n",
            g_prof.npu_bg_ns / 1e6, static_cast<unsigned long long>(g_prof.npu_bg_calls),
            static_cast<unsigned long long>(g_prof.npu_d_calls),
            static_cast<unsigned long long>(g_prof.npu_d_ops),
            g_prof.npu_d_calls ? static_cast<double>(g_prof.npu_d_ops) / static_cast<double>(g_prof.npu_d_calls) : 0.0,
            g_prof.npu_d_cpy_in / 1e6, g_prof.npu_d_rpc_ns / 1e6,
            g_prof.npu_d_dsp_in, g_prof.npu_d_dsp_exec, g_prof.npu_d_dsp_out,
            g_prof.npu_d_cpy_out / 1e6,
            static_cast<unsigned long long>(g_prof.npu_e_calls),
            static_cast<unsigned long long>(g_prof.npu_e_hot),
            static_cast<unsigned long long>(g_prof.npu_e_cold_eid),
            g_prof.npu_e_rpc_ns / 1e6,
            g_prof.npu_e_cold_ns / 1e6);
    }

    const char * out_path = std::getenv("SNAPFIT_PROFILE_OUT");
    if (!out_path || !*out_path) return;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE * f = std::fopen(tmp_path.c_str(), "w");
    if (!f) return;

    std::fprintf(f, "{\n  \"regimes\": {\n");
    for (int r = 0; r < SF_REGIME_COUNT; ++r) {
        const double tot_ms = g_prof.graph_total_ns[r] / 1e6;
        std::fprintf(f, "    \"%s\": {\n", kRegimeNames[r]);
        std::fprintf(f, "      \"graphs\": %llu,\n", static_cast<unsigned long long>(g_prof.graphs[r]));
        std::fprintf(f, "      \"total_ms\": %.3f,\n", tot_ms);
        std::fprintf(f, "      \"serial_calls\": %llu,\n", static_cast<unsigned long long>(g_prof.serial_calls[r]));
        std::fprintf(f, "      \"categories\": {\n");
        for (int c = 0; c < CAT_COUNT; ++c) {
            const double cms = g_prof.cat_ns[r][c] / 1e6;
            const double pct = tot_ms > 0.0 ? (100.0 * cms / tot_ms) : 0.0;
            std::fprintf(f, "        \"%s\": {\"ms\": %.3f, \"pct\": %.2f, \"calls\": %llu, \"mb\": %.2f}%s\n",
                         kCatNames[c], cms, pct,
                         static_cast<unsigned long long>(g_prof.cat_calls[r][c]),
                         g_prof.cat_bytes[r][c] / 1048576.0,
                         (c + 1 < CAT_COUNT) ? "," : "");
        }
        std::fprintf(f, "      },\n");
        std::fprintf(f, "      \"fitq2\": {\"pack_calls\": %llu, \"pack_rows\": %llu, \"pack_ms\": %.3f, \"ptr_mk_dups\": %llu, \"suh_match_dups\": %llu, \"suh_diff_dups\": %llu, \"usdot_m1_ms\": %.3f, \"usmmla_m2_ms\": %.3f, \"reorder_ms\": %.3f},\n",
                     static_cast<unsigned long long>(g_prof.fq_pack_calls[r]),
                     static_cast<unsigned long long>(g_prof.fq_pack_rows[r]),
                     g_prof.fq_pack_ns[r] / 1e6,
                     static_cast<unsigned long long>(g_prof.fq_ptr_mk_dups[r]),
                     static_cast<unsigned long long>(g_prof.fq_suh_match_dups[r]),
                     static_cast<unsigned long long>(g_prof.fq_suh_diff_dups[r]),
                     g_prof.fq_usdot_m1_ns[r] / 1e6,
                     g_prof.fq_usmmla_m2_ns[r] / 1e6,
                     g_prof.fq_reorder_ns[r] / 1e6);

        std::vector<std::pair<std::string, OpStat>> sorted_ops(g_prof.op_map[r].begin(), g_prof.op_map[r].end());
        std::sort(sorted_ops.begin(), sorted_ops.end(), [](const auto & a, const auto & b) {
            return a.second.ns > b.second.ns;
        });
        const size_t n_top = std::min<size_t>(sorted_ops.size(), 25);
        std::fprintf(f, "      \"top_ops\": [\n");
        for (size_t i = 0; i < n_top; ++i) {
            const double oms = sorted_ops[i].second.ns / 1e6;
            const double pct = tot_ms > 0.0 ? (100.0 * oms / tot_ms) : 0.0;
            std::fprintf(f, "        {\"op\": \"%s\", \"ms\": %.3f, \"pct\": %.2f, \"calls\": %llu, \"mb\": %.2f}%s\n",
                         json_escape(sorted_ops[i].first.c_str()).c_str(), oms, pct,
                         static_cast<unsigned long long>(sorted_ops[i].second.calls),
                         sorted_ops[i].second.bytes / 1048576.0,
                         (i + 1 < n_top) ? "," : "");
        }
        std::fprintf(f, "      ]\n    }%s\n", (r + 1 < SF_REGIME_COUNT) ? "," : "");
    }
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"npu\": {\n");
    std::fprintf(f, "    \"begin_graph_calls\": %llu, \"begin_graph_ms\": %.3f,\n",
                 static_cast<unsigned long long>(g_prof.npu_bg_calls), g_prof.npu_bg_ns / 1e6);
    std::fprintf(f, "    \"dense_calls\": %llu, \"dense_ops\": %llu, \"dense_macs\": %llu, \"dense_copy_in_ms\": %.3f, \"dense_rpc_ms\": %.3f, \"dense_dsp_in_ms\": %.3f, \"dense_dsp_exec_ms\": %.3f, \"dense_dsp_out_ms\": %.3f, \"dense_copy_out_ms\": %.3f,\n",
                 static_cast<unsigned long long>(g_prof.npu_d_calls),
                 static_cast<unsigned long long>(g_prof.npu_d_ops),
                 static_cast<unsigned long long>(g_prof.npu_d_macs),
                 g_prof.npu_d_cpy_in / 1e6, g_prof.npu_d_rpc_ns / 1e6,
                 g_prof.npu_d_dsp_in, g_prof.npu_d_dsp_exec, g_prof.npu_d_dsp_out,
                 g_prof.npu_d_cpy_out / 1e6);
    std::fprintf(f, "    \"exp_calls\": %llu, \"exp_hot_pairs\": %llu, \"exp_cold_eids\": %llu, \"exp_copy_in_ms\": %.3f, \"exp_rpc_ms\": %.3f, \"exp_dsp_exec_ms\": %.3f, \"exp_cold_cpu_ms\": %.3f, \"exp_copy_out_ms\": %.3f\n",
                 static_cast<unsigned long long>(g_prof.npu_e_calls),
                 static_cast<unsigned long long>(g_prof.npu_e_hot),
                 static_cast<unsigned long long>(g_prof.npu_e_cold_eid),
                 g_prof.npu_e_cpy_in / 1e6, g_prof.npu_e_rpc_ns / 1e6,
                 g_prof.npu_e_dsp_exec, g_prof.npu_e_cold_ns / 1e6, g_prof.npu_e_cpy_out / 1e6);
    std::fprintf(f, "  }\n}\n");
    std::fclose(f);
    std::rename(tmp_path.c_str(), out_path);
}
