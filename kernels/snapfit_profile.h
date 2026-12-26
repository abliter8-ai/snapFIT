// SPDX-License-Identifier: Apache-2.0
// snapFIT IP-623 Phase 0 (P0): Opt-in zero-overhead-when-off performance & traffic profiler.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_cgraph;
struct ggml_tensor;

#ifndef SNAPFIT_PROF_API
#define SNAPFIT_PROF_API __attribute__((visibility("default")))
#endif

enum {
    SF_PROF_TAG_NONE         = 0,
    SF_PROF_TAG_NPU_DENSE    = 1,
    SF_PROF_TAG_NPU_FOLLOWER = 2,
    SF_PROF_TAG_NPU_EXP      = 3,
    SF_PROF_TAG_FITQ2_DENSE  = 4,
    SF_PROF_TAG_FITQ2_EXP    = 5,
};

enum {
    SF_REGIME_DECODE  = 0, // max_M == 1
    SF_REGIME_VERIFY  = 1, // max_M in 2..15
    SF_REGIME_PREFILL = 2, // max_M >= 16
    SF_REGIME_COUNT   = 3,
};

SNAPFIT_PROF_API bool     snapfit_profile_enabled(void);
SNAPFIT_PROF_API uint64_t snapfit_profile_now_ns(void);
SNAPFIT_PROF_API void     snapfit_profile_begin_graph(const struct ggml_cgraph * cgraph);
SNAPFIT_PROF_API void     snapfit_profile_end_graph(void);
SNAPFIT_PROF_API void     snapfit_profile_set_node_tag(int tag);
SNAPFIT_PROF_API void     snapfit_profile_record_node(const struct ggml_tensor * node, uint64_t dt_ns, bool serial);

SNAPFIT_PROF_API void snapfit_profile_fitq2_pack(
    const void * x_ptr, int M, int K, int rot_in,
    const uint32_t * suh_bits, uint64_t dt_ns);
SNAPFIT_PROF_API void snapfit_profile_fitq2_kernel(int M, bool is_reorder, uint64_t dt_ns);

SNAPFIT_PROF_API void snapfit_profile_npu_begin_graph(uint64_t dt_ns);
SNAPFIT_PROF_API void snapfit_profile_npu_dense(
    uint64_t copy_in_ns, uint64_t rpc_wait_ns,
    double dsp_in_ms, double dsp_exec_ms, double dsp_out_ms,
    uint64_t copy_out_ns, int np, uint64_t macs);
SNAPFIT_PROF_API void snapfit_profile_npu_exp(
    uint64_t copy_in_ns, uint64_t rpc_wait_ns,
    double dsp_exec_ms, uint64_t cold_cpu_ns, uint64_t copy_out_ns,
    int n_hot, int n_cold_eids);

SNAPFIT_PROF_API void snapfit_profile_expert_use(const struct ggml_tensor * node);

SNAPFIT_PROF_API void snapfit_profile_dump(void);

#ifdef __cplusplus
}
#endif
