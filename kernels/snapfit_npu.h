// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid Phase 1: Multi-process Hexagon v73 NPU Coprocessor Client (IP-540/IP-549 npud ABI)
// Offloads eligible 2D dense and shared-expert matrices (FTQ2 and native GGUF) during prefill
// across N independent npud coprocessor sockets, with optional grouped Q+K+V / gate+up dispatch.
#pragma once

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_cgraph;
struct ggml_tensor;
struct ggml_compute_params;

#ifndef SNAPFIT_NPU_VISIBILITY
#define SNAPFIT_NPU_VISIBILITY __attribute__((visibility("default")))
#endif

// Initialize Hexagon v73 npud connections and stage eligible model weights.
// Reads SNAPFIT_NPU (comma-separated AF_UNIX SOCK_SEQPACKET socket paths).
// Returns true when >= 1 npud socket is active and >= 1 weight is staged.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count);

// Single-threaded graph pre-pass called at the entry of ggml_graph_compute().
// Detects sibling MUL_MAT nodes sharing src[1] on the same NpuProc (e.g. Q+K+V, gate+up)
// so the leader executes one grouped IP540_RUN RPC.
SNAPFIT_NPU_VISIBILITY void snapfit_npu_begin_graph(const struct ggml_cgraph * cgraph);

// Thread-safe mul_mat intercept called identically by all params->nth worker threads.
// Returns true if the NPU executed dst (all workers waited and copied output).
// Returns false immediately before any barrier if the tensor/shape stays on CPU.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_try_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst);

// Thread-safe FTQG MUL_MAT_ID (MoE routed experts) intercept using IP540_RUNID.
// Sends hot experts non-blocking to Hexagon NPU while CPU computes cold experts concurrently.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_try_mul_mat_id(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst);

// Idempotently send IP540_BYE, unmap shared buffers, and close npud sockets.
SNAPFIT_NPU_VISIBILITY void snapfit_npu_shutdown(void);

#ifdef __cplusplus
}
#endif
