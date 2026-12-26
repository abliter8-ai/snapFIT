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

// Optional raw un-repacked GGUF reader for tensors whose runtime buffer was transformed
// in place (e.g. CPU_REPACK with tensor->extra != nullptr).
// If dst_buf == nullptr and mmap is available, returns the mapped base + offset directly.
// Otherwise reads len bytes from [offset, offset + len) into dst_buf and returns dst_buf.
typedef const void * (*snapfit_npu_raw_reader_fn)(
    void * user_ctx,
    const char * name,
    const struct ggml_tensor * tensor,
    size_t offset,
    size_t len,
    void * dst_buf);

// Initialize Hexagon v73 npud connections and stage eligible model weights.
// Reads SNAPFIT_NPU (comma-separated AF_UNIX SOCK_SEQPACKET socket paths).
// Returns true when >= 1 npud socket is active and >= 1 weight is staged.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count);

SNAPFIT_NPU_VISIBILITY bool snapfit_npu_init_model_ex(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count,
    snapfit_npu_raw_reader_fn raw_reader,
    void * raw_reader_ctx);

// Single-threaded graph pre-pass called at the entry of ggml_graph_compute().
// Detects sibling MUL_MAT nodes sharing src[1] on the same NpuProc (e.g. Q+K+V, gate+up),
// plans zero-copy IOBUF regions (SNAPFIT_NPU_ZC), and schedules async dispatch (SNAPFIT_NPU_ASYNC).
SNAPFIT_NPU_VISIBILITY void snapfit_npu_begin_graph(const struct ggml_cgraph * cgraph);

// Fast predicate checked by worker threads in ggml_graph_compute_thread() before barriers.
// Returns true when node_n (or fused successor) has async NPU waits scheduled.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_has_wait(int node_n);

// Thread-safe wait/drain/copy called by all threads when snapfit_npu_has_wait(node_n) is true.
SNAPFIT_NPU_VISIBILITY void snapfit_npu_before_node(
    const struct ggml_compute_params * params,
    const struct ggml_cgraph * cgraph,
    int node_n);

// End-of-graph lifecycle hook: drains any remaining async NPU RPCs and restores
// tensor->data pointers temporarily redirected into NPU IOBUF.
SNAPFIT_NPU_VISIBILITY void snapfit_npu_end_graph(void);

// Thread-safe mul_mat intercept called identically by all params->nth worker threads.
// Returns true if the NPU executed dst (all workers waited and copied output).
// Returns false immediately before any barrier if the tensor/shape stays on CPU.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_try_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst);

// Thread-safe FTQG + standard GGUF MUL_MAT_ID (MoE routed experts) intercept using IP540_RUNID.
// Sends hot experts non-blocking to Hexagon NPU while CPU computes cold experts concurrently.
SNAPFIT_NPU_VISIBILITY bool snapfit_npu_try_mul_mat_id(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst);

// CPU cold-expert 2D MUL_MAT fallback entry implemented in ggml-cpu.c.
SNAPFIT_NPU_VISIBILITY void snapfit_cpu_fallback_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst);

// Idempotently send IP540_BYE, unmap shared buffers, and close npud sockets.
SNAPFIT_NPU_VISIBILITY void snapfit_npu_shutdown(void);

#ifdef __cplusplus
}
#endif
