// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid: Concurrent Adreno X1-45 Vulkan M=1 Decode Row-Split Coprocessor
// Uses Adreno's unified HOST_VISIBLE | HOST_COHERENT | HOST_CACHED heap (0x000f) to run
// rows [0, N_vk) on the iGPU concurrently while 8 Oryon CPU cores compute [N_vk, N).
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct Fitq2SnapMatrixView;

namespace ggml_fitq2 {
struct Fitq2A8Activations;

struct SnapfitVkDispatch {
    bool active   = false;
    int  nt_vk    = 0;
    int  slot_idx = -1;
};

// Lock-free query: returns N_vk / 16 (aligned to max(128, rot_out)/16) if this matrix
// has rows [0, N_vk) staged on Adreno Vulkan, or 0 if CPU-only.
int snapfit_vk_query_nt(const Fitq2SnapMatrixView & mat);

// Called by thread 0 only on M == 1: uploads a8 into unified VkBuffer and submits
// async GPU compute dispatch for tile-rows [0, nt_vk). Does NOT block waiting for GPU.
bool snapfit_vk_begin_m1(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    SnapfitVkDispatch & out_disp);

// Called by thread 0 after CPU threads finish their [nt_vk, nt_total) slices:
// waits for GPU fence and copies out_y[0 .. nt_vk*16) into dst_f32.
void snapfit_vk_finish_m1(
    const SnapfitVkDispatch & disp,
    float * dst_f32);

} // namespace ggml_fitq2

extern "C" {
// Stage rows [0, N_vk) of eligible large dense matrices onto Adreno Vulkan unified memory.
// Controlled by SNAPFIT_VK_SPLIT (percentage 0..50; default 0 = disabled unless set).
size_t snapfit_vk_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count);

void snapfit_vk_shutdown(void);
}
