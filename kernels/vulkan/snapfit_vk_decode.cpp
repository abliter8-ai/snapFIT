// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid: Concurrent Adreno X1-45 Vulkan M=1 Decode Row-Split Coprocessor
//
// Stages rows [0, N_vk) of large dense FITQ 2.0 matrices into Adreno unified memory
// (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED) with pre-recorded VkCommandBuffers.
// During M=1 decode, thread 0 submits the async GPU dispatch (~15 us) and joins
// threads 1..7 on CPU rows [N_vk, N); after CPU finishes, thread 0 waits on the
// GPU fence and copies out_y[0..N_vk) from cached unified RAM (< 2 us).

#include "snapfit_vk_decode.h"
#include "snapfit_repack.h"
#include "ggml_fitq2_arm_i8mm.h"
#include "ggml.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__has_include)
#if __has_include("snapfit_vk_shaders_spv.h")
#include "snapfit_vk_shaders_spv.h"
#define SNAPFIT_VK_HAS_EMBEDDED_SPV 1
#endif
#endif

namespace {

enum VkKernelKind {
    VK_KIND_FQ2    = 0,
    VK_KIND_PLAIN6 = 1,
    VK_KIND_PLAIN8 = 2,
    VK_KIND_COUNT  = 3
};

struct A8MetaGpu {
    float sx;
    int32_t sum_a;
};

struct PushConsts {
    uint32_t nt_count;
    uint32_t kt_total;
    uint32_t tiles_per_blk;
    int32_t  centre_x2;
    float    half_unit;
};

struct VkSlabBuf {
    VkBuffer       buf  = VK_NULL_HANDLE;
    VkDeviceMemory mem  = VK_NULL_HANDLE;
    uint8_t *      ptr  = nullptr;
    size_t         size = 0;
};

struct VkMatrixSlot {
    int             kind      = VK_KIND_FQ2;
    int             nt_vk     = 0;
    int             rows_vk   = 0;
    int             cols_k    = 0;
    int             tiles_blk = 8;
    int32_t         centre_x2 = 0;
    float           half_unit = 0.0f;
    VkDescriptorSet dset      = VK_NULL_HANDLE;
    VkCommandBuffer cmd       = VK_NULL_HANDLE;
};

struct VkState {
    std::mutex                                    mu;
    std::atomic<bool>                             ready{false};
    VkInstance                                    instance   = VK_NULL_HANDLE;
    VkPhysicalDevice                              phys_dev   = VK_NULL_HANDLE;
    VkDevice                                      device     = VK_NULL_HANDLE;
    uint32_t                                      q_family   = 0;
    VkQueue                                       queue      = VK_NULL_HANDLE;
    VkCommandPool                                 cmd_pool   = VK_NULL_HANDLE;
    VkDescriptorSetLayout                         ds_layout  = VK_NULL_HANDLE;
    VkPipelineLayout                              pipe_layout = VK_NULL_HANDLE;
    VkPipeline                                    pipelines[VK_KIND_COUNT] = {};
    VkDescriptorPool                              ds_pool    = VK_NULL_HANDLE;
    VkFence                                       fence      = VK_NULL_HANDLE;
    uint32_t                                      mem_type_gpu = 0; // non-cached DEVICE_LOCAL|HOST_VISIBLE|COHERENT (0x0007) for fast GPU streaming
    uint32_t                                      mem_type_io  = 0; // cached (0x000f) for fast CPU output readback
    size_t                                        min_align  = 64;
    size_t                                        max_range  = 128u << 20;

    // Shared IO buffers (persistent mapped unified memory)
    VkSlabBuf                                     buf_a8;
    VkSlabBuf                                     buf_meta;
    VkSlabBuf                                     buf_out;
    size_t                                        max_k      = 0;
    size_t                                        max_n_vk   = 0;

    // Weight + srow slabs
    std::vector<VkSlabBuf>                        w_slabs;
    VkSlabBuf                                     srow_slab;

    // Matrix registry keyed by mat.tiles_u32
    std::vector<VkMatrixSlot>                     slots;
    std::unordered_map<const void *, int>         map;
    size_t                                        total_bytes = 0;

    // Stats
    std::atomic<uint64_t>                         dispatches{0};
    std::atomic<uint64_t>                         wait_us{0};
};

VkState g_vk;

size_t read_mem_avail_mb() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            kb = static_cast<size_t>(std::strtoull(line + 13, nullptr, 10));
            break;
        }
    }
    std::fclose(f);
    return kb / 1024;
}

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

bool create_unified_buf(size_t bytes, VkBufferUsageFlags usage, uint32_t mem_type, VkSlabBuf & out) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<size_t>(bytes, 256);
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(g_vk.device, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_vk.device, out.buf, &req);
    if ((req.memoryTypeBits & (1u << mem_type)) == 0) {
        vkDestroyBuffer(g_vk.device, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(g_vk.device, &mai, nullptr, &out.mem) != VK_SUCCESS) {
        vkDestroyBuffer(g_vk.device, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(g_vk.device, out.buf, out.mem, 0) != VK_SUCCESS) {
        vkFreeMemory(g_vk.device, out.mem, nullptr);
        vkDestroyBuffer(g_vk.device, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        out.mem = VK_NULL_HANDLE;
        return false;
    }
    void * mapped = nullptr;
    if (vkMapMemory(g_vk.device, out.mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped) {
        vkFreeMemory(g_vk.device, out.mem, nullptr);
        vkDestroyBuffer(g_vk.device, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        out.mem = VK_NULL_HANDLE;
        return false;
    }
    out.ptr = static_cast<uint8_t *>(mapped);
    out.size = bci.size;
    return true;
}

void destroy_buf(VkSlabBuf & b) {
    if (!g_vk.device) return;
    if (b.ptr && b.mem) vkUnmapMemory(g_vk.device, b.mem);
    if (b.buf) vkDestroyBuffer(g_vk.device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(g_vk.device, b.mem, nullptr);
    b = {};
}

bool load_spv_bytes(int kind, std::vector<uint32_t> & words) {
    const char * dir = std::getenv("SNAPFIT_VK_SHADER_DIR");
    const char * fname = (kind == VK_KIND_FQ2)    ? "vk_fitq2_fq2.spv"
                       : (kind == VK_KIND_PLAIN6) ? "vk_fitq2_plain6.spv"
                                                  : "vk_fitq2_plain8.spv";
    if (dir && *dir) {
        std::string path = std::string(dir) + "/" + fname;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (f.is_open()) {
            const std::streamsize sz = f.tellg();
            if (sz > 0 && (sz % 4) == 0) {
                f.seekg(0);
                words.resize(static_cast<size_t>(sz / 4));
                f.read(reinterpret_cast<char *>(words.data()), sz);
                return true;
            }
        }
    }
#ifdef SNAPFIT_VK_HAS_EMBEDDED_SPV
    const uint32_t * src = nullptr;
    size_t nwords = 0;
    if (kind == VK_KIND_FQ2) {
        src = kSpvVkFitq2Fq2;
        nwords = sizeof(kSpvVkFitq2Fq2) / sizeof(uint32_t);
    } else if (kind == VK_KIND_PLAIN6) {
        src = kSpvVkFitq2Plain6;
        nwords = sizeof(kSpvVkFitq2Plain6) / sizeof(uint32_t);
    } else {
        src = kSpvVkFitq2Plain8;
        nwords = sizeof(kSpvVkFitq2Plain8) / sizeof(uint32_t);
    }
    words.assign(src, src + nwords);
    return true;
#else
    return false;
#endif
}

void shutdown_locked() {
    g_vk.ready.store(false, std::memory_order_release);
    if (g_vk.device) {
        vkDeviceWaitIdle(g_vk.device);
        const uint64_t nd = g_vk.dispatches.load(std::memory_order_relaxed);
        if (nd > 0) {
            const uint64_t wu = g_vk.wait_us.load(std::memory_order_relaxed);
            std::fprintf(stderr, "[snapfit-vk] stats: dispatches=%llu avg_wait=%.1f us\n",
                         static_cast<unsigned long long>(nd),
                         static_cast<double>(wu) / static_cast<double>(nd));
        }
        for (auto & s : g_vk.w_slabs) destroy_buf(s);
        g_vk.w_slabs.clear();
        destroy_buf(g_vk.srow_slab);
        destroy_buf(g_vk.buf_a8);
        destroy_buf(g_vk.buf_meta);
        destroy_buf(g_vk.buf_out);
        if (g_vk.fence)       vkDestroyFence(g_vk.device, g_vk.fence, nullptr);
        if (g_vk.ds_pool)     vkDestroyDescriptorPool(g_vk.device, g_vk.ds_pool, nullptr);
        for (int k = 0; k < VK_KIND_COUNT; ++k) {
            if (g_vk.pipelines[k]) vkDestroyPipeline(g_vk.device, g_vk.pipelines[k], nullptr);
            g_vk.pipelines[k] = VK_NULL_HANDLE;
        }
        if (g_vk.pipe_layout) vkDestroyPipelineLayout(g_vk.device, g_vk.pipe_layout, nullptr);
        if (g_vk.ds_layout)   vkDestroyDescriptorSetLayout(g_vk.device, g_vk.ds_layout, nullptr);
        if (g_vk.cmd_pool)    vkDestroyCommandPool(g_vk.device, g_vk.cmd_pool, nullptr);
        vkDestroyDevice(g_vk.device, nullptr);
    }
    if (g_vk.instance) vkDestroyInstance(g_vk.instance, nullptr);

    g_vk.instance = VK_NULL_HANDLE;
    g_vk.phys_dev = VK_NULL_HANDLE;
    g_vk.device = VK_NULL_HANDLE;
    g_vk.queue = VK_NULL_HANDLE;
    g_vk.cmd_pool = VK_NULL_HANDLE;
    g_vk.ds_layout = VK_NULL_HANDLE;
    g_vk.pipe_layout = VK_NULL_HANDLE;
    g_vk.ds_pool = VK_NULL_HANDLE;
    g_vk.fence = VK_NULL_HANDLE;
    g_vk.slots.clear();
    g_vk.map.clear();
    g_vk.total_bytes = 0;
    g_vk.dispatches.store(0, std::memory_order_relaxed);
    g_vk.wait_us.store(0, std::memory_order_relaxed);
}

bool init_vulkan_device() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "snapfit-vk";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &g_vk.instance) != VK_SUCCESS) {
        return false;
    }

    uint32_t n_dev = 0;
    vkEnumeratePhysicalDevices(g_vk.instance, &n_dev, nullptr);
    if (n_dev == 0) return false;
    std::vector<VkPhysicalDevice> devs(n_dev);
    vkEnumeratePhysicalDevices(g_vk.instance, &n_dev, devs.data());

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties chosen_props{};
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            chosen = d;
            chosen_props = p;
            break;
        }
    }
    if (!chosen) {
        std::fprintf(stderr, "[snapfit-vk] no hardware GPU found (skipping llvmpipe/CPU)\n");
        return false;
    }
    g_vk.phys_dev = chosen;
    g_vk.min_align = std::max<size_t>(64, chosen_props.limits.minStorageBufferOffsetAlignment);
    g_vk.max_range = std::min<size_t>(512u << 20, chosen_props.limits.maxStorageBufferRange);

    // Check Vulkan 1.3 shaderIntegerDotProduct feature
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(chosen, &f2);
    if (!f13.shaderIntegerDotProduct) {
        std::fprintf(stderr, "[snapfit-vk] GPU %s lacks shaderIntegerDotProduct\n", chosen_props.deviceName);
        return false;
    }

    // Find compute queue family
    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &n_qf, qfs.data());
    bool found_q = false;
    for (uint32_t i = 0; i < n_qf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            g_vk.q_family = i;
            found_q = true;
            break;
        }
    }
    if (!found_q) return false;

    // Pick TWO unified memory types:
    //  - mem_type_gpu: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT WITHOUT HOST_CACHED (0x0007)
    //    so GPU streams weight slabs directly from LPDDR5X without snooping CPU caches!
    //  - mem_type_io:  with HOST_CACHED (0x000f) for fast CPU output readback.
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(chosen, &mp);
    const VkMemoryPropertyFlags base_coh =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool found_gpu = false, found_io = false;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto f = mp.memoryTypes[i].propertyFlags;
        if (!found_gpu && (f & base_coh) == base_coh && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
            g_vk.mem_type_gpu = i;
            found_gpu = true;
        }
        if (!found_io && (f & (base_coh | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) == (base_coh | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
            g_vk.mem_type_io = i;
            found_io = true;
        }
    }
    if (!found_gpu && found_io) { g_vk.mem_type_gpu = g_vk.mem_type_io; found_gpu = true; }
    if (!found_io && found_gpu) { g_vk.mem_type_io = g_vk.mem_type_gpu; found_io = true; }
    if (!found_gpu) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                g_vk.mem_type_gpu = g_vk.mem_type_io = i;
                found_gpu = found_io = true;
                break;
            }
        }
    }
    if (!found_gpu) return false;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = g_vk.q_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.shaderIntegerDotProduct = VK_TRUE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(chosen, &dci, nullptr, &g_vk.device) != VK_SUCCESS) {
        return false;
    }
    vkGetDeviceQueue(g_vk.device, g_vk.q_family, 0, &g_vk.queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = g_vk.q_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(g_vk.device, &cpci, nullptr, &g_vk.cmd_pool) != VK_SUCCESS) return false;

    // 5 storage buffers: w_data, srow, a_q8, a_meta, out_y
    VkDescriptorSetLayoutBinding binds[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g_vk.device, &dslci, nullptr, &g_vk.ds_layout) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConsts);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &g_vk.ds_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(g_vk.device, &plci, nullptr, &g_vk.pipe_layout) != VK_SUCCESS) return false;

    for (int k = 0; k < VK_KIND_COUNT; ++k) {
        std::vector<uint32_t> spv;
        if (!load_spv_bytes(k, spv)) {
            std::fprintf(stderr, "[snapfit-vk] missing SPIR-V shader kind=%d\n", k);
            return false;
        }
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(g_vk.device, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pci.layout = g_vk.pipe_layout;
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = sm;
        pci.stage.pName = "main";
        VkResult r = vkCreateComputePipelines(g_vk.device, VK_NULL_HANDLE, 1, &pci, nullptr, &g_vk.pipelines[k]);
        vkDestroyShaderModule(g_vk.device, sm, nullptr);
        if (r != VK_SUCCESS) return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_vk.device, &fci, nullptr, &g_vk.fence) != VK_SUCCESS) return false;

    std::fprintf(stderr, "[snapfit-vk] device: %s (gpuMem=%u/0x%x ioMem=%u/0x%x align=%zu maxRange=%zu MiB)\n",
                 chosen_props.deviceName,
                 g_vk.mem_type_gpu, mp.memoryTypes[g_vk.mem_type_gpu].propertyFlags,
                 g_vk.mem_type_io, mp.memoryTypes[g_vk.mem_type_io].propertyFlags,
                 g_vk.min_align, g_vk.max_range >> 20);
    return true;
}

void pack_plain6_or_8_rows(const Fitq2SnapMatrixView & v, int nt_vk, int vk_kind, uint8_t * dst) {
    const int kt_total = v.cols_k / 16;
    const int W = v.words_per_tile;
    uint8_t q256[256];
    const size_t bpt = (vk_kind == VK_KIND_PLAIN8) ? 256u : 192u;
    for (int nt = 0; nt < nt_vk; ++nt) {
        for (int kt = 0; kt < kt_total; ++kt) {
            const uint32_t * tw = v.tiles_u32 + (static_cast<size_t>(nt) * kt_total + kt) * W;
            fitq2::decode_tile_u8(v.code_id, tw, q256);
            uint8_t * d = dst + (static_cast<size_t>(nt) * kt_total + kt) * bpt;
            if (vk_kind == VK_KIND_PLAIN8) {
                std::memcpy(d, q256, 256);
            } else {
                for (int p = 0; p < 8; ++p) {
                    const uint8_t * r0 = q256 + (2 * p + 0) * 16;
                    const uint8_t * r1 = q256 + (2 * p + 1) * 16;
                    for (int k = 0; k < 16; ++k) {
                        d[p * 16 + k] = static_cast<uint8_t>((r0[k] & 0x0Fu) | ((r1[k] & 0x0Fu) << 4));
                    }
                }
                for (int q = 0; q < 4; ++q) {
                    const uint8_t * r0 = q256 + (4 * q + 0) * 16;
                    const uint8_t * r1 = q256 + (4 * q + 1) * 16;
                    const uint8_t * r2 = q256 + (4 * q + 2) * 16;
                    const uint8_t * r3 = q256 + (4 * q + 3) * 16;
                    for (int k = 0; k < 16; ++k) {
                        d[128 + q * 16 + k] = static_cast<uint8_t>(
                              ((r0[k] >> 4) & 3u)
                            | (((r1[k] >> 4) & 3u) << 2)
                            | (((r2[k] >> 4) & 3u) << 4)
                            | (((r3[k] >> 4) & 3u) << 6));
                    }
                }
            }
        }
    }
}

struct VkCand {
    Fitq2SnapMatrixView view{};
    int                 vk_kind  = VK_KIND_FQ2;
    int                 nt_vk    = 0;
    size_t              w_bytes  = 0;
    size_t              sr_bytes = 0;
    const uint8_t *     rp_src   = nullptr;
};

} // namespace

namespace ggml_fitq2 {

int snapfit_vk_query_nt(const Fitq2SnapMatrixView & mat) {
    if (!g_vk.ready.load(std::memory_order_acquire)) return 0;
    const auto it = g_vk.map.find(mat.tiles_u32);
    if (it == g_vk.map.end()) return 0;
    return g_vk.slots[static_cast<size_t>(it->second)].nt_vk;
}

bool snapfit_vk_begin_m1(
    const Fitq2SnapMatrixView & mat,
    const Fitq2A8Activations & a8,
    SnapfitVkDispatch & out_disp) {

    out_disp = {};
    if (a8.M != 1 || a8.a8_block != 128 || (mat.cols_k % 128) != 0 ||
        !g_vk.ready.load(std::memory_order_acquire)) {
        return false;
    }
    const auto it = g_vk.map.find(mat.tiles_u32);
    if (it == g_vk.map.end()) return false;

    const int slot_idx = it->second;
    const VkMatrixSlot & sl = g_vk.slots[static_cast<size_t>(slot_idx)];
    if (sl.cols_k != mat.cols_k) return false;

    // Upload quantized activations into persistent unified memory (~4 KB)
    std::memcpy(g_vk.buf_a8.ptr, a8.q8_linear.data(), static_cast<size_t>(sl.cols_k));
    auto * meta_dst = reinterpret_cast<A8MetaGpu *>(g_vk.buf_meta.ptr);
    const int n_blk = a8.blocks_per_row;
    for (int kb = 0; kb < n_blk; ++kb) {
        meta_dst[kb].sx = a8.sx[kb];
        meta_dst[kb].sum_a = a8.sum_a[kb];
    }

    vkResetFences(g_vk.device, 1, &g_vk.fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sl.cmd;
    if (vkQueueSubmit(g_vk.queue, 1, &si, g_vk.fence) != VK_SUCCESS) {
        return false;
    }

    out_disp.active = true;
    out_disp.nt_vk = sl.nt_vk;
    out_disp.slot_idx = slot_idx;
    return true;
}

void snapfit_vk_finish_m1(
    const SnapfitVkDispatch & disp,
    float * dst_f32) {

    if (!disp.active || disp.slot_idx < 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    vkWaitForFences(g_vk.device, 1, &g_vk.fence, VK_TRUE, UINT64_MAX);
    const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    g_vk.dispatches.fetch_add(1, std::memory_order_relaxed);
    g_vk.wait_us.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);

    const VkMatrixSlot & sl = g_vk.slots[static_cast<size_t>(disp.slot_idx)];
    std::memcpy(dst_f32, g_vk.buf_out.ptr, static_cast<size_t>(sl.rows_vk) * sizeof(float));
}

} // namespace ggml_fitq2

extern "C" size_t snapfit_vk_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count) {

    std::lock_guard<std::mutex> lock(g_vk.mu);
    shutdown_locked();

    const char * sp_env = std::getenv("SNAPFIT_VK_SPLIT");
    const int split_pct = (sp_env && *sp_env) ? std::atoi(sp_env) : 0;
    if (split_pct <= 0 || split_pct > 50 || !tensors || count == 0) {
        return 0;
    }
    const char * min_env = std::getenv("SNAPFIT_VK_MIN_ELEMS");
    const size_t min_elems = (min_env && *min_env) ? std::strtoull(min_env, nullptr, 10) : 16000000ull;
    const char * fq2_only_env = std::getenv("SNAPFIT_VK_FQ2_ONLY");
    const bool fq2_only = (fq2_only_env && std::atoi(fq2_only_env) > 0);
    const char * max_mb_env = std::getenv("SNAPFIT_VK_MAX_MB");

    if (!init_vulkan_device()) {
        shutdown_locked();
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<VkCand> cands;
    std::unordered_map<const void *, bool> seen;
    size_t max_k = 0, max_n_vk = 0;

    for (size_t i = 0; i < count; ++i) {
        const ggml_tensor * w = tensors[i];
        if (!w || !w->data) continue;
        const size_t nb = ggml_nbytes(w);
        if (nb < 64) continue;
        if (*reinterpret_cast<const uint32_t *>(w->data) != FITQ2_SNAP_MATRIX_MAGIC) continue;
        Fitq2SnapMatrixView v{};
        if (!fitq2_snap_validate_matrix_slab(w->data, nb, &v)) continue;
        if ((v.flags & FITQ2_FLAG_REORDER_DELTANET_24x3) != 0) continue;
        if ((v.cols_k % 128) != 0 || (v.rows_n % 128) != 0) continue;
        if (static_cast<size_t>(v.rows_n) * static_cast<size_t>(v.cols_k) < min_elems) continue;
        if (!seen.emplace(v.tiles_u32, true).second) continue;

        const int align_rows = std::max(128, v.rot_out);
        if ((v.rows_n % align_rows) != 0) continue;
        int rows_vk = ((v.rows_n * split_pct) / 100 / align_rows) * align_rows;
        if (rows_vk < align_rows) rows_vk = align_rows;
        if (rows_vk >= v.rows_n) continue;
        const int nt_vk = rows_vk / 16;

        int vk_kind = -1;
        const uint8_t * rp_src = nullptr;
        size_t rp_bytes = 0;
        if (v.code_id == fitq2::CODE_FQ2) {
            vk_kind = VK_KIND_FQ2;
        } else if (!fq2_only) {
            const int rp_kind = snapfit_repack_lookup_raw(v.tiles_u32, &rp_src, &rp_bytes);
            if (rp_kind == 6) {
                vk_kind = VK_KIND_PLAIN6;
            } else if (rp_kind == 8) {
                vk_kind = VK_KIND_PLAIN8;
            } else if (v.code_id == fitq2::CODE_FQ5 || v.code_id == fitq2::CODE_FQ5P5 ||
                       v.code_id == fitq2::CODE_FQ6 || v.code_id == fitq2::CODE_PLAIN8) {
                vk_kind = VK_KIND_PLAIN8;
                rp_src = nullptr;
            } else if (v.code_id != fitq2::CODE_FQ0P5 && v.code_id != fitq2::CODE_FQ0P75) {
                vk_kind = VK_KIND_PLAIN6;
                rp_src = nullptr;
            }
        }
        if (vk_kind < 0) continue;

        const size_t bpt = (vk_kind == VK_KIND_FQ2) ? 64u : (vk_kind == VK_KIND_PLAIN6 ? 192u : 256u);
        const size_t n_tiles_vk = static_cast<size_t>(nt_vk) * static_cast<size_t>(v.cols_k / 16);
        VkCand c;
        c.view = v;
        c.vk_kind = vk_kind;
        c.nt_vk = nt_vk;
        c.w_bytes = n_tiles_vk * bpt;
        c.sr_bytes = static_cast<size_t>(rows_vk) * sizeof(float);
        c.rp_src = rp_src;
        cands.push_back(c);
        max_k = std::max(max_k, static_cast<size_t>(v.cols_k));
        max_n_vk = std::max(max_n_vk, static_cast<size_t>(rows_vk));
    }

    if (cands.empty()) {
        shutdown_locked();
        return 0;
    }

    size_t budget_mb = 3072;
    if (max_mb_env && *max_mb_env) {
        budget_mb = static_cast<size_t>(std::max(0, std::atoi(max_mb_env)));
    } else {
        const size_t avail = read_mem_avail_mb();
        budget_mb = (avail > 3500) ? std::min<size_t>(3072, avail - 3500) : 0;
    }
    const size_t budget_bytes = budget_mb << 20;

    // Group candidates into weight slabs <= max_range within budget
    struct Placed {
        size_t cand_idx;
        size_t slab_idx;
        size_t w_off;
        size_t sr_off;
    };
    std::vector<Placed> placed;
    std::vector<size_t> slab_sizes;
    size_t srow_total = 0;
    size_t total_w = 0;

    for (size_t i = 0; i < cands.size(); ++i) {
        const size_t wb = align_up(cands[i].w_bytes, g_vk.min_align);
        const size_t sb = align_up(cands[i].sr_bytes, g_vk.min_align);
        if (total_w + wb + srow_total + sb > budget_bytes) continue;
        if (slab_sizes.empty() || slab_sizes.back() + wb > g_vk.max_range) {
            slab_sizes.push_back(0);
        }
        Placed p;
        p.cand_idx = i;
        p.slab_idx = slab_sizes.size() - 1;
        p.w_off = slab_sizes.back();
        p.sr_off = srow_total;
        slab_sizes.back() += wb;
        srow_total += sb;
        total_w += wb;
        placed.push_back(p);
    }

    if (placed.empty()) {
        shutdown_locked();
        return 0;
    }

    // Allocate shared IO buffers + srow slab + weight slabs
    g_vk.max_k = max_k;
    g_vk.max_n_vk = max_n_vk;
    if (!create_unified_buf(align_up(max_k, 256), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_vk.mem_type_gpu, g_vk.buf_a8) ||
        !create_unified_buf(align_up((max_k / 128) * sizeof(A8MetaGpu), 256), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_vk.mem_type_gpu, g_vk.buf_meta) ||
        !create_unified_buf(align_up(max_n_vk * sizeof(float), 256), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_vk.mem_type_io, g_vk.buf_out) ||
        !create_unified_buf(srow_total, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_vk.mem_type_gpu, g_vk.srow_slab)) {
        shutdown_locked();
        return 0;
    }

    g_vk.w_slabs.resize(slab_sizes.size());
    for (size_t s = 0; s < slab_sizes.size(); ++s) {
        if (!create_unified_buf(slab_sizes[s], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_vk.mem_type_gpu, g_vk.w_slabs[s])) {
            shutdown_locked();
            return 0;
        }
    }

    // Create descriptor pool
    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = static_cast<uint32_t>(placed.size() * 5);
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = static_cast<uint32_t>(placed.size());
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(g_vk.device, &dpci, nullptr, &g_vk.ds_pool) != VK_SUCCESS) {
        shutdown_locked();
        return 0;
    }

    std::vector<VkDescriptorSetLayout> layouts(placed.size(), g_vk.ds_layout);
    std::vector<VkDescriptorSet> dsets(placed.size());
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = g_vk.ds_pool;
    dsai.descriptorSetCount = static_cast<uint32_t>(placed.size());
    dsai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(g_vk.device, &dsai, dsets.data()) != VK_SUCCESS) {
        shutdown_locked();
        return 0;
    }

    std::vector<VkCommandBuffer> cmds(placed.size());
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g_vk.cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = static_cast<uint32_t>(placed.size());
    if (vkAllocateCommandBuffers(g_vk.device, &cbai, cmds.data()) != VK_SUCCESS) {
        shutdown_locked();
        return 0;
    }

    g_vk.slots.resize(placed.size());
    g_vk.map.reserve(placed.size() * 2);
    size_t cnt_fq2 = 0, cnt_p6 = 0, cnt_p8 = 0;

    for (size_t idx = 0; idx < placed.size(); ++idx) {
        const Placed & pl = placed[idx];
        const VkCand & c = cands[pl.cand_idx];
        uint8_t * w_dst = g_vk.w_slabs[pl.slab_idx].ptr + pl.w_off;
        uint8_t * sr_dst = g_vk.srow_slab.ptr + pl.sr_off;

        if (c.vk_kind == VK_KIND_FQ2) {
            std::memcpy(w_dst, c.view.tiles_u32, c.w_bytes);
            ++cnt_fq2;
        } else if (c.rp_src) {
            std::memcpy(w_dst, c.rp_src, c.w_bytes);
            if (c.vk_kind == VK_KIND_PLAIN6) ++cnt_p6; else ++cnt_p8;
        } else {
            pack_plain6_or_8_rows(c.view, c.nt_vk, c.vk_kind, w_dst);
            if (c.vk_kind == VK_KIND_PLAIN6) ++cnt_p6; else ++cnt_p8;
        }
        std::memcpy(sr_dst, c.view.srow_f32, c.sr_bytes);

        VkMatrixSlot & sl = g_vk.slots[idx];
        sl.kind = c.vk_kind;
        sl.nt_vk = c.nt_vk;
        sl.rows_vk = c.nt_vk * 16;
        sl.cols_k = c.view.cols_k;
        sl.tiles_blk = 8;
        sl.centre_x2 = c.view.centre_x2;
        sl.half_unit = 0.5f * c.view.unit;
        sl.dset = dsets[idx];
        sl.cmd = cmds[idx];

        VkDescriptorBufferInfo dbis[5]{};
        dbis[0] = { g_vk.w_slabs[pl.slab_idx].buf, pl.w_off, c.w_bytes };
        dbis[1] = { g_vk.srow_slab.buf, pl.sr_off, c.sr_bytes };
        dbis[2] = { g_vk.buf_a8.buf, 0, VK_WHOLE_SIZE };
        dbis[3] = { g_vk.buf_meta.buf, 0, VK_WHOLE_SIZE };
        dbis[4] = { g_vk.buf_out.buf, 0, VK_WHOLE_SIZE };

        VkWriteDescriptorSet writes[5]{};
        for (uint32_t b = 0; b < 5; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = sl.dset;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo = &dbis[b];
        }
        vkUpdateDescriptorSets(g_vk.device, 5, writes, 0, nullptr);

        // Pre-record command buffer for zero-overhead decode submission
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(sl.cmd, &cbbi);
        vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipelines[sl.kind]);
        vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout,
                                0, 1, &sl.dset, 0, nullptr);
        PushConsts pc{};
        pc.nt_count = static_cast<uint32_t>(sl.nt_vk);
        pc.kt_total = static_cast<uint32_t>(sl.cols_k / 16);
        pc.tiles_per_blk = 8u;
        pc.centre_x2 = sl.centre_x2;
        pc.half_unit = sl.half_unit;
        vkCmdPushConstants(sl.cmd, g_vk.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(sl.cmd, static_cast<uint32_t>(sl.nt_vk), 1, 1);

        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(sl.cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(sl.cmd);

        g_vk.map.emplace(c.view.tiles_u32, static_cast<int>(idx));
    }

    g_vk.total_bytes = total_w + srow_total;
    g_vk.ready.store(true, std::memory_order_release);
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[snapfit-vk] ready: %zu/%zu matrices (split=%d%%, fq2=%zu p6=%zu p8=%zu, %.1f MiB in %zu slabs) in %.2f s\n",
        placed.size(), cands.size(), split_pct, cnt_fq2, cnt_p6, cnt_p8,
        static_cast<double>(g_vk.total_bytes) / (1024.0 * 1024.0),
        g_vk.w_slabs.size(), dt_s);
    (void)names;
    return placed.size();
}

extern "C" void snapfit_vk_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_vk.mu);
    shutdown_locked();
}
