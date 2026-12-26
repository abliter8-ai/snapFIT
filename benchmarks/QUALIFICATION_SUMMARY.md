# snapFIT Qualification Summary — Qualcomm Snapdragon X (`X1-26-100` Purwa, 32 GB)

**Engine:** `snapFIT build12-vk` (`llama.cpp` `075e6c75`, ARMv8.6-A `oryon-1+i8mm+dotprod`, zero-spill `ggml_fitq2_arm_i8mm.cpp` compiled with `-fno-schedule-insns`, priority-filtered selective CPU repacker `snapfit_repack.cpp`, multi-process Hexagon `v73` `npud` prefill bridge `snapfit_npu.cpp`).  
**Kernel parity:** `test-fitq2-arm` **16/16 PASS** across all FITQ 2.0 codes (`fq0p5`..`fq6` and `plain8`).  
**Hardware:** Qualcomm Snapdragon X `X1-26-100` Purwa (8-core Oryon CPU, Hexagon `v73` CDSP NPU, Adreno `X1-45` iGPU, 32 GB LPDDR5X-8448 unified memory, 30.7 GiB usable, 135 GB/s peak bandwidth, Ubuntu 26.04.1 LTS with Qualcomm `memlat` memory governor).

## 1. Seven-Model FITQ 2.0 Qualification Matrix

All winning speculative configurations passed exact **4/4 greedy output parity** against their plain CPU baseline and **4/4 coherence** checks. Cold TTFT values below reflect uncached prompt-processing time (`prompt_tokens / prefill_tps`).

| Model | Size / True bpw | Speculative Drafter | 1-Stream Plain (Decode / Prefill) | 1-Stream Spec (Decode / Prefill, Acc) | Safe Context & Long-Context Needles (Prefill / Decode) | Multi-Stream Aggregate (Per Stream) | Peak RSS (GiB) | Cold TTFT (Short / 4K / Deep) |
|---|---|---|---:|---:|---|---:|---:|---|
| **Gemma-4-12B-it** `3.5bpw` | 7.06 GB / `4.37` | Assistant `Q8_0` (`n=3`) | 9.58 / 79.62 | **24.34** / **77.03** (`79.7%`) | `36K`: 4K `129.0 / 14.9`, 16K `88.8 / 8.9`, **32K `61.4 / 5.2`** | `c=2`: **24.91** (`15.27`) | 12.5 / 15.8 | 0.8 s / 32.6 s / 9.1 min (32K) |
| **Gemma-4-12B-it** `2.5bpw` | 5.52 GB / `3.42` | Assistant `Q8_0` (`n=3`) | 11.16 / 78.04 | **23.13** / **78.37** (`71.4%`) | `36K`: 4K `129.5 / 15.4`, 16K `82.7 / 8.5`, **32K `55.5 / 5.4`** | `c=2`: **23.61** (`14.53`) | 9.3 / 14.5 | 0.8 s / 32.6 s / 10.1 min (32K) |
| **Inkling-2-Mini** `3.5bpw` | 11.43 GB / `3.51` | DFlash2 `Q8_0` (`n=3`) | 16.71 / 53.58 | **20.17** / **53.24** (`57.9%`) | `36K`: 4K `72.7 / 14.4`, 16K `63.8 / 6.5`, **32K `54.7 / 3.8`** | `c=2`: **19.10** (`12.51`) | 22.1 / 21.3 | 1.2 s / 56.2 s / 10.0 min (32K) |
| **NemoChonk-Nano-95B** `1.90bpw` | 26.69 GB / `2.17` | Native MTP (`n=1`, 65K `Q4_0` vocab) | **14.47** / 57.81 | **17.00** / **55.77** (`71.1%`) | `36K`: 4K `78.3 / 15.1`, 16K `65.1 / 15.1`, **32K `53.1 / 14.2`** | `c=4`: **22.61** plain (`6.96`) / **22.32** spec (`6.88`) | 26.6 / 27.3 | 1.1 s / 52.0 s / 10.3 min (32K) |
| **Qwen3.8-27B Heretic** `2.5bpw` | 10.90 GB / `3.19` | DFlash2 `Q4_K_M` (`n=3`) | 5.35 / 34.75 | **12.08** / **32.15** (`80.3%`) | `24K` (`rp=0`): 4K `45.2 / 8.1`, **16K `35.4 / 3.6`** *(soak 104% ret)* | `c=2`: **10.72** (`6.87`) | 16.7 / 21.9 | 2.0 s / 93.4 s / 7.9 min (16K) |
| **Qwen3.8-27B Heretic** `3.5bpw` | 14.78 GB / `4.33` | DFlash2 `Q4_K_M` (`n=3`) | 5.06 / 33.43 | **11.97** / **31.25** (`75.0%`) | `24K` (`rp=0`): 4K `40.9 / 7.1`, **16K `34.3 / 3.4`** *(24K soak swaps)* | `c=2`: **8.29** (`5.58`) | 22.5 | 2.1 s / 103.2 s / 8.2 min (16K) |
| **Gemma-4-31B Heretic** `3.0bpw` | 14.49 GB / `3.61` | Assistant `Q4_0` (`n=3`) | 4.04 / 24.71 | **11.17** / **24.37** (`82.6%`) | `16K` (`rp=0`): 4K `20.3 / 5.2`, **12K `17.4 / 2.6`** *(soak 94.6% ret)* | `c=2`: **8.71** (`5.46`) | 24.9 / 23.4 | 2.6 s / 207.7 s / 12.0 min (12K) |

## 2. Empirical Optimisation Verdicts

1. **Zero-spill ARMv8.6 I8MM FITQ 2.0 kernels (`-fno-schedule-insns`) + selective repack — Adopted:**
   - Removing GCC 15.2 pre-RA spills cut cold-DRAM `M=1` kernel latency (`fq1p5 0.255 -> 0.213 ms`, `fq5 0.548 -> 0.330 ms`, `fq6 0.469 -> 0.297 ms`), lifting un-repacked NemoChonk-95B `c=3` aggregate from `19.25 -> 21.84 tok/s` plain and `c=4` from `20.80 -> 22.61 tok/s` plain.
   - Priority-filtered selective repacking (`snapfit_repack.cpp`, keeping narrow `fq1p25..fq3` native) reduced RAM bloat by **4.79 GiB** on Inkling-2-Mini and **2.28 GiB** on Gemma-4-12B with zero decode penalty.
   - On 27B and 31B dense models at `16K–24K` context, capping `SNAPFIT_REPACK_MB=0` prevents NVMe page-cache starvation (`0.54 -> 7.06–8.10 tok/s`).
2. **Low-batch NPU offload (`SNAPFIT_NPU_MIN_M < 16`) — Rejected:**
   - Lowering the NPU batch floor from `16` to `4` exploded FastRPC call volume from `2,964` to `132,468–151,164`, dropping Gemma-4-12B prefill `80.14 -> 40.96 tok/s`, collapsing decode `24.15 -> 5.71 tok/s`, and breaking greedy parity (`0/4`). Keep `SNAPFIT_NPU_MIN_M=16`.
3. **Adreno `X1-45` Vulkan long-context KV / FlashAttention offload (`SNAPFIT_VK_KV_ATTN=1`) — Rejected:**
   - Even when restricted strictly to global non-SWA layers (`kv_size >= 4096`), Turnip `26.0.8` ran slower at `4K` on both Gemma-4-12B (`14.93 -> 9.01 tok/s`) and Inkling-2-Mini (`14.37 -> 11.68 tok/s`) and failed with `vk::Device::waitForFences: ErrorDeviceLost` before completing `16K`, while CPU `q8_0` KV passed cleanly through `32K`. Keep `SNAPFIT_VK_KV_ATTN=0`.
