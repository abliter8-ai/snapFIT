<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# snapFIT

**Hybrid ARMv8.6 I8MM and Hexagon NPU inference kernels, GGUF packers, and patches for running FITQ 2.0 and standard GGUF models on Qualcomm Snapdragon X Linux machines.**

<sub>Targets 32 GB Snapdragon X Purwa (Oryon CPU + Hexagon v73 CDSP) via llama.cpp. Not a standalone server and not tuned for Adreno GPU decode.</sub>

<br/>

![C++](https://img.shields.io/badge/C++17-FF093A?style=for-the-badge&logo=cplusplus&logoColor=white)
![ARM64](https://img.shields.io/badge/ARMv8.6_I8MM-FF093A?style=for-the-badge&logo=arm&logoColor=white)
![Linux](https://img.shields.io/badge/Linux_aarch64-FF093A?style=for-the-badge&logo=linux&logoColor=white)
![Llama.cpp](https://img.shields.io/badge/llama.cpp-075e6c75-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Licence](https://img.shields.io/badge/Licence-MIT-FF093A?style=for-the-badge)

</div>

---

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

**snapFIT** extends `llama.cpp` with native **FITQ 2.0** (`fq0p5` through `fq6` plus `plain8`) ARMv8.6-A Oryon CPU kernels, selective memory-aware weight repacking, and a multi-process **Qualcomm Hexagon NPU** prefill coprocessor bridge. Without it, FITQ 2.0 GGUF packs cannot execute on Snapdragon Linux, and large 12B–95B models hit severe prefill bottlenecks or NVMe page-cache thrashing inside 32 GB of unified RAM.

The core design splits compute by hardware strength: large-batch dense prompt prefill (`M >= 16`) runs across multiple Hexagon `v73` CDSP processes in native `Q4_0`, while latency-sensitive single-stream and multi-stream decoding plus speculative drafting (`MTP`, `DFlash2`, `Assistant`) run directly on the 8 Oryon CPU cores with zero-spill `USDOT`/`USMMLA` kernels.

<a name="what-it-does"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

<table>
<tr>
<td align="center" width="72"><img src="https://get.abliter8.ai/doc-assets/other_icons/arm.png" width="40" alt=""/></td>
<td width="220"><b>Zero-spill FITQ 2.0 ARM kernels</b><br/><sub><code>kernels/ggml_fitq2_arm_i8mm.cpp</code></sub></td>
<td>Native Oryon ARMv8.6 <code>USDOT</code>/<code>USMMLA</code> kernels covering all FITQ 2.0 codes (<code>fq0p5</code>..<code>fq6</code>, <code>plain8</code>) with 128-row decode splitting and 16/16 parity tests.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/npu.png" width="40" alt=""/></td>
<td><b>Multi-process Hexagon NPU prefill</b><br/><sub><code>kernels/snapfit_npu.cpp</code></sub></td>
<td>Partitions dense <code>Q4_0</code>/<code>Q4_K</code>/<code>Q8_0</code> and FITQ 2.0 layers across up to 7 <code>npud</code> daemons over <code>SOCK_SEQPACKET</code> + POSIX shared memory, staying under CDSP IOVA ceilings.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/memory.png" width="40" alt=""/></td>
<td><b>Priority-filtered CPU repacker</b><br/><sub><code>kernels/snapfit_repack.cpp</code></sub></td>
<td>Selectively repacks high-value projections while keeping narrow <code>fq1p25</code>..<code>fq3</code> tensors native, cutting repack RAM bloat by 2.3–4.8 GiB with zero decode loss.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/code.png" width="40" alt=""/></td>
<td><b>FITQ 2.0 GGUF packers &amp; harness</b><br/><sub><code>tools/pack_snap_fitq2_generic.py</code></sub></td>
<td>Packs FITQ 2.0 checkpoints into Snapdragon-ready GGUFs alongside a safe hybrid launcher (<code>tools/run_snapfit_hybrid.sh</code>) that enforces graceful <code>SIGTERM</code> NPU cleanup.</td>
</tr>
</table>

<a name="how-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/howitworks-function.png" alt="How it works" height="58">

During model load, `snapfit_npu_init_model` inspects every eligible dense layer and partitions whole blocks across `N` independent `npud` worker processes within per-process CDSP memory budgets, while `snapfit_repack.cpp` repacks only the projections that fit the host RAM budget. At runtime, prompts with `M >= 16` dispatch dense matrix multiplies to the Hexagon NPU while MoE experts, attention, KV cache, and single-token speculative decode stay on the Oryon CPU cores.

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FF093A','primaryTextColor':'#ffffff','primaryBorderColor':'#7a0620','lineColor':'#FF093A','secondaryColor':'#1b1b1b','secondaryTextColor':'#ffffff','tertiaryColor':'#1b1b1b','tertiaryTextColor':'#ffffff','clusterBkg':'#0d0d0d','clusterBorder':'#FF093A','fontFamily':'monospace'}}}%%
flowchart LR
    A([ Prompt / Tokens ]) --> B[llama-server + snapFIT]
    B -->|Dense prefill M >= 16| C[Hexagon v73 NPU npud x N]
    B -->|FITQ2 decode + MoE + KV| D[Oryon 8C I8MM / USDOT]
    B -->|Draft tokens| E[MTP / DFlash2 / Assistant]
    C & D & E --> F([ Verified Output ])
```

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

| Platform | Runtime | Status |
|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/snapdragon.png" width="18"> Linux `aarch64` · Snapdragon X (`X1-26-100` Purwa, 32 GB) | Oryon CPU `i8mm` + Hexagon `v73` `npud` | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/snapdragon.png" width="18"> Linux `aarch64` · Adreno `X1-45` Vulkan (`Turnip 26.0.8`) | Experimental KV/FA &amp; FITQ2 shaders | ![](https://img.shields.io/badge/rejected--slower-666?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/arm.png" width="18"> Other ARMv8.6-A Linux hosts (`i8mm` + `dotprod`) | CPU-only FITQ 2.0 path (`SNAPFIT_NPU_PROCS=0`) | ![](https://img.shields.io/badge/untested-666?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/windows.png" width="18"> Windows on ARM64 | POSIX `shm_open` / `SOCK_SEQPACKET` bridge | ![](https://img.shields.io/badge/unsupported-666?style=flat-square) |

### Measured 7-Model Qualification Matrix (Snapdragon X Purwa, 32 GB)

Full figures, soak retention, and memory envelopes are recorded in [benchmarks/QUALIFICATION_SUMMARY.md](benchmarks/QUALIFICATION_SUMMARY.md). All winning speculative configurations passed 4/4 greedy output parity against plain decode.

| Model | Size / bpw | Drafter | 1-Stream Spec (Decode / Prefill) | Max Safe Context (32K / Deep Needle) | Multi-Stream Aggregate |
|---|---|---|---:|---|---:|
| **Gemma-4-12B-it** `3.5bpw` | 7.06 GB / `4.37` | Assistant `Q8_0` (`n=3`) | **24.34** / **77.03** tok/s | `36K` (32K: `61.4 pp / 5.2 tg`) | `c=2`: **24.91** tok/s |
| **Gemma-4-12B-it** `2.5bpw` | 5.52 GB / `3.42` | Assistant `Q8_0` (`n=3`) | **23.13** / **78.37** tok/s | `36K` (32K: `55.5 pp / 5.4 tg`) | `c=2`: **23.61** tok/s |
| **Inkling-2-Mini** `3.5bpw` | 11.43 GB / `3.51` | DFlash2 `Q8_0` (`n=3`) | **20.17** / **53.24** tok/s | `36K` (32K: `54.7 pp / 3.8 tg`) | `c=2`: **19.10** tok/s |
| **NemoChonk-Nano-95B** `1.90bpw` | 26.69 GB / `2.17` | Native MTP (`n=1`, 65K vocab) | **17.00** / **55.77** tok/s | `36K` (32K: `53.1 pp / 14.2 tg`) | `c=4`: **22.61** tok/s |
| **Qwen3.8-27B Heretic** `2.5bpw` | 10.90 GB / `3.19` | DFlash2 `Q4_K_M` (`n=3`) | **12.08** / **32.15** tok/s | `24K` (16K: `35.4 pp / 3.6 tg`) | `c=2`: **10.72** tok/s |
| **Qwen3.8-27B Heretic** `3.5bpw` | 14.78 GB / `4.33` | DFlash2 `Q4_K_M` (`n=3`) | **11.97** / **31.25** tok/s | `24K` short only *(24K soak swaps)* | `c=2`: **8.29** tok/s |
| **Gemma-4-31B Heretic** `3.0bpw` | 14.49 GB / `3.61` | Assistant `Q4_0` (`n=3`) | **11.17** / **24.37** tok/s | `16K` (12K: `17.4 pp / 2.6 tg`) | `c=2`: **8.71** tok/s |

<a name="how-to-start"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

Prerequisites on Linux `aarch64`: GCC 14+ (tested on GCC 15.2), CMake 3.24+, Git, and (for NPU prefill) a working Qualcomm FastRPC `/dev/fastrpc-cdsp` device plus the `npud` coprocessor binary.

```sh
git clone https://github.com/abliter8-ai/snapFIT.git
cd snapFIT
./tools/build_snapfit.sh
```

The build script checks out `llama.cpp` at commit `075e6c75`, installs all kernels, applies `patches/snapfit-build12-llama-cpp.patch`, compiles `llama-server`, `llama-bench`, and `test-fitq2-arm`, and executes the 16-case kernel parity suite:

```console
$ ./build/bin/test-fitq2-arm
...
ALL 16/16 FITQ2 ARM KERNEL TESTS PASSED
```

Launch a hybrid CPU + Hexagon NPU server (set `SNAPFIT_NPU_PROCS=0` to run CPU-only):

```sh
SNAPFIT_BIN_DIR="$(pwd)/build/bin" \
SNAPFIT_NPUD_BIN="/path/to/npud" \
SNAPFIT_NPU_LIB="/path/to/hexagon-dsp-libs" \
SNAPFIT_FASTRPC_LIB="/path/to/fastrpc-libs" \
SNAPFIT_NPU_PROCS=5 \
SNAPFIT_NPU_MIN_M=16 \
SNAPFIT_NPU_WEIGHT_TYPE=q4_0 \
SNAPFIT_REPACK_MB=auto \
SNAPFIT_VK_KV_ATTN=0 \
./tools/run_snapfit_hybrid.sh ./build/bin/llama-server \
  -m /path/to/model-fitq2-snap.gguf \
  -md /path/to/drafter.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --device none -ngl 0 -ngld 0 -devd none --fit off \
  -t 8 -tb 8 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -fa on -c 36864 -np 1
```

> [!IMPORTANT]
> Always stop `run_snapfit_hybrid.sh` with `SIGTERM` (`Ctrl-C`), never `SIGKILL`. Killing `npud` abruptly leaks non-reclaimable FastRPC CDSP memory until the host is rebooted. On Qualcomm Purwa kernels, enable the `scmi_qcom_memlat_devfreq` memory governor to unlock the full ~125 GB/s LPDDR5X bandwidth.

<a name="why-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/whyitworks.png" alt="Why it works" height="58">

Three measured hardware boundaries shaped the final defaults:

- **Compiler register spills matter at cold DRAM bandwidth:** Compiling `kernels/ggml_fitq2_arm_i8mm.cpp` with `-fno-schedule-insns` removes GCC 15.2 pre-RA spills, cutting cold-DRAM `M=1` kernel latency up to 40% (`fq5 0.548 -> 0.330 ms`) and lifting multi-stream NemoChonk throughput to `22.61 tok/s` at `c=4`.
- **Small batches must stay on CPU (`SNAPFIT_NPU_MIN_M=16`):** Lowering the NPU threshold to `M=4` generated 132K–151K FastRPC calls per benchmark run, halving prefill (`80.1 -> 41.0 tok/s`), crashing decode (`24.2 -> 5.7 tok/s`), and breaking output parity.
- **Adreno `X1-45` Vulkan KV/FA offload is disabled (`SNAPFIT_VK_KV_ATTN=0`):** Even when restricted to global long-context layers, Turnip `26.0.8` ran 19–39% slower at `4K` and threw `vk::Device::waitForFences: ErrorDeviceLost` before `16K`. Experimental Vulkan shaders are kept under `kernels/vulkan/` for reference only.

> [!WARNING]
> On 32 GB hosts, 27B–31B dense models must set `SNAPFIT_REPACK_MB=0` at `16K–24K` context to avoid NVMe page-cache thrashing (`0.54 tok/s`). Aggressive sub-2.5 bpw packs such as NemoChonk `1.90bpw` (`2.17 bpw` effective) preserve chat coherence and long-context retrieval, but agentic tool-calling accuracy degrades faster below ~3 bpw and should be measured for your workload before production use.

<a name="security"></a>
## <img src="https://get.abliter8.ai/doc-assets/security.png" alt="Security" height="58">

This repository contains only source code, patches, build/packing tooling, tests, and scrubbed benchmark summaries. No model weights, API keys, host addresses, or user state are included. `.gitignore` excludes `.env`, `*.gguf`, `*.log`, and local `build/` outputs.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

Released under the [MIT Licence](LICENSE).

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — Upstream C/C++ inference engine, speculative decoding framework, and ARM KleidiAI/GGML runtime (`075e6c75`).
- [Morrowmake/fitq](https://github.com/Morrowmake/fitq) — FITQ 2.0 Hadamard-rotated trellis quantisation format and reference specification.
- Qualcomm FastRPC &amp; Linux `scmi_qcom_memlat_devfreq` — Hexagon `v73` CDSP transport and LPDDR5X memory latency governor.

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>Project source · <a href="https://github.com/abliter8-ai/snapFIT">github.com/abliter8-ai/snapFIT</a></sub>
</div>
