**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![snapFIT on Snapdragon X Linux. In hybrid mode the NPU helps process large prompts and the CPU writes replies.](./docs/abliter8/hero.png)

# snapFIT

Run a 95-billion-parameter model on a **32 GB Snapdragon X PC**. snapFIT extends llama.cpp with code that reads compressed model files and shares work between the CPU and the neural processor.

NemoChonk Nano 95B wrote **17 tokens per second** after a short prompt. Give it a fresh 32K-token document and the estimated wait before the first word rises to **10.3 minutes**. That is the cost of reading the prompt, before you see a reply. [See the 32K test](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md#L16)

[Source code](https://github.com/abliter8-ai/snapFIT/tree/66a098be19850be36eaea374a3c873b68cd2036f) · [Tested configurations](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md) · [Upstream llama.cpp](https://github.com/ggml-org/llama.cpp/tree/075e6c75d97b12089026c8cfa78256ae3ba183da)

## Will it run on my machine?

The [test machine](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md#L1-L5) was a 32 GB Snapdragon X X1-26-100 running Ubuntu 26.04.1 LTS. The published bridge does not support Windows on ARM. Other ARM Linux machines are untested.

The Oryon CPU writes the reply. The Hexagon neural processing unit (NPU) can help read long prompts by handling large batches of calculations. That first stage is called **prefill**. If your agent sends a whole codebase before every question, the time spent reading it may dominate the wait.

## Choose a starting point

- **Quick conversations.** Gemma 12B at 3.5 bits per weight (bpw) produced the fastest single reply stream in this test. The 2.5 bpw version saves 1.54 GB of storage and gives up about one token per second with drafting enabled.
- **Trying a larger model.** The NemoChonk 95B pack fits on this machine because it compresses the weights aggressively. [Test tool calls](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/README.md#L146-L147) on your own tasks before relying on it for automation.
- **Long sessions.** On the tested 27B and 31B models, set `SNAPFIT_REPACK_MB=0` at 16K–24K to leave memory for the conversation. The 3.5 bpw Qwen 27B setup still used swap in the sustained 24K test.

## How fast will it write?

A drafter suggests several tokens at once. The main model checks them before they appear in your reply. Each row compares the same model with drafting on and off. The test used one conversation at a time.

![Drafting improved reply speed in each of seven tested configurations. Gemma 12B at 3.5 bpw reached 24.34 tokens per second.](./docs/abliter8/results.png)

| Model and compression | With draft (tok/s) | Plain (tok/s) | Drafter | Tested context |
| --- | --- | --- | --- | --- |
| Gemma-4-12B-it 3.5 bpw | 24.34 | 9.58 | Assistant Q8_0 · depth 3 | 36K |
| Gemma-4-12B-it 2.5 bpw | 23.13 | 11.16 | Assistant Q8_0 · depth 3 | 36K |
| Inkling-2-Mini 3.5 bpw | 20.17 | 16.71 | DFlash2 Q8_0 · depth 3 | 36K |
| NemoChonk-Nano-95B 1.90 bpw | 17.00 | 14.47 | Native MTP · depth 1 | 36K |
| Qwen3.8-27B Heretic 2.5 bpw | 12.08 | 5.35 | DFlash2 Q4_K_M · depth 3 | 24K |
| Qwen3.8-27B Heretic 3.5 bpw | 11.97 | 5.06 | DFlash2 Q4_K_M · depth 3 | 24K (short run) |
| Gemma-4-31B Heretic 3.0 bpw | 11.17 | 4.04 | Assistant Q4_0 · depth 3 | 16K |

All seven settings matched the reference output on four short checks each. That is a useful sanity check. It tells us little about tool use or long conversations. The report does not specify the short prompt length. [Full measurements and test conditions](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md#L7-L19)

## Build and check the CPU kernels

Start in a fresh directory on the target Linux machine with Git, CMake 3.24+ and GCC 14+ installed. The project used GCC 15.2. The [build script](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tools/build_snapfit.sh) patches a local copy of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/075e6c75d97b12089026c8cfa78256ae3ba183da) and runs the tests without model weights.

```sh
git clone https://github.com/abliter8-ai/snapFIT.git
cd snapFIT
git checkout --detach 66a098be19850be36eaea374a3c873b68cd2036f
unset LLAMA_DIR BUILD_DIR
bash tools/build_snapfit.sh
```

A passing run ends with `ALL 16 FITQ2 CODES VERIFIED 100% PASS!` and exits successfully. This confirms the ARM kernels only. [Check the source](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tests/test-fitq2-arm.cpp#L319-L339)

## Check that the NPU did real work

For inference, supply a compatible GGUF model. Hybrid mode also needs a working Qualcomm FastRPC device, DSP libraries and the `npud` helper. Adapt the [launch example](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/README.md#L114-L135) to your model’s context and drafter.

The [launcher](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tools/run_snapfit_hybrid.sh#L108-L154) can fall back to CPU only. Try a long prompt, then stop cleanly with Ctrl+C. Never use SIGKILL. A killed `npud` helper can leave NPU memory allocated until the machine restarts. Look for a positive `rpcs` count in the [NPU shutdown summary](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/kernels/snapfit_npu.cpp#L493-L524). A running server alone leaves acceleration unconfirmed.

## What we learned

Sending smaller batches to the NPU meant spending more time coordinating the work. [Gemma’s prefill fell from 80.14 to 40.96 tokens per second](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md#L27-L30), and all four output checks failed. Keep `SNAPFIT_NPU_MIN_M=16` on this setup.

## Help and credits

When [reporting a problem](https://github.com/abliter8-ai/snapFIT/issues), include the chip, memory, revision, model, command and sanitised logs. Remove credentials and private prompts.

snapFIT is [MIT licensed](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/LICENSE). See the [patch](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/patches/snapfit-build12-llama-cpp.patch) and [credits for llama.cpp, Morrowmake’s FITQ and Qualcomm FastRPC](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/README.md#L159-L164).
