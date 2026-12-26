# Working on snapFIT

Read the [machine-readable project record](./docs/abliter8/repo.json) and the [pinned qualification report](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/benchmarks/QUALIFICATION_SUMMARY.md) before selecting a model or promising performance. Confirm the working revision. The published figures apply to the stated test setup.

## Establish a baseline

- Confirm the exact chip, usable memory, operating system, CPU instruction support, NPU access and available storage. Windows on ARM is unsupported for this bridge. Other ARM Linux targets remain unverified.
- Keep an existing checkout safe. Use a disposable copy for [the build](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tools/build_snapfit.sh), which modifies llama.cpp. Check the upstream revision and patch status independently if the script reports an existing checkout or a dirty tree.
- Run the [CPU kernel tests](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tests/test-fitq2-arm.cpp#L319-L339). Check exit status and the line `ALL 16 FITQ2 CODES VERIFIED 100% PASS!`. Record separately whether the server launched, the model produced sensible output and the NPU executed work. Never count source inspection as a device run.

## Match the workload

- Identify the model, quantisation, licence, tokenizer, chat template and sampling settings from its card. Separate greedy verification from normal use. Check requested features such as tools and vision explicitly. The [build](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tools/build_snapfit.sh#L38-L49) sets `LLAMA_BUILD_MTMD=OFF`.
- Start with a single plain stream, then compare the matched drafter and depth from the report. Record acceptance, quality and latency. Investigate compatible engines or missing kernels where the task allows. Distinguish unimplemented paths from hardware limits.
- Work out the context budget from actual attention, cache and recurrent state, active expert placement, working memory, repacking and concurrency. Measure memory pressure under sustained load. Test cache precision against representative prompts. For the qualified 27B and 31B cases at 16K–24K use `SNAPFIT_REPACK_MB=0`. Qwen 27B at 3.5 bpw used swap in a sustained 24K run.
- Keep the measured defaults `SNAPFIT_NPU_MIN_M=16` and `SNAPFIT_VK_KV_ATTN=0` for the published setup. Revisit them in controlled experiments. Check the [launcher](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/tools/run_snapfit_hybrid.sh#L108-L154) for CPU fallback. On a fresh session with a long prompt, look for a positive `rpcs` count and DSP time in the [shutdown summary](https://github.com/abliter8-ai/snapFIT/blob/66a098be19850be36eaea374a3c873b68cd2036f/kernels/snapfit_npu.cpp#L493-L524). Use graceful termination.

## Report clearly

Separate prompt processing, time to first output, single-stream speed and aggregate throughput. Identify cold estimates explicitly. Record build, device, model, prompts, lengths, concurrency, settings and failures. Re-run representative tool and quality checks. Redact host details, prompts and credentials.

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

Give the user measured alternatives for speed, concurrency, capability and efficiency. Explain quality costs and let them choose when a change would sacrifice quality.
