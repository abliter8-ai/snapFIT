#!/usr/bin/env python3
"""
Step 4 Verification Harness for snapFIT Hybrid on Snapdragon X Plus Purwa:
  1. MTP speculative decode benchmark across 4 content types (code, json, prose, reasoning)
     using llama-server's exact `timings` JSON counters (`server-counter`), warmup >= 20 tok,
     reps >= 3, greedy parity vs n_max=0 baseline, and acceptance rate reporting.
  2. Context-depth + needle-in-haystack retrieval (4K, 16K, 32K) under Q8 KV + FlashAttention.
  3. Concurrency c=1 vs c=2 throughput & latency check.
  4. 4-probe chat coherence gate.
"""
import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request

PROMPTS = {
    "code": (
        "Write a complete, self-contained Python 3 implementation of a thread-safe LRU cache "
        "with O(1) get and put using a doubly linked list and a dict, including type annotations "
        "and a short unit test verifying eviction order."
    ),
    "json": (
        "Return a valid JSON object (no markdown fences) describing a 4-node home AI cluster "
        "with fields: cluster_name, nodes (array of objects with hostname, arch, ram_gb, "
        "accelerators array, and primary_role), and total_ram_gb."
    ),
    "prose": (
        "Explain clearly in three concise paragraphs how modern unified-memory SoCs share "
        "LPDDR5X bandwidth between CPU cores, an integrated GPU, and an NPU, and why decode "
        "is memory-bandwidth-bound while prefill is compute-bound."
    ),
    "reasoning": (
        "A server processes prompts at 250 tokens/sec and generates output at 12 tokens/sec. "
        "Each request has 1000 prompt tokens and 180 output tokens. Step by step, compute the "
        "time to first token, generation time, total latency, and maximum sequential requests per minute."
    ),
}

COHERENCE_PROBES = [
    ("math", "Compute 17 * 23 and answer with just the integer.", "391"),
    ("geo", "What is the capital of Japan? Reply with one word.", "tokyo"),
    ("py", "Write a one-line Python function `def add(a, b):` that returns a + b.", "return a + b"),
    ("net", "In one short sentence, why does TCP use a three-way handshake?", "syn"),
]


def post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_health(base_url: str, wait_s: float = 120.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def run_chat(base_url: str, prompt: str, max_tokens: int, temperature: float = 0.0) -> dict:
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": 1 if temperature == 0.0 else 40,
        "seed": 42,
        "cache_prompt": False,
    }
    t0 = time.monotonic()
    res = post_json(f"{base_url}/v1/chat/completions", payload)
    wall_s = time.monotonic() - t0
    msg = res["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    timings = res.get("timings", {})
    usage = res.get("usage", {})
    return {
        "text": text,
        "content": msg.get("content") or "",
        "wall_s": wall_s,
        "timings": timings,
        "usage": usage,
    }


def mode_mtp(base_url: str, max_tokens: int, reps: int, save_ref: str, check_ref: str) -> None:
    # Warmup >= 20 tokens
    w = run_chat(base_url, "List the first twenty prime numbers separated by commas.", max_tokens=48)
    print(f"[warmup] pred_n={w['timings'].get('predicted_n', 0)} tg={w['timings'].get('predicted_per_second', 0):.2f} tok/s", flush=True)

    refs = {}
    if check_ref:
        with open(check_ref, "r", encoding="utf-8") as f:
            refs = json.load(f)

    out_refs = {}
    all_tg, all_pp, all_acc = [], [], []
    parity_matches = 0
    parity_total = 0

    for cat, prompt in PROMPTS.items():
        tgs, pps, accs, draft_ns, acc_ns = [], [], [], [], []
        first_text = ""
        for r in range(reps):
            res = run_chat(base_url, prompt, max_tokens=max_tokens, temperature=0.0)
            if r == 0:
                first_text = res["text"]
            tm = res["timings"]
            tg = float(tm.get("predicted_per_second", 0.0))
            pp = float(tm.get("prompt_per_second", 0.0))
            dn = int(tm.get("draft_n", 0))
            an = int(tm.get("draft_n_accepted", 0))
            tgs.append(tg)
            pps.append(pp)
            draft_ns.append(dn)
            acc_ns.append(an)
            if dn > 0:
                accs.append(an / dn)
        out_refs[cat] = first_text
        med_tg = statistics.median(tgs)
        med_pp = statistics.median(pps)
        acc_rate = (sum(acc_ns) / sum(draft_ns)) if sum(draft_ns) > 0 else 0.0
        all_tg.append(med_tg)
        all_pp.append(med_pp)
        if sum(draft_ns) > 0:
            all_acc.append(acc_rate)

        p_str = "N/A"
        if check_ref and cat in refs:
            parity_total += 1
            exact = (first_text == refs[cat])
            # Also check prefix length match if tiny tie break occurs
            pref = 0
            for a, b in zip(first_text, refs[cat]):
                if a == b:
                    pref += 1
                else:
                    break
            if exact:
                parity_matches += 1
            p_str = f"{'EXACT' if exact else f'DIFF@{pref}/{len(refs[cat])}'}"

        print(
            f"  [{cat:9s}] pp={med_pp:6.2f} tok/s | tg={med_tg:5.2f} tok/s (reps={[round(x,2) for x in tgs]}) "
            f"| draft_acc={acc_rate*100:5.1f}% ({sum(acc_ns)}/{sum(draft_ns)}) | parity={p_str}",
            flush=True,
        )

    if save_ref:
        with open(save_ref, "w", encoding="utf-8") as f:
            json.dump(out_refs, f)

    mean_tg = statistics.mean(all_tg)
    mean_pp = statistics.mean(all_pp)
    mean_acc = statistics.mean(all_acc) * 100.0 if all_acc else 0.0
    print(
        f"SUMMARY: mean_pp={mean_pp:.2f} tok/s | mean_tg={mean_tg:.2f} tok/s | "
        f"mean_draft_acc={mean_acc:.1f}% | greedy_parity={parity_matches}/{parity_total}",
        flush=True,
    )


def mode_ctx(base_url: str, depths: list[int], concurrency: bool) -> None:
    # 1. 4-probe coherence check
    c_pass = 0
    for name, q, expect in COHERENCE_PROBES:
        res = run_chat(base_url, q, max_tokens=256, temperature=0.0)
        ok = expect.lower() in res["text"].lower()
        c_pass += int(ok)
        snippet = res["content"].strip().replace("\n", " ")[:90]
        print(f"  [probe:{name:4s}] {'PASS' if ok else 'FAIL'} | {snippet}", flush=True)
    print(f"COHERENCE: {c_pass}/{len(COHERENCE_PROBES)}", flush=True)

    # 2. Needle-in-haystack across context depths
    filler_unit = (
        "Telemetry log entry: node snap-cluster nominal, memory bus steady, fan speed quiet, "
        "power envelope within specification, thermal sensors green across all zones. "
    )
    for depth in depths:
        needle = f"ALPHA-NEEDLE-{depth}-7391"
        # ~24 tokens per filler_unit
        n_units = max(10, int((depth - 120) / 24))
        half = n_units // 2
        hay = (
            (filler_unit * half)
            + f"\nCRITICAL RECORD: The secret verification code for depth {depth} is {needle}.\n"
            + (filler_unit * (n_units - half))
            + f"\nQuestion: What is the exact secret verification code for depth {depth}? Reply with the code only."
        )
        res = run_chat(base_url, hay, max_tokens=128, temperature=0.0)
        tm = res["timings"]
        hit = needle in res["text"]
        print(
            f"  [ctx {depth:5d}] prompt_n={tm.get('prompt_n', 0):5d} | "
            f"pp={tm.get('prompt_per_second', 0.0):6.2f} tok/s | "
            f"tg={tm.get('predicted_per_second', 0.0):5.2f} tok/s | "
            f"needle={'PASS' if hit else 'FAIL'}",
            flush=True,
        )

    # 3. Optional c=1 vs c=2 concurrency check
    if concurrency:
        p1 = PROMPTS["prose"]
        p2 = PROMPTS["code"]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_chat, base_url, p1, 128, 0.0)
            f2 = ex.submit(run_chat, base_url, p2, 128, 0.0)
            r1, r2 = f1.result(), f2.result()
        wall = time.monotonic() - t0
        tot_tok = int(r1["timings"].get("predicted_n", 0)) + int(r2["timings"].get("predicted_n", 0))
        agg_tps = tot_tok / wall if wall > 0 else 0.0
        print(
            f"  [concur c=2] wall={wall:.2f}s | tot_tok={tot_tok} | agg_tg={agg_tps:.2f} tok/s "
            f"(r1={r1['timings'].get('predicted_per_second', 0.0):.2f}, "
            f"r2={r2['timings'].get('predicted_per_second', 0.0):.2f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8092")
    ap.add_argument("--mode", choices=["mtp", "ctx"], required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--save-ref", default="")
    ap.add_argument("--check-ref", default="")
    ap.add_argument("--depths", default="4096,16384,32768")
    ap.add_argument("--concurrency", action="store_true")
    args = ap.parse_args()

    if not get_health(args.url):
        print("FATAL: server did not become healthy", file=sys.stderr)
        sys.exit(2)

    if args.mode == "mtp":
        mode_mtp(args.url, args.max_tokens, args.reps, args.save_ref, args.check_ref)
    else:
        depths = [int(x) for x in args.depths.split(",") if x.strip()]
        mode_ctx(args.url, depths, args.concurrency)


if __name__ == "__main__":
    main()
