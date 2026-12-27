# Lecture 05: Observability and Tail Latency

## Learning Objectives

By the end of this lesson, you will be able to:

- Measure TTFT, TPOT, queue time, KV use, prefix hit rate and goodput
- Compute cost per request from GPU time
- Diagnose "p99 is 10× p50" by decomposing and slicing
- Build dashboards and alert on SLO burn rate

Answers questions **16** (what to measure: TTFT, TPOT, queue depth, KV
utilization, prefix-cache hit rate, cost per request) and **17** (p99 is 10×
p50: diagnose it) of [the 25 questions](../../../resources/interview-prep/mock-interview-25-questions.md).

## 1. The metrics that matter

Measure per request, export as **histograms** (not averages), and label by model
and replica.

| Metric | Definition | Why it matters | vLLM metric (names vary by version — check `/metrics`) |
|---|---|---|---|
| **TTFT** | request received → first token sent | what users feel as "it's thinking" | `vllm:time_to_first_token_seconds` |
| **TPOT / ITL** | time between output tokens | streaming smoothness | `vllm:time_per_output_token_seconds` / `vllm:inter_token_latency_seconds` |
| E2E latency | request → last token | batch/API users | `vllm:e2e_request_latency_seconds` |
| **Queue time** | received → scheduled | separates "overloaded" from "slow" | `vllm:request_queue_time_seconds` |
| Running / waiting requests | current batch size and backlog | the autoscaling signal (Mod 6) | `vllm:num_requests_running`, `vllm:num_requests_waiting` |
| **KV cache utilization** | fraction of KV blocks in use | near 100% → preemptions and queueing | `vllm:gpu_cache_usage_perc` / `vllm:kv_cache_usage_perc` |
| Preemptions | sequences evicted for lack of KV and recomputed later | a hidden tail-latency source | `vllm:num_preemptions_total` |
| **Prefix-cache hit rate** | cached prompt tokens ÷ prompt tokens | prefill saved; router quality | `vllm:gpu_prefix_cache_hit_rate` or the `prefix_cache_hits/queries` counters |
| Tokens in / out per second | throughput | capacity and cost | `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` |
| **Goodput** | requests/s meeting *both* TTFT and TPOT SLOs | the number to optimize (Lecture 02) | compute from the histograms |
| **Cost per request** | GPU-seconds used × $/GPU-second | unit economics | compute (below) |

### Cost per request, simply

A replica costs `$/hour × GPUs`. Split it across requests by the work they caused.
A good first approximation weights output tokens more than input tokens, because
decode tokens hold the GPU longer per token than prefill tokens do:

```
cost_per_request ≈ replica_$_per_s × (prompt_tokens / prefill_tok_per_s + output_tokens / decode_tok_per_s)
```

with `prefill_tok_per_s` and `decode_tok_per_s` measured on that replica at
typical load. Sum per tenant for chargeback; divide by tokens for $/1M tokens.

## 2. Diagnosing "p99 is 10× p50"

Don't guess. **Decompose, then slice.**

**Step 1 — Decompose E2E latency** for the slow requests into
queue + prefill (TTFT − queue) + decode (output_tokens × TPOT). Whichever term
is big for p99 requests but small for p50 ones is your lead.

**Step 2 — Slice** the slow requests by prompt length, output length, replica,
tenant, time of day. Use exemplars or traces (OpenTelemetry) to pull concrete
slow requests.

**First, look at which part is slow.** Four answers cover most cases:

| What is slow | Likely cause | What to do |
|---|---|---|
| **Queue time** | More traffic than the replicas can handle | Add headroom, start replicas faster, or refuse early ([Lecture 07](07-overload-and-recovery.md)) |
| **TTFT, and it grows with prompt length** | Long prompts take long to prefill | Chunked prefill, prefix caching, or a separate pool for long prompts |
| **TPOT, for everyone at the same moment** | One long prompt holds up the whole batch | Chunked prefill with a token budget (Lecture 01) |
| **Nothing: speed per token is normal** | These requests simply write longer answers | No bug. Report TTFT and TPOT separately |

**If that doesn't explain it, look at where and when it happens:**

- **KV cache almost full:** the engine pauses some requests and computes them again later (**preemption**). Check that `num_preemptions` is rising. Allow fewer requests at once, use an FP8 KV cache, or add GPUs.
- **Only one replica:** uneven routing or a sick GPU. Compare replicas side by side, then drain and replace the bad one.
- **At regular intervals:** Python's memory cleanup, log writing or metric scrapes. Compare the times with CPU use on the host, and move that work off the main path.
- **Right after a deploy or scale-up:** new replicas start cold, with an empty prefix cache. Warm them up before they get traffic.
- **Only some clients:** slow phones or networks. Measure on the server and on the client.

**Step 3 — Change one thing, re-measure the same percentile** under the same
load (replay a recorded trace rather than a synthetic uniform load).

## 3. Dashboards and alerts

- One row per SLO: TTFT p50/p99, TPOT p50/p99, goodput, error rate.
- One row per resource: running/waiting, KV utilization, preemptions, prefix hit rate, GPU util.
- One row for money: $/1M tokens, $/request by tenant, idle GPU-hours.
- Alert on **SLO burn rate** (how fast the error budget is spent), not on raw
  GPU utilization. High GPU utilization is the goal, not an incident.

## Read the originals

- [Etalon](https://arxiv.org/html/2407.07000) — why averages and TPOT hide stalls; per-token deadlines.
- [Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf) — prefill/decode interference and chunked prefill.
- [vLLM documentation](https://docs.vllm.ai/) (search "metrics") — the exact metric names for your version; or read your server's `/metrics` endpoint.
