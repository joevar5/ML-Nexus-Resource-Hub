---
deck: infra/p2-llm-serving.deck.json
read: 6
---

# LLM Serving Optimization Cheat Sheet

Quick reference for making LLM serving faster and cheaper: the metrics, the memory maths, and which lever fixes which bottleneck. Covers Module 10, Lessons 01 and 06.

## Mental Model

- **Prefill** reads the prompt in parallel and is **compute-bound**. It sets TTFT.
- **Decode** writes one token per step, re-reading all the weights every time. It is **memory-bound** and sets TPOT.
- The **KV cache** grows with every token of every request, so it limits how many requests run at once.
- Every optimization either **reads fewer bytes**, **shares each read across more requests**, or **skips work**.

## The Numbers

| Metric | Meaning | Typical target (chat) |
|---|---|---|
| TTFT | Time to first token (queue + prefill) | p95 < 1 s |
| TPOT / ITL | Time per output token | p95 < 50 ms |
| E2E latency | TTFT + TPOT × (output tokens − 1) | Depends on length |
| Throughput | Output tokens/s across all requests | As high as the SLO allows |
| Goodput | Requests/s that meet TTFT and TPOT | The real capacity |
| $/1M tokens | GPU $/h ÷ (tokens/s × 3600) × 10⁶ | Compare with API prices |

Example: an A10G at $1.00/h doing 1,500 output tokens/s → `1.00 / (1500 × 3600) × 1e6` ≈ **$0.19 per 1M tokens**.

## Memory Maths

**Weights:** `parameters × bytes per parameter`

| Precision | Bytes | 8B model | 70B model |
|---|---|---|---|
| BF16 / FP16 | 2 | 16 GB | 140 GB |
| FP8 / INT8 | 1 | 8 GB | 70 GB |
| INT4 | 0.5 | ~4.5 GB | ~38 GB |

**KV cache per token:** `2 × layers × kv_heads × head_dim × bytes`

| Model | Layers | KV heads | Head dim | KV/token (fp16) |
|---|---|---|---|---|
| Llama-3.1-8B | 32 | 8 | 128 | 128 KB |
| Llama-3.1-70B | 80 | 8 | 128 | 320 KB |

**Concurrency ≈ (GPU memory × utilization − weights) ÷ (KV/token × tokens per request)**

Example: 24 GB × 0.9 − 16 GB = 5.6 GB free ÷ (128 KB × 4,096 tokens = 512 MB) ≈ **10 full-length requests**. Quantize the weights to INT4 and you get ~33.

**Decode speed limit at batch 1 ≈ memory bandwidth ÷ weight bytes.** A100 (2 TB/s) with a 16 GB model → ~125 tokens/s. Batching shares each weight read across many requests.

## Bottleneck → Lever

| Problem | Levers | Lossy? |
|---|---|---|
| High TTFT | Prefix caching, shorter prompts, chunked prefill, more replicas | No |
| High TPOT | Weight quantization, speculative decoding, smaller batch | Quant: yes |
| Too few concurrent requests | FP8 KV cache, quantized weights, lower `max-model-len` | KV quant: slightly |
| Model doesn't fit | INT4/FP8, then tensor parallel | Quant: yes |
| Cost too high | Larger batches, quantization, smaller model, route easy requests elsewhere | Depends |
| Repeated questions | Exact cache, then semantic cache | Semantic: yes |

## Quantization

| Format | Bits (W/A) | Best for | Hardware |
|---|---|---|---|
| FP8 | 8/8 | First try; near-lossless | Ada, Hopper, Blackwell |
| INT8 (W8A8) | 8/8 | Prefill-heavy, older GPUs | Ampere+ |
| AWQ / GPTQ (W4A16) | 4/16 | Small GPUs, decode speed | Most NVIDIA |
| FP8 KV cache | KV only | More concurrency | Ada+ |

```python
# Quantize to FP8 with LLM Compressor (the vLLM project's library)
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

oneshot(model="meta-llama/Llama-3.1-8B-Instruct",
        recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
        output_dir="Llama-3.1-8B-Instruct-FP8")
# vllm serve ./Llama-3.1-8B-Instruct-FP8
```

Always **re-run your task eval** after quantizing. AutoAWQ is deprecated; use LLM Compressor.

## Lossless Levers

| Lever | What it does | vLLM |
|---|---|---|
| Continuous batching | Requests join/leave every step | Default |
| PagedAttention | KV in blocks, little waste | Default |
| FlashAttention | Fused attention, no N×N matrix | Default |
| Chunked prefill | Long prompts don't stall decode | Default in recent versions |
| Prefix caching | Reuse KV for shared prefixes (on by default in recent vLLM) | `--enable-prefix-caching` |
| Speculative decoding | Draft tokens, verify in one pass | `--speculative-config` |

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}'
```

Speculative decoding helps most at **low batch sizes** and when output **copies the input** (code edits, SQL, extraction).

## Scaling Out

| Strategy | Use when |
|---|---|
| Replicas | Model fits one GPU; need more throughput |
| Tensor parallel | Model doesn't fit one GPU; inside a node with NVLink |
| Pipeline parallel | Model doesn't fit one node |
| Expert parallel | Mixture-of-experts models |
| Disaggregated prefill/decode | Large fleets with strict TTFT and TPOT |
| Prefix-aware routing | Many replicas + shared prefixes |

## Benchmark Like You Mean It

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.90

vllm bench serve --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 500 --max-concurrency 32 --goodput ttft:1000 tpot:50
```

1. Fix the SLO and the load shape (input/output lengths, concurrency).
2. Record the baseline: goodput, p95 TTFT, p95 TPOT, $/1M tokens.
3. Change **one** thing. Re-run. Keep it only if goodput or cost improves.
4. For lossy changes, run the quality eval too.

## Common Gotchas

- **Benchmarking with tiny prompts** hides prefill cost. Match real lengths.
- **Average latency hides tail pain.** Report p95/p99.
- **Throughput at a broken SLO** is not capacity. Use goodput.
- **Prefix caching** needs the shared part **first** in the prompt.
- **Long `max-model-len` you never use** wastes KV budget.

## See Also

- Lessons: [Intro to LLM infra](../../lessons/mod-10-llm-infrastructure/01-introduction-llm-infrastructure.md) · [Serving optimization](../../lessons/mod-10-llm-infrastructure/06-llm-serving-optimization.md)
- Cheat sheets: [vLLM](vllm-cheat-sheet.md) · [GPU ops & sizing](gpu-ops-cheat-sheet.md)
- vLLM quantization docs: https://docs.vllm.ai/en/latest/features/quantization/
