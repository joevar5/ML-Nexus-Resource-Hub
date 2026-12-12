---
deck: infra/p3-inference-perf.deck.json
read: 8
level: Advanced
---

# LLM Inference & GPU Performance Cheat Sheet

Quick reference for Phase 3: the roofline, CUDA kernels, profiling, attention and decoding, compression, serving with vLLM, and capacity planning.

> Hardware numbers are approximate and vary by SKU (SXM vs PCIe). vLLM flag names change between releases: check `vllm serve --help` for your version.

## GPU numbers & roofline

| Formula / command | What it is | Remember |
|---|---|---|
| `AI = FLOPs ÷ bytes` | Arithmetic intensity | Elementwise ops ≈ 0.25–2. Big GEMMs: hundreds. |
| `ridge = peak FLOP/s ÷ bandwidth` | Ridge point of the roofline | H100 BF16: 989 TF ÷ 3.35 TB/s ≈ 295 FLOP/byte. |
| `attainable = min(peak, AI × BW)` | The roofline itself | Below the ridge, only fewer bytes make it faster. |
| `H100 SXM: 80 GB · 3.35 TB/s · 989 TF` | HBM3 capacity, bandwidth, dense BF16 tensor FLOPs | H200: 141 GB · 4.8 TB/s, same compute. |
| `warp = 32 threads` | All 32 run the same instruction (SIMT) | Branches inside a warp serialize (divergence). |
| `occupancy = active warps ÷ max warps` | Limited by registers, shared memory and block size | Higher isn't always faster; enough to hide latency is the goal. |
| `step ≥ weight bytes ÷ bandwidth` | Each step reads every weight once | 8B BF16: 16 GB ÷ 3.35 TB/s ≈ 4.8 ms. |

## CUDA kernels

| Formula / command | What it is | Remember |
|---|---|---|
| `kernel<<<grid, block>>>(args)` | grid = blocks, block = threads per block | Blocks of 128–256 threads are a good start. |
| `grid = (n + B − 1) / B` | Ceiling division, plus `if (i < n)` in the kernel | n / B drops the last partial block. |
| `i = blockIdx.x * blockDim.x + threadIdx.x` | Neighbouring threads get neighbouring i | That is what makes loads coalesced. |
| `coalesced access` | Thread k reads address base + k | Strided access can cost up to 32× the transactions. |
| `__shared__ float tile[TS][TS + 1]` | On-chip tile; +1 padding shifts each row a bank | Tiled matmul reuses each loaded value TS times. |
| `float4 / 16-byte loads` | 8 BF16 values per load instruction | Add a scalar tail for n % 8. |
| `__shfl_down_sync(0xffffffff, v, off)` | Exchange registers between lanes | 5 steps (16, 8, 4, 2, 1) sum 32 values. |
| `torch.utils.cpp_extension.load(...)` | JIT-compiles C++/CUDA into a Python module | Check against the PyTorch op with torch.testing.assert_close. |

## Profiling

| Formula / command | What it is | Remember |
|---|---|---|
| `nsys profile -t cuda,nvtx -o run python bench.py` | Kernels, copies, syncs and gaps over time | Gaps between kernels mean CPU or launch overhead. |
| `nsys stats run.nsys-rep` | Top kernels by total time | Optimize the top of this list, not your guess. |
| `ncu --set full -k regex:attn -c 3 -o k python bench.py` | Speed of Light, memory chart, warp stalls | Replays kernels: slow, so filter with -k and -c. |
| `torch.cuda.nvtx.range_push("decode")` | NVTX ranges (pop with range_pop) | Profile a few marked steps, not the whole run. |
| `torch.cuda.Event(enable_timing=True)` | Record start/end events, synchronize, elapsed_time | perf_counter without synchronize times the launch only. |
| `torch.cuda.max_memory_allocated()` | Highest bytes held by the caching allocator | Call reset_peak_memory_stats() before the step. |
| `nvidia-smi dmon -s um` | SM %, memory %, per second | "util" only means a kernel was running. |

## Attention & decoding

| Formula / command | What it is | Remember |
|---|---|---|
| `KV/token = 2 · L · H_kv · d · bytes` | K and V for every layer and KV head | Llama-70B FP16: 2·80·8·128·2 = 320 KB. |
| `prefill FLOPs ≈ 2 · params · tokens` | One multiply-add per weight per token | 8B × 2K tokens ≈ 32 TFLOPs ≈ 65 ms on H100 at 50% MFU. |
| `scores = N² × heads × bytes` | Written to HBM by unfused attention | 4K tokens: 32 MB per head in BF16. |
| `GQA` | Groups of query heads share one K/V head | Llama-70B: 64 Q heads, 8 KV heads → 8× less KV. |
| `online softmax` | Running max m and sum l; rescale by exp(m_old − m_new) | The core trick of FlashAttention. |
| `E[tokens] = (1 − α^(k+1)) ÷ (1 − α)` | Tokens per verify step for acceptance α and k drafts | α 0.8, k 4 → 3.4; α 0.4 → 1.65. |

## Compression

| Formula / command | What it is | Remember |
|---|---|---|
| `scale = max\|x\| ÷ 127` | q = round(x ÷ scale), x ≈ q × scale | One outlier stretches the scale for everyone. |
| `FP8 E4M3` | 4 exponent bits, 3 mantissa bits, max ±448 | Native on H100/Ada; E5M2 is for gradients. |
| `GPTQ / AWQ (INT4 weights)` | Error-compensating (GPTQ) or activation-aware (AWQ) | ¼ the bytes; best for low-batch decode. |
| `SmoothQuant` | Moves outlier scale from activations into weights | Needed for W8A8 on LLMs. |
| `2:4 sparsity` | 2 of every 4 weights are zero | Up to ~2× math on Ampere+ if accuracy holds. |
| `trtexec --onnx=m.onnx --int8 --fp16 --calib=c.cache` | INT8 with FP16 fallback and calibration | Add min/opt/max shapes and a timing cache. |
| `LoRA params = r · (d_in + d_out)` | Two low-rank matrices instead of a full update | 4096² at r 16: 131K vs 16.8M. |

## Serving with vLLM

| Formula / command | What it is | Remember |
|---|---|---|
| `--tensor-parallel-size 2` | Shards each layer; all-reduce per layer | Keep TP on NVLink. |
| `--quantization fp8 --kv-cache-dtype fp8` | Half the bytes per weight and per KV value | Hopper or Ada only. |
| `--gpu-memory-utilization 0.90` | Weights + activations + KV within 90% of the GPU | Everything left after weights becomes KV blocks. |
| `--max-num-seqs 256` | Upper limit on the decode batch | Raise it until TPOT p99 hits the SLO. |
| `--max-num-batched-tokens 2048` | Decode tokens + prefill chunks per iteration | Smaller = smoother TPOT, slower long prompts. |
| `--enable-prefix-caching` | Hash-keyed KV blocks shared across requests | On by default in recent vLLM. |
| `vllm:num_requests_waiting` | Requests queued, not yet running | Leads; GPU util lags. |
| `vllm bench serve --request-rate 10 --goodput ttft:500 tpot:60` | Open-loop load at a rate, % of requests in SLO | Sweep the rate; capacity = last rate ≥ 95%. |

## Capacity & cost

| Formula / command | What it is | Remember |
|---|---|---|
| `req/s = DAU × req/user ÷ 86,400` | Average requests per second | 1M × 5 ÷ 86,400 = 57.9. |
| `peak = average × peak factor` | Typically 2–4× for consumer traffic | 57.9 × 3 = 173.6 req/s. |
| `L = λ × W` | Little's law: in flight = arrivals × time in system | 174 req/s × 8 s = ~1,400 concurrent streams. |
| `replicas = ceil(peak ÷ req/s per replica)` | Use measured goodput at your SLO, at ~80% | 173.6 ÷ 3.1 = 56. |
| `$/1M tok = $/h ÷ (tok/s × 3,600) × 10⁶` | Price of an hour ÷ tokens made in it | $5/h at 1,000 tok/s ≈ $1.39. |
| `goodput` | Requests per second that meet TTFT and TPOT | Raw tokens/s at unlimited latency isn't capacity. |

## Interview prep

Practise using these numbers out loud in the [mock interview](../interview-prep/mock-interview-25-questions.md).
