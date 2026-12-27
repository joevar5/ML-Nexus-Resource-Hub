# Lecture 06: GPU Generations and Specs

## Learning Objectives

By the end of this lesson, you will be able to:

- Read an NVIDIA datasheet and spot sparsity-inflated numbers
- Compare A100, H100, L40S and RTX 4090 on memory, bandwidth and formats
- Know what H200, Blackwell and Rubin change (more memory, FP4, faster NVLink)
- Pick a GPU for a workload with a simple procurement checklist

> Lesson 6 of 6. Plan for ~60 minutes. This is the lecture you'll
> reference when someone asks "should we buy A100 or H100 for
> training? L40S or 4090 for inference?" The skill is reading a
> datasheet without losing the plot.

## Table of Contents

1. [Why GPU SKUs matter](#why-gpu-skus-matter)
2. [The reference table](#the-reference-table)
3. [How to read an NVIDIA datasheet](#how-to-read-an-nvidia-datasheet)
4. [A100 — the workhorse](#a100--the-workhorse)
5. [H100 — the transformer engine](#h100--the-transformer-engine)
6. [L40S — the inference card](#l40s--the-inference-card)
7. [RTX 4090 — consumer GPUs at the data-center boundary](#rtx-4090--consumer-gpus-at-the-data-center-boundary)
8. [H200, Blackwell and Rubin](#h200-blackwell-and-rubin)
9. [Procurement decision framework](#procurement-decision-framework)
10. [Practice problems](#practice-problems)

---

## Why GPU SKUs matter

Two reasons performance engineers need to understand GPU SKUs:

1. **Procurement decisions are huge.** A100s are ~$10k each at
   spot, H100s are $25–35k, B100/B200 are $30–40k. An 8-GPU node
   at ~$200k per node × dozens of nodes adds up fast. Picking
   the right SKU for the workload is a six-figure decision per
   rack.

2. **Workloads run differently on different GPUs.** A model that's
   compute-bound on A100 might be memory-bound on a 4090 (different
   ridge points). A model that fits in HBM on H100 (80 GB) might
   not fit on an L40S (48 GB). The same code, the same model — but
   the engineering work is different depending on hardware.

This lecture doesn't make you a SKU expert. It gives you the
five or six numbers per GPU that drive the analysis, plus a
framework for reading a new datasheet when NVIDIA launches the
next chip.

---

## The reference table

The numbers you'll cite for the rest of the curriculum. **All FP32
TFLOPS values are dense (no sparsity); all bandwidth values are
peak HBM/GDDR.** Sources are in `resources.md`.

| Spec | A100 SXM4 80GB | H100 SXM5 80GB | L40S | RTX 4090 |
|---|---|---|---|---|
| Architecture | Ampere | Hopper | Ada Lovelace | Ada Lovelace |
| Compute capability | 8.0 | 9.0 | 8.9 | 8.9 |
| SMs | 108 | 132 | 142 | 128 |
| FP32 CUDA cores | 6,912 | 16,896 | 18,176 | 16,384 |
| FP32 cores per SM | 64 | 128 | 128 | 128 |
| Tensor cores per SM | 4 (3rd gen) | 4 (4th gen) | 4 (4th gen) | 4 (4th gen) |
| Boost clock | ~1.41 GHz | ~1.98 GHz | ~2.52 GHz | ~2.52 GHz |
| Peak FP32 (TFLOPS) | 19.5 | 67 | 91.6 | 82.6 |
| Peak FP16 tensor (TFLOPS, dense) | 312 | 989 | 362 | 330* |
| Peak BF16 tensor (TFLOPS, dense) | 312 | 989 | 362 | 330* |
| Peak FP8 tensor (TFLOPS, dense) | n/a | 1,979 | 733 | 660* |
| Memory | 80 GB HBM2e | 80 GB HBM3 | 48 GB GDDR6 | 24 GB GDDR6X |
| Memory bandwidth (GB/s) | ~2,039 | ~3,350 | ~864 | ~1,008 |
| L2 cache | 40 MB | 50 MB | 96 MB | 72 MB |
| Max shared mem per block | 163 KB | 228 KB | 99 KB | 99 KB |
| Max registers per thread | 255 | 255 | 255 | 255 |
| Max threads per block | 1,024 | 1,024 | 1,024 | 1,024 |
| Max warps per SM | 64 | 64 | 48 | 48 |
| TDP | 400 W | 700 W | 350 W | 450 W |
| Form factor | SXM4 | SXM5 | PCIe | PCIe |
| NVLink? | Yes (12x 50 GB/s) | Yes (18x 50 GB/s) | No (PCIe Gen4 x16) | No |

\* RTX 4090 tensor figures assume FP16 accumulate; with FP32 accumulate
(what training and most inference kernels use) they halve.

A few things to internalize from this table alone:

- **CUDA-cores-per-SM changed in Hopper.** Ampere data-center
  (GA100) had 64 FP32 cores per SM. Hopper and Ada have 128.
  When you derive peak throughput, you need the right "per-SM"
  number for the chip you're analyzing.
- **Consumer Ampere (RTX 30-series) had 128 FP32 cores per SM
  too** — but only by reusing INT32 datapaths. The data-center
  A100 is the outlier with 64.
- **Bandwidth scales sub-linearly with compute generation-over-generation.**
  H100 has 3.4× the compute of A100 but only 1.6× the bandwidth.
  This is why the H100 ridge is higher (more compute per byte).
- **L40S has the most L2 in this table** (96 MB). That
  matters for small-batch workloads whose activations fit in L2 and
  stay there across layers. It does not hold a KV cache or weights,
  which are gigabytes.
- **Max warps per SM dropped from 64 (Ampere) to 48 (Ada).**
  Consumer-class chips have less concurrency capacity but the
  same per-warp throughput. A100/H100's 64-warp ceiling is part
  of why they remain compelling for training workloads.

---

## How to read an NVIDIA datasheet

NVIDIA publishes datasheets for every GPU SKU. They're 4–8 pages.
The numbers you care about, in order:

1. **SM count** and **FP32 CUDA cores total**. Page 1 usually.
2. **Boost clock**. Sometimes "GPU boost clock" or "Peak GPU clock."
3. **Memory size, type, bandwidth, bus width.** All four.
4. **Peak TFLOPS for FP32, FP16/BF16, FP8, INT8.** Look carefully
   at the "with sparsity" footnote — those are 2× cooked numbers.
5. **TDP** — both for power budgeting and for thinking about
   throttling.
6. **NVLink topology**, if any. Multi-GPU performance depends
   heavily on this.

What you can usually ignore:

- "Graphics features" (RT cores, optical-flow accelerators).
- Video encode/decode block counts.
- Display outputs.
- Most "AI TOPS" marketing numbers — they often mix sparsity,
  data types, and tensor-core generations in confusing ways.

Cross-check against the **"Compute Capabilities" section of the CUDA C++ Programming Guide**,
for the architectural limits (max warps, registers, shared mem,
etc.). The Programming Guide is the authoritative source for
*architectural* limits; the datasheet is authoritative for the
*specific SKU's* clocks and bandwidth.

### Where sparsity hides

NVIDIA's "structured sparsity" — typically called 2:4 sparsity —
allows tensor cores to skip 2 out of every 4 values when they're
zero. The reported TFLOPS with sparsity is **exactly 2× the
dense number** for any data type. Tensor-core specs are usually
quoted both ways:

> H100 SXM5: 1,979 TFLOPS FP8 dense, 3,958 TFLOPS FP8 with sparsity

If your model isn't trained with structured sparsity, plan around
the **dense** number. Most workloads in 2026 still are not using
sparsity at training time; some inference flows use it. When you
see "TOPS" or "TFLOPS" in vendor marketing, default-assume sparsity
is included until you confirm otherwise.

---

## A100 — the workhorse

The A100 (Ampere, CC 8.0) launched in 2020 and is still widely
deployed, especially for inference and on secondary markets. Two memory variants: 40 GB and
80 GB. Two form factors: PCIe (250 W) and SXM4 (400 W).

**Why A100 still matters:**

- Mature software stack. Every CUDA-aware library has been
  optimized for it.
- 80 GB HBM2e is enough for many large models without
  partitioning.
- Much cheaper than an H100 per GPU and per hour (prices move fast; check current quotes).
- Plenty of supply on the secondary / colocation market.

**What A100 is bad at:**

- No FP8. If your inference stack uses FP8 (more and more
  do), A100 falls off a cliff vs H100.
- No Transformer Engine, TMA or `wgmma` (Hopper features), so
  Hopper-only kernels such as FlashAttention-3 do not run on it;
  it uses FlashAttention-2 instead.
- Older NVLink (12× 50 GB/s = 600 GB/s aggregate). H100 has
  18× 50 GB/s = 900 GB/s.

**Architectural specifics:**

- 108 SMs × 64 FP32 cores per SM = 6,912 FP32 cores.
- 4 tensor cores per SM × 108 SMs = 432 third-gen tensor cores.
- 65,536 32-bit registers per SM.
- Up to 163 KB shared memory per block (with carveout).
- 40 MB L2 cache.

**The exception case for the "64 cores per SM" rule:** A100 (GA100)
is the only modern data-center SKU with 64 FP32 cores per SM
instead of 128. Other Ampere chips (GA102 / RTX 30-series) have
128. Consumer-vs-datacenter has been the determinant since
Ampere — datacenter prioritizes register file size and tensor-core
throughput; consumer prioritizes raw FP32 count.

A100 is still a smart procurement choice for: workloads that fit
in 80 GB HBM, don't need FP8, and are price-sensitive. Many
inference clusters at companies that aren't bleeding-edge are
still A100-based in 2026.

---

## H100 — the transformer engine

The H100 (Hopper, CC 9.0) launched in 2022 and is the dominant
training chip for frontier-scale models in 2026.

**What's new vs A100:**

- **FP8 tensor cores.** Fourth-gen tensor cores support FP8 at
  ~2× FP16 throughput. With Transformer Engine, FP8 training is
  practical at minimal accuracy loss for LLMs.
- **Transformer Engine.** Software + hardware co-design for
  automatic FP8 scaling. Critical for any production transformer
  training on H100.
- **TMA (Tensor Memory Accelerator).** Hardware-managed
  bulk-asynchronous data movement between HBM and shared memory.
  Lets one warp issue a multi-KB transfer and let it run in the
  background. Used by FlashAttention-3, CUTLASS 3 / cuBLAS and cuDNN
  kernels for Hopper.
- **Thread block clusters.** Multiple blocks can synchronize and
  share memory across SMs in the same cluster. Relaxes the
  "blocks are independent" constraint of every prior generation.
- **DPX instructions.** Hardware acceleration for dynamic
  programming (e.g., Smith-Waterman). Niche but real for
  genomics workloads.
- **Confidential computing.** Encrypted memory pages for
  multi-tenant deployments. Compliance-relevant.

**Numbers worth memorizing:**

- 132 SMs × 128 FP32 cores per SM = 16,896 FP32 cores.
- FP32 peak: 67 TFLOPS (~3.4× A100).
- HBM3 bandwidth: 3,350 GB/s (~1.65× A100).
- 50 MB L2 cache.
- TDP: 700 W (vs A100's 400 W). Density and cooling are real
  constraints in H100 deployments.

**What H100 doesn't help with:**

- Memory-bound kernels that don't decompose into MMAs (e.g.,
  sparse linear algebra, irregular graphs).
- Workloads dominated by host↔device transfer. PCIe Gen5 doubled
  host bandwidth to ~64 GB/s per direction, but that is still ~50×
  below HBM.
- Anything that fits in <40 GB of HBM (you're paying for
  capacity you don't use).

H100 is the right choice for: frontier LLM training, attention-heavy
inference at scale, and anything where the workload runs in FP8
or with tensor-core-friendly arithmetic intensity.

---

## L40S — the inference card

The L40S (Ada Lovelace, CC 8.9) is NVIDIA's data-center inference
SKU, launched 2023. Same chip family as the RTX 4090 (AD102) but
with ECC memory, professional drivers, and a different cooling
profile.

**Why L40S exists:**

- L40 (no S) is more graphics-focused.
- A100 is great but pricey for inference-only workloads.
- H100 is great but absurdly expensive for inference where you
  don't need FP8 training and don't push HBM size limits.

**Specs that matter:**

- 142 SMs × 128 FP32 cores per SM = 18,176 FP32 cores. More raw
  FP32 than A100.
- FP32 peak: 91.6 TFLOPS (4.7× A100, 1.4× H100) at a fraction of
  the H100's price. Its FP16/BF16 tensor peak (362) is close to A100's
  (312), not H100's.
- 48 GB GDDR6 (no HBM, so memory is cheaper).
- Bandwidth: 864 GB/s — significantly lower than A100 (2 TB/s).
  This is the catch.
- 96 MB L2 cache — *largest of any current SKU*. Compensates
  partially for the GDDR bandwidth gap on cache-friendly inference
  loads.
- 350 W TDP.

**The L40S tradeoff:**

L40S is compute-rich and bandwidth-poor relative to A100. LLM
inference has two phases (Lecture 1.5 deep dive): **prefill** is
compute-bound and suits L40S well; **decode** is memory-bound, and
its speed ceiling is bandwidth ÷ bytes read per step. At 864 GB/s
the L40S decodes a given model at well under half the A100's rate
(2,039 GB/s) and about a quarter of the H100's. So:

- Prefill-heavy work (long prompts, short answers: classification,
  RAG re-ranking, embeddings) and image/video models: L40S wins on
  perf-per-dollar.
- Decode-heavy work (chat, long generations): A100/H100 usually win
  per token, because they have 2–4× the bandwidth.

The 96 MB L2 helps kernels whose working set is small (activations
of one layer at small batch). It does not change decode speed much:
the weights and KV cache are gigabytes and still stream from GDDR.

L40S is the right choice for: prefill-heavy or vision inference,
models that fit in 48 GB, and budgets where H100 is out of reach.

---

## RTX 4090 — consumer GPUs at the data-center boundary

The RTX 4090 (Ada Lovelace, CC 8.9) is a consumer card (launch
price $1,599; street prices vary). It has the same AD102 chip as L40S but with
24 GB of GDDR6X, the consumer driver, and a fan-cooled card.

**Why anyone uses 4090s in production:**

- 24 GB is enough for many models (especially with quantization).
- Per-dollar FP32 throughput is *outstanding*. 82.6 TFLOPS for
  $2k is hard to match.
- Local-deployment / on-prem inference where data-center cooling
  doesn't apply.
- Hobbyist and small-business AI workloads.

**Why NVIDIA's EULA mostly forbids it:**

NVIDIA's consumer driver EULA includes a clause prohibiting use
in data centers (with carve-outs for crypto, blockchain, etc.).
Enforcement is uneven, but it's a real legal risk for commercial
deployments.

**Why 4090s aren't a great fit for serious work anyway:**

- **No ECC memory.** Bit flips are rare but not zero, and at
  inference scale (millions of tokens/day) you'll hit them.
- **No NVLink.** Multi-GPU on a 4090 is limited to PCIe (32 GB/s).
  H100/A100 NVLink is 600–900 GB/s aggregate.
- **24 GB ceiling.** A 70B-parameter model in FP16 won't fit in
  one card.
- **Consumer drivers** lack some MIG (multi-instance GPU) and
  virtualization features that data-center deployments rely on.

For the curriculum, the 4090 is a useful pedagogical case: it has
high compute, moderate bandwidth, and a *very* high ridge point
(~82 FLOP/byte). Workloads that look compute-bound on H100 are
often memory-bound on a 4090. Exercise 2 walks you through the
derivation of its peak numbers.

---

## H200, Blackwell and Rubin

Three newer GPUs matter when you plan hardware. The H200 is an H100 with more
and faster memory. The B200 (Blackwell) is a new chip. Rubin is the generation
after it.

| Per GPU | H100 SXM5 | H200 SXM5 | B200 | Rubin |
|---|---|---|---|---|
| Memory | 80 GB HBM3 | 141 GB HBM3e | 180 GB HBM3e | up to 288 GB HBM4 |
| Bandwidth | 3.35 TB/s | 4.8 TB/s | 8 TB/s | up to 22 TB/s |
| FP8 tensor, dense | 1,979 TFLOPS | 1,979 TFLOPS | ~4,500 TFLOPS | see NVIDIA's page |
| FP4 tensor | none | none | ~9,000 TFLOPS dense | up to 50,000 TFLOPS* |
| NVLink | 0.9 TB/s | 0.9 TB/s | 1.8 TB/s | 3.6 TB/s |

B200 values are the [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/)
totals divided by its 8 GPUs. Others: [H200](https://www.nvidia.com/en-us/data-center/h200/),
[Rubin](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/).
Checked December 2026.

\* NVFP4 inference, with NVIDIA's adaptive compression. It is not a dense
number, so don't divide it by the B200 figure to get a speedup.

**What this does to a workload:**

- **Decode follows bandwidth.** Reading 140 GB of 70B FP16 weights once takes
  42 ms at 3.35 TB/s, 29 ms at 4.8 TB/s and 17.5 ms at 8 TB/s. The H200 has the
  same compute as the H100, yet it decodes about 1.4× faster.
- **Prefill follows compute.** The H200 gives you nothing extra there. The B200
  has about 2.3× the FP8 compute of the H100.
- **More memory means more users.** After weights, the rest holds KV cache.

**What is new inside Blackwell:**

- **FP4 tensor cores**, with twice the throughput of FP8.
- **Two dies in one package.** Software sees one GPU.
- **NVLink 5**, twice as fast as on the H100.

**What stays the same:** warps are still 32 threads, the SM is still the
scheduling unit, and your CUDA code still runs.

---

## Procurement decision framework

A simple framework you can apply when asked "which GPU do we buy?":

**Step 1: Is the workload compute-bound or memory-bound at the
expected scale?**

Compute the AI of the kernel (or the dominant kernel). Compare
to the ridge points of candidate GPUs.

**Step 2: How big is the working set?**

If it doesn't fit in HBM, you'll spend wall-clock time on
host↔device transfer regardless of the GPU. If it fits in 24
GB, a 4090 / L40S is plausible. If it needs 80 GB, you're in
A100/H100 territory. If you need 141 GB, H200. If you need 180 GB, B200.

**Step 3: Does the workload need FP8, FP4 or Transformer Engine?**

FP8 inference: Ada (L4/L40S) or Hopper and newer. FP8 training with
Transformer Engine: Hopper or newer. FP4: Blackwell or newer. (2:4 sparsity
works from Ampere on.)

**Step 4: Is this training (sustained, multi-GPU) or inference
(latency-sensitive, often single-GPU)?**

Training: NVLink matters. SXM form factor matters. H100 SXM5 or
H200 SXM5 are the standard. A100 SXM4 if budget is constrained.

Inference: PCIe is fine when the model fits on one GPU (L40S, H100
PCIe, A100 PCIe; sometimes 4090 if the license and constraints permit).
If the model needs tensor parallelism across GPUs, NVLink matters
again (Module 6).

**Step 5: TCO / availability / driver-stack maturity.**

H100 supply has historically been constrained. A100 supply is
mature. L40S is the inference compromise. Blackwell needs newer
software (CUDA 12.8 or later for PyTorch), so check your stack first.

This framework doesn't give you a definitive answer — every real
procurement is more nuanced — but it gives you the shape of the
analysis. The numerical inputs all come from the table at the top
of this lecture.

---

## Practice problems

**P1.** A workload's dominant kernel has AI = 5 FLOP/byte. You're
choosing between A100 (ridge 9.6), H100 (ridge 20), and 4090
(ridge 82). On which GPUs is this workload memory-bound?

**P2.** A model uses 60 GB in FP16. Which of A100 80GB, H100 80GB,
L40S 48GB, RTX 4090 24GB can hold it in a single GPU's HBM?

**P3.** A datasheet quotes "5,000 TFLOPS FP8 with sparsity." What
peak should you plan around for a workload without structured
sparsity?

**P4.** Why is H100's ridge point higher than A100's, and what
does that mean for porting a memory-bound kernel from A100 to H100?

**P5.** You see an inference workload at 90% of A100 FP32 peak.
You move it to L40S (which has 4.7× the FP32 compute of A100).
Predict the speedup. (Hint: think about which ridge you're now
on.)

---

### Answers

**A1.** AI=5 is below A100's ridge (9.6) → memory-bound on A100.
Below H100's ridge (20) → memory-bound on H100. Below 4090's
ridge (82) → memory-bound on 4090. Memory-bound on all three.

**A2.** A100 80GB (yes), H100 80GB (yes), L40S 48GB (no — doesn't
fit), RTX 4090 24GB (no — needs to spill).

**A3.** 2,500 TFLOPS (half the sparsity number). The sparsity
number assumes 50% of weights are zero; without that, you're on
the dense path.

**A4.** H100 has 3.4× A100's compute but only 1.65× the bandwidth,
so compute grew faster than bandwidth. A memory-bound kernel
that achieves a constant fraction of peak bandwidth on both will
see only ~1.65× speedup on H100, not 3.4×. The relative gain on
H100 is highest for compute-bound kernels.

**A5.** Probably much less than 4.7×. The workload was
compute-bound on A100 (90% of FP32 peak), but L40S has 4.7× the
compute and only 0.42× the bandwidth (864/2039). The ridge moves
from 9.6 (A100) to ~106 (L40S — 91,600 GFLOPS / 864 GB/s). Many
workloads that were just barely compute-bound on A100 will be
*memory*-bound on L40S. You might see 1.5–2.5× speedup, not 4.7×.
The L2 cache on L40S (96 MB vs A100's 40 MB) helps somewhat — if
the working set fits in L2.

---

## Module 1 wrap-up

You've now covered:

- **Lecture 1.1** — GPU architecture (SMs, sub-partitions, tensor
  cores, compute capability).
- **Lecture 1.2** — Async execution (waves and the tail effect,
  streams and events, cooperative groups, thread block clusters).
- **Lecture 1.3** — Memory hierarchy (registers, shared, L1, L2,
  HBM, coalescing, bank conflicts).
- **Lecture 1.4** — Warps and occupancy (latency hiding, the
  three resource caps, divergence, warp-level primitives).
- **Lecture 1.5** — Roofline model (arithmetic intensity, ridge
  point, classifying kernels memory-bound vs compute-bound).
- **Lecture 1.6** — GPU generations and SKUs (this lecture).

Everything in the rest of the course reduces to these primitives.
When you read about FlashAttention in Module 4, ask: what's the AI?
What's the memory pattern? Where does it live in the hierarchy?
When you tune a kernel in Module 2: what's the binding occupancy
resource? Is the access coalesced? Is the warp diverging?

You don't need to remember every number in this lecture. You need
to know **how to find them in 90 seconds when you need them.**
Datasheet, ridge point, AI of your workload, predict the bound,
profile to confirm, optimize. That loop is the rest of your
career as a performance engineer.

If the six exercises pass, you're ready for Module 2.

---

*End of Lecture 1.6. End of Module 1 lecture-notes.*

---

## Deep dive: how it works (core logic)

### How to read a generation (a short checklist)
For any GPU, find five numbers and compute the ridge point:

| Number | Why |
| :--- | :--- |
| HBM capacity | does model + KV cache fit? |
| HBM bandwidth | decode speed ceiling |
| Peak FLOPs at each precision (BF16, FP8, FP4) | prefill speed ceiling |
| Interconnect bandwidth (NVLink / PCIe) | tensor-parallel cost |
| Special features (async copy, new formats) | which kernels can reach peak |

### The pattern across NVIDIA generations (approximate, verify per SKU)
- **Ampere (A100):** BF16/TF32 tensor cores, 40/80 GB, ~1.6–2 TB/s, 2:4 structured sparsity. No FP8.
- **Hopper (H100/H200):** adds FP8, TMA, clusters; ~3.35 TB/s (H100), ~4.8 TB/s with more memory (H200). See [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/).
- **Blackwell (B200):** adds FP4/FP6 formats, tensor memory, faster NVLink, ~8 TB/s. See [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/) and [Blackwell architecture brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief).

**The trend that matters:** compute grows faster than bandwidth, so the ridge point climbs each generation. More workloads become memory-bound, so low precision and fusion matter *more* over time.

### Other vendors, same questions
[CDNA 4 architecture whitepaper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf) (AMD MI350: chiplets, matrix cores), [Ten Lessons From Three Generations Shaped Google's TPUv4i](https://doi.org/10.1109/ISCA52012.2021.00010) (inference chips designed around p99 latency, multi-tenancy and cost of ownership), [Trainium3 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) (NeuronCore compute and memory).

### Formats arrive with hardware
FP8 is defined by [OCP 8-bit Floating Point Specification](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf) (E4M3, E5M2); shared-scale block formats by [OCP Microscaling Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf). The list's warning applies: *vendor peak numbers are not performance measurements*. Always benchmark your own workload.

### Read the originals

- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)
- [Blackwell architecture brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief)
- [CDNA 4 architecture whitepaper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)
- [Ten Lessons From Three Generations Shaped Google's TPUv4i](https://doi.org/10.1109/ISCA52012.2021.00010)
- [Trainium3 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)
- [OCP 8-bit Floating Point Specification](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf)
- [OCP Microscaling Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the papers for exact figures.
