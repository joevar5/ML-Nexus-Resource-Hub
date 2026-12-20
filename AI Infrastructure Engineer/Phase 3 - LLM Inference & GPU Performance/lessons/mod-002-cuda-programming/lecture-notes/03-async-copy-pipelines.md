# Lecture 03: Async Copy Pipelines: cp.async, TMA and Warp Specialization

## Learning Objectives

By the end of this lesson, you will be able to:

- Size a multi-stage shared-memory pipeline from latency, bandwidth and the shared-memory budget
- Write a `cp.async` double/multi-buffered loop and place `commit` / `wait_prior` correctly
- Explain what the Hopper Tensor Memory Accelerator (TMA) does, and why it frees registers and issue slots
- Describe warp specialization (producer and consumer warps, `mbarrier`, register reallocation) and when it beats a uniform kernel
- Use clusters and TMA multicast to cut L2 traffic

## Assumed from earlier

- Tiled GEMM with shared memory, coalescing, bank conflicts, register tiling (Lesson 2).
- Streams and async launches at the **grid** level (Module 1, Lecture 2). This lesson is the same idea **inside one block**: overlap the next tile's loads with the current tile's math.
- Reading SASS and `-arch=sm_90a` (Lesson 1).

## Table of Contents

1. [Why the classic tiled loop stalls](#why-the-classic-tiled-loop-stalls)
2. [Sizing a pipeline](#sizing-a-pipeline)
3. [cp.async (Ampere)](#cpasync-ampere)
4. [TMA (Hopper)](#tma-hopper)
5. [Warp specialization](#warp-specialization)
6. [Clusters and multicast](#clusters-and-multicast)
7. [Worked example: a 4-stage GEMM pipeline on H100](#worked-example-a-4-stage-gemm-pipeline-on-h100)
8. [Common pitfalls](#common-pitfalls)
9. [Practice problems](#practice-problems)

---

## Why the classic tiled loop stalls

The loop from Lesson 2:

```cpp
for (t = 0; t < K/TS; ++t) {
    As[..] = A[..];  Bs[..] = B[..];     // global -> register -> shared
    __syncthreads();
    compute from As, Bs;
    __syncthreads();
}
```

Each iteration: **load, wait, compute, wait**. While threads wait for global memory (hundreds of cycles), the math units idle. Other resident blocks can fill the gap, but a high-performance GEMM runs only 1 to 2 blocks per SM (big tiles, many registers), so there is little else to run. The loads also go through **registers** (global → register → shared), which burns registers and instruction issue slots.

The fix is to **issue the next tile's load before computing the current one**, so memory and math overlap *within* the block. That is software pipelining, and the hardware features in this lesson exist to make it cheap.

---

## Sizing a pipeline

How many tiles must be in flight? Use Little's law: bytes in flight = latency × bandwidth.

Per SM on an H100 SXM5 (illustrative; measure with a microbenchmark):

```
HBM bandwidth per SM  = 3.35 TB/s / 132 SMs ≈ 25 GB/s
global latency        ≈ 600 ns (planning number)
bytes in flight / SM  ≈ 25e9 × 600e-9 ≈ 15 KB   (just to saturate HBM)
```

Now the shared-memory budget. A BF16 GEMM with a 128 × 128 output tile and `BK = 64`:

```
A tile = 128 × 64 × 2 B = 16 KB      B tile = 64 × 128 × 2 B = 16 KB
one stage = 32 KB
```

H100 allows up to ~227 KB of shared memory per block (228 KB per SM, minus reserved). With 4 stages = 128 KB you fit one block per SM with room to spare; 6 stages = 192 KB still fits. So you can keep several 32 KB stages loading while one computes, far more than the 15 KB needed for HBM alone, which leaves headroom for L2 latency and jitter.

Also check the **compute side**. Per stage the tile does `2 × 128 × 128 × 64 = 2.1 MFLOP`. At an SM's share of dense BF16 tensor throughput (989 TFLOPS / 132 ≈ 7.5 TFLOPS) that is ~280 ns of math per stage, which is less than the ~600 ns load latency. So **at least 2 to 3 stages must always be in flight**, or the tensor cores starve. That is why production GEMM kernels use 3 to 7 stages, limited by shared memory.

Stage count trade: more stages → more latency hidden, less shared memory for the tile or for a second block per SM.

---

## cp.async (Ampere)

Ampere (sm_80) added **asynchronous copy from global to shared memory** that bypasses the register file:

- It is a **copy of 4, 8 or 16 bytes per thread** (16 B is the efficient case, `cp.async.cg`).
- It does not occupy registers while in flight, and it does not stall the issuing thread.
- You group copies into **commit groups** and later wait until at most N groups are still pending.

CUDA C++ primitives (`#include <cuda_pipeline.h>`; libcu++ `cuda::pipeline` wraps the same hardware):

```cpp
__pipeline_memcpy_async(&smem[..], &gmem[..], 16);   // enqueue 16 B copy
__pipeline_commit();                                 // close the current group
__pipeline_wait_prior(N);                            // wait until <= N groups are pending
```

A multi-stage main loop (`STAGES` buffers, prefetch distance `STAGES - 1`):

```cpp
// Prologue: fill STAGES-1 stages, one commit group per stage
for (int s = 0; s < STAGES - 1; ++s) {
    load_tile_async(s, /*k_tile=*/s);      // issues cp.async for A and B tile s into smem[s]
    __pipeline_commit();
}

for (int k = 0; k < k_tiles; ++k) {
    __pipeline_wait_prior(STAGES - 2);     // oldest outstanding group (tile k) has landed
    __syncthreads();                       // all threads' copies for tile k are visible

    // Start the load for tile k + STAGES - 1 into the slot we just finished reading
    int next = k + STAGES - 1;
    if (next < k_tiles) load_tile_async(next % STAGES, next);
    __pipeline_commit();                   // commit even if empty, to keep group counting uniform

    compute_tile(k % STAGES);              // MMAs / FMAs on smem[k % STAGES]
}
```

How to read it: at the top of iteration `k` there are `STAGES - 1` groups outstanding (tiles `k .. k+STAGES-2`). `wait_prior(STAGES-2)` waits until at most `STAGES-2` remain, so tile `k` is done. The slot being overwritten by `next` is `(k + STAGES - 1) % STAGES = (k - 1) % STAGES`, which holds tile `k - 1`, already consumed in the previous iteration, which is why one `__syncthreads()` per iteration is enough.

With `STAGES = 2` this is classic **double buffering**. With 3 or 4, it hides longer latency.

Cost note: the commit/wait bookkeeping is per thread, and all threads still do the address math for their copies. That per-thread overhead is what TMA removes.

---

## TMA (Hopper)

Hopper (sm_90) adds the **Tensor Memory Accelerator**: a hardware copy engine in each SM that moves a whole **multi-dimensional tile** between global and shared memory from **one instruction issued by one thread**.

What changes:

| | cp.async | TMA |
|---|---|---|
| Issued by | every thread, 16 B each | **one thread** per tile |
| Address generation | your index math in each thread | hardware, from a **tensor map** (descriptor) |
| Out-of-bounds | you write guards | hardware zero-fills |
| Layout in smem | you apply padding/swizzle | hardware applies a swizzle mode (e.g. 128B) |
| Completion | commit groups | **`mbarrier`** transaction count |
| Registers / issue slots | used by every thread | nearly none |

Setup, on the host:

```cpp
// Describe a 2D tile of a row-major BF16 matrix once, as a CUtensorMap (driver API)
cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, /*rank=*/2, gptr,
                       global_dims, global_strides_bytes, box_dims /*e.g. {64,128}*/,
                       elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
```

Constraints to remember: the global address and strides must be **16-byte aligned**, box sizes have limits (each box dimension ≤ 256 elements), and the swizzle mode must match how the tensor-core instruction reads shared memory (Lesson 4).

In the kernel, **one elected thread** starts the copy and tells an `mbarrier` how many bytes to expect:

```cpp
// one thread:
mbarrier_arrive_expect_tx(&full[stage], bytes_in_this_stage);   // "expect 32 KB"
tma_load_2d(&smem_A[stage], &mapA, k_coord, m_coord, &full[stage]);
tma_load_2d(&smem_B[stage], &mapB, n_coord, k_coord, &full[stage]);
// consumers later:
mbarrier_wait(&full[stage], phase);   // returns when the byte count has arrived
```

(`mbarrier_*` and `tma_load_2d` are shown as pseudo-names for the PTX instructions `mbarrier.arrive.expect_tx`, `mbarrier.try_wait` and `cp.async.bulk.tensor`; CUTLASS/CuTe wrap them. Use the library until you need to write PTX.)

An **`mbarrier`** is a shared-memory object that counts both arrivals and expected bytes. The consumer does not need a `__syncthreads()`; it waits on exactly the barrier for exactly the stage it needs. That fine-grained completion is what makes the next idea possible.

---

## Warp specialization

If one thread can issue all the loads, the other threads should not wait for it. **Warp specialization** gives different warps different jobs in the same block:

```
          ┌───────────── producer warp(s) ─────────────┐
          │ wait empty[s] → issue TMA → arrive full[s]  │
          └───────────────┬─────────────────────────────┘
                shared-memory ring buffer (STAGES slots)
          ┌───────────────┴─────────────────────────────┐
          │ consumer warpgroup(s): wait full[s] →       │
          │   WGMMA on stage s → arrive empty[s]        │
          └─────────────────────────────────────────────┘
```

Two barrier arrays coordinate the ring: **`full[s]`** (data landed) and **`empty[s]`** (stage consumed, safe to refill). The producer runs ahead until the ring is full; the consumer runs until it is empty. Neither waits on `__syncthreads()`, so a slow load does not stop a warp that has other work.

Why it wins on Hopper:

- The tensor-core instructions (WGMMA, Lesson 4) are **asynchronous**, so consumers issue them back to back and need few extra instructions.
- The producer needs almost no registers (it only issues TMA), while consumers need many (large accumulators). Hopper lets you **reallocate registers between warp groups** at runtime with `setmaxnreg`: for example the producer drops to ~40 registers and the consumers raise to ~232 (CUTLASS uses numbers in this range; check the version you build). That is how a 128 × 256 tile of FP32 accumulators fits.
- A kernel can run **two consumer warpgroups** either **cooperatively** (both work on the same big tile) or in a **ping-pong** schedule (one does MMA while the other does its epilogue, hiding the epilogue behind the other's math).

FlashAttention-3 uses exactly this: producer warp with TMA, consumer warpgroups doing WGMMA, and ping-pong between softmax and the matmuls (Module 4).

When is it **not** worth it? Small problems, memory-bound kernels (elementwise, reductions, decode attention with small batch), and anything where the math per tile is too small to need hiding. A plain `cp.async` multi-stage kernel is simpler and often within a few percent. Specialization pays when tensor-core throughput is the limit.

---

## Clusters and multicast

In a GEMM, a block at tile `(m, n)` loads the A row-panel for `m` and the B column-panel for `n`. All blocks with the same `m` load the **same A tiles**. With a **cluster** of 2 blocks along `n` (Module 1, Lecture 2), TMA can **multicast**: load the A tile once from L2 and deliver it into both blocks' shared memory.

```
L2 traffic for A tiles: halved with a 2-block cluster, quartered with 4
```

Earlier arithmetic: a 128 × 128 tile has AI of 64 FLOP per byte loaded (BF16), so 132 SMs at full tensor rate demand `989e12 / 64 ≈ 15 TB/s` from L2/HBM combined, about 4.6× what HBM supplies. L2 reuse covers part of it; multicast cuts the L2 side further and lets the kernel use a bigger effective tile. This is the main reason Hopper GEMMs use clusters of 2 (sometimes 4).

---

## Worked example: a 4-stage GEMM pipeline on H100

Problem: BF16 GEMM, `M = N = K = 4096`, tile 128 × 256, `BK = 64`, 4 stages.

1. **Stage size:** A 128 × 64 × 2 = 16 KB, B 64 × 256 × 2 = 32 KB → **48 KB**/stage. 4 stages = **192 KB**, under the ~227 KB limit, so 1 block/SM.
2. **Tiles:** `(4096/128) × (4096/256) = 32 × 16 = 512` output tiles. On 132 SMs: `ceil(512/132) = 4` waves, `512 / 528 = 97%` wave efficiency (Module 1, Lecture 2).
3. **FLOPs:** `2 × 4096³ = 137.4 GFLOP`. At ~70% of the 989 TFLOPS dense peak (a realistic target): `137.4e9 / 692e12 = 0.20 ms`.
4. **Memory time floor:** unique bytes `(A + B + C) = 3 × 4096² × 2 B = 100.7 MB` → `100.7e6 / 3.35e12 = 30 µs`. The kernel is firmly **compute-bound**; the pipeline's job is to keep the tensor cores fed (math per stage ≈ `2 × 128 × 256 × 64 = 4.2 MFLOP` ≈ 560 ns at one SM's peak share vs ~600 ns load latency, so ≥ 2 stages in flight, 4 gives margin).
5. **Without the pipeline** (load, wait, compute): per stage ≈ 600 ns load + 560 ns compute = 1.16 µs instead of 0.56 µs → about **2× slower**, matching the gap you see between a plain tiled kernel and a pipelined one.

---

## Common pitfalls

### 1. `wait_prior` off by one

`wait_prior(STAGES-1)` instead of `STAGES-2` lets compute read a tile whose copy is still in flight: wrong results that appear only under load. Do not rely on the sanitizer to flag async-copy hazards; test against a reference at several problem sizes and stage counts.

### 2. Forgetting `__syncthreads()` after `cp.async` waits

`wait_prior` only guarantees *your* thread's copies are done. Other threads' copies need the barrier.

### 3. Empty commits skipped in the tail

If you do not commit for the last iterations, the group count shifts and `wait_prior(N)` waits on the wrong group. Commit uniformly (empty groups are legal).

### 4. Misaligned TMA descriptors

Global base address or a stride not a multiple of 16 bytes: the tensor-map creation fails or the kernel faults. Pad leading dimensions.

### 5. Swizzle mismatch

TMA writes with swizzle 128B but the consumer reads as if linear: the data is *there*, in the wrong banks, giving garbage or conflicts. The TMA swizzle and the WGMMA shared-memory descriptor must agree.

### 6. Too many stages

6 stages × 48 KB blows the shared-memory budget, drops to a smaller tile, or removes the second block per SM. Count the bytes before you raise `STAGES`.

### 7. Specializing a memory-bound kernel

Producer/consumer machinery adds barriers and a mostly idle producer warp. For an elementwise or decode-attention kernel, use plain `cp.async` or vector loads.

---

## Practice problems

**P1.** A100 (no TMA): HBM bandwidth 2.0 TB/s over 108 SMs, 700 ns latency. How many bytes must be in flight per SM to saturate HBM? With 32 KB stages, how many stages is the minimum?

**P2.** A BF16 GEMM tile is 256 × 128 with `BK = 32`. Bytes per stage? How many stages fit in 200 KB? Arithmetic intensity of the tile in FLOP/byte loaded?

**P3.** In the `cp.async` loop above with `STAGES = 3`, which `wait_prior` argument is used, which buffer slot is overwritten at iteration `k = 5`, and which slot is computed?

**P4.** Explain in two sentences why a producer warp can run with ~40 registers while a consumer warpgroup needs ~230.

**P5.** Two blocks in a cluster share A tiles via multicast. If each block's tile needs 16 KB of A and 32 KB of B per stage, how many L2→SM bytes per stage does the cluster load, with and without multicast?

### Answers

**A1.** `2.0e12 / 108 = 18.5 GB/s` per SM × 700 ns = **~13 KB** in flight. One 32 KB stage already exceeds that; **2 stages** (one computing, one loading) is the minimum, 3 to 4 for margin against jitter.

**A2.** A: 256 × 32 × 2 = 16 KB; B: 32 × 128 × 2 = 8 KB → **24 KB/stage**; `floor(200/24) = 8` stages. AI = `2·256·128·32 / 24,576 = 2,097,152 / 24,576 = 85.3` FLOP/byte (= `BM·BN / (BM + BN)` for 2-byte elements).

**A3.** `wait_prior(STAGES - 2) = wait_prior(1)`. At `k = 5`: overwrite slot `(5 + 3 - 1) % 3 = 7 % 3 = 1` (tile 7, which previously held tile 4); compute slot `5 % 3 = 2`.

**A4.** The producer only issues TMA instructions and barrier operations, so it holds a few addresses and loop counters. Consumers hold the **accumulator tile in registers**: a 128 × 256 FP32 tile split across two consumer warpgroups of 128 threads is 16,384 values per warpgroup, i.e. **128 accumulator registers per thread** before fragments, addresses and loop state push it past 200. `setmaxnreg` moves registers from the idle-ish producer to the consumers.

**A5.** Without multicast each block loads its own A and B: 2 × (16 + 32) = 96 KB. With A multicast (same A tile for both blocks) the cluster loads A once: 16 + 2 × 32 = **80 KB** (−17%). Multicasting B instead (if the blocks shared B) would save 32 KB. The saving grows with the share of the shared operand.

---

## Deep dive: how it works (core logic)

### What `cp.async` bypasses
The old path was global → L1 → register → store to shared. `cp.async` goes global → (L2, optionally L1) → shared directly, so the register file and the load/store issue path are not tied up. The `.cg` variant caches at L2 only (right for streaming tiles); `.ca` also caches in L1.

### TMA as a data engine
TMA executes the whole tile copy asynchronously and reports completion by bytes landed on an `mbarrier`. Because completion is a **transaction count**, the consumer can start the moment the last byte arrives, with no block-wide barrier.

### Why GEMM libraries differ by architecture
Ampere kernels are multistage `cp.async` + warp-level `mma.sync`. Hopper kernels are TMA + WGMMA + warp specialization. Blackwell goes further (Lesson 4: tensor memory, single-thread MMA issue). The pattern is the same: **hide memory latency by moving data in the background, and keep the tensor cores busy**.

### Read the originals

- [CUDA C++ Programming Guide · Asynchronous data copies (cp.async, pipelines)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-data-copies)
- [CUDA C++ Programming Guide · Tensor Memory Accelerator](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#tensor-memory-access)
- [PTX ISA · cp.async, cp.async.bulk.tensor, mbarrier](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [CUTLASS: Efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md)
- [FlashAttention-3 (Shah et al., 2024)](https://arxiv.org/abs/2407.08608)
- [Outperforming cuBLAS on H100: A Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary. Latencies, shared-memory limits and register-reallocation values are illustrative; check the architecture docs and your CUTLASS version for exact figures.
