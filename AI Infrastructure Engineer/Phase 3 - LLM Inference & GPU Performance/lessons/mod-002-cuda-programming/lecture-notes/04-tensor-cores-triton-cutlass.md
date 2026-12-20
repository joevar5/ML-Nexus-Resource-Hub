# Lecture 04: Tensor Core Programming: MMA, WGMMA, Triton and CUTLASS

## Learning Objectives

By the end of this lesson, you will be able to:

- Compute the gap between CUDA-core and tensor-core throughput, and the data-movement it implies
- Describe the tensor-core programming interfaces across generations: WMMA, `mma.sync`, Hopper WGMMA, Blackwell `tcgen05`
- Explain why operand layout, shared-memory swizzle and accumulator placement decide the speed
- Write a Triton GEMM and explain what the compiler does for you
- Choose between cuBLAS, Triton, CUTLASS/CuTe and hand-written PTX for a given kernel, with a cost/benefit argument

## Assumed from earlier

- Matmul ladder to ~69% (FP32 CUDA cores): tiling, register tiling, vectorized loads (Lesson 2).
- Multi-stage pipelines, TMA, warp specialization (Lesson 3).
- Tensor core throughput numbers and TF32/BF16/FP8 formats (Module 1, Lectures 1 and 6; Exercise 6).

## Table of Contents

1. [The throughput gap](#the-throughput-gap)
2. [Warp-level tensor cores: WMMA and mma.sync](#warp-level-tensor-cores-wmma-and-mmasync)
3. [Hopper: WGMMA](#hopper-wgmma)
4. [Blackwell: tensor memory and tcgen05](#blackwell-tensor-memory-and-tcgen05)
5. [Triton: the tile language](#triton-the-tile-language)
6. [CUTLASS and CuTe](#cutlass-and-cute)
7. [Choosing the tool](#choosing-the-tool)
8. [Worked example: how far is the kernel from the roof?](#worked-example-how-far-is-the-kernel-from-the-roof)
9. [Common pitfalls](#common-pitfalls)
10. [Practice problems](#practice-problems)

---

## The throughput gap

H100 SXM5 dense peaks (no sparsity):

| Path | Peak | vs FP32 CUDA cores |
|---|---|---|
| FP32 CUDA cores | ~67 TFLOPS | 1× |
| TF32 tensor cores | ~495 TFLOPS | ~7× |
| BF16 / FP16 tensor cores | ~989 TFLOPS | ~15× |
| FP8 tensor cores | ~1,979 TFLOPS | ~30× |

Marketing numbers are often quoted **with 2:4 sparsity**, which doubles them. Always check which one you are reading (Module 1, Exercise 6).

A 15× compute increase against a 3.35 TB/s HBM that did not grow 15× means the kernel's **operand supply** is the problem. The ridge point moves:

```
BF16 ridge = 989e12 / 3.35e12 ≈ 295 FLOP/byte   (FP32: 20)
```

A GEMM needs an arithmetic intensity far above 295 *at HBM*, which only big tiles plus L2/cluster reuse deliver. That is why Lesson 3's pipeline and multicast exist, and why a tensor-core kernel is mostly a data-movement program with a very small math core.

---

## Warp-level tensor cores: WMMA and mma.sync

**Ampere and earlier** (Volta, Turing, Ampere): a tensor-core op is a **warp-wide** instruction. All 32 threads cooperatively hold fragments of the operands and the result.

Two ways to write it:

**WMMA** (C++ API, portable, coarse):

```cpp
#include <mma.h>
using namespace nvcuda::wmma;

fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a;
fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b;
fragment<accumulator, 16, 16, 16, float> c;

fill_fragment(c, 0.0f);
load_matrix_sync(a, A_tile_ptr, lda);     // from shared (or global) memory
load_matrix_sync(b, B_tile_ptr, ldb);
mma_sync(c, a, b, c);                     // one 16x16x16 matmul, FP32 accumulate
store_matrix_sync(C_ptr, c, ldc, mem_row_major);
```

The layout of a `fragment` across threads is opaque, which is convenient and limits fusion (you cannot easily apply a custom epilogue per element with known indexing).

**`mma.sync` PTX** (what CUTLASS and fast kernels use): explicit shapes such as `m16n8k16` (BF16 → FP32), with the register layout documented. You also use **`ldmatrix`**, which loads 8×8 tiles from shared memory directly into the per-thread fragment registers, and you choose the shared-memory layout so `ldmatrix` is bank-conflict-free (the XOR swizzle of Lesson 2).

Key facts:

- Inputs are low precision (FP16/BF16/TF32/INT8), accumulation is FP32 (or INT32).
- A thread's share of an `m16n8k16` BF16 op: 4 × 32-bit registers of A, 2 of B, 4 FP32 accumulators.
- The compute is fast enough that the **shared-memory load of the operands** becomes the limiter, so you software-pipeline `ldmatrix` loads for the next k-slice behind the current MMAs.

---

## Hopper: WGMMA

Hopper (sm_90a) adds **warpgroup MMA** (`wgmma.mma_async`):

- Issued by a **warpgroup** = 4 warps = 128 threads.
- Large shapes: `m64nNk16` for 16-bit inputs, `N` up to 256 (so one instruction does a 64 × 256 × 16 tile).
- **Operand B must be in shared memory**, operand A can be in shared memory or registers, and the **accumulator lives in registers**.
- It is **asynchronous**: the instruction returns immediately and the tensor cores run in the background. You synchronize with `wgmma.fence`, `wgmma.commit_group` and `wgmma.wait_group N`.
- Operands in shared memory are described by a **matrix descriptor** (address, leading/stride byte offsets, swizzle mode), so the hardware reads shared memory directly without `ldmatrix` going through registers.

Why this is a step change:

1. **Registers are no longer touched for operands**, so more registers hold accumulators → bigger per-warpgroup tiles → more reuse per byte loaded.
2. **Async issue** lets one warpgroup keep several MMAs in flight while it does the epilogue of the previous tile, or lets a second warpgroup ping-pong (Lesson 3).
3. It pairs with **TMA**: TMA writes the tile in a swizzled layout, the WGMMA descriptor reads it in that same layout, and no thread touches the data.

The shape of a Hopper mainloop:

```
producer warp:  wait empty[s]  →  TMA load A,B tile into smem[s]  →  arrive full[s]
consumer WG:    wait full[s]   →  for k16 in tile: wgmma.mma_async(acc, descA, descB)
                                   wgmma.commit_group
                                   wgmma.wait_group(1)     // keep one group in flight
                                   arrive empty[s-1]       // release the stage we finished
epilogue:       wgmma.wait_group(0) → convert acc → store (via smem + TMA store)
```

Rules that bite: the shared-memory descriptor's swizzle and the TMA swizzle must match; the accumulator registers must not be read or written between `wgmma` issue and `wait_group`; and WGMMA needs `-arch=sm_90a` (Lesson 1).

---

## Blackwell: tensor memory and tcgen05

Blackwell (sm_100a) changes the contract again. I give the structure; **verify instruction shapes and limits in the PTX ISA for your CUDA version**.

- **Tensor Memory (TMEM):** a new on-chip memory per SM (256 KB on B200) that holds MMA **accumulators**. Accumulators are no longer in the register file, which frees the registers and removes the register-allocation bottleneck from Hopper.
- **`tcgen05.mma`:** issued by a **single thread**, not a warpgroup. The MMA reads operands from shared memory (or TMEM for A) and accumulates into TMEM asynchronously. Data moves between TMEM and registers with `tcgen05.ld` / `tcgen05.st` for the epilogue.
- **CTA pairs:** two cooperating blocks (a 2-SM cluster) can issue one MMA across both SMs, doubling the tile and sharing operand loads.
- **New low-precision formats:** FP4 and FP6 and block-scaled MX/NVFP4 formats, with per-block scale factors consumed by the MMA instruction.

What it means for kernel design: the producer/consumer split of Lesson 3 gets simpler on the issue side (one thread feeds the MMA), the epilogue becomes a TMEM-to-register-to-global pipeline you can overlap with the next tile's math, and the cluster/multicast/2-SM structure becomes the default rather than an optimization.

---

## Triton: the tile language

**Triton** is a Python-embedded language where you write the program for **one tile (block)** and the compiler handles thread mapping, shared memory, async copies, swizzles and MMA selection.

A complete BF16 GEMM kernel, close to the official tutorial:

```python
import triton, triton.language as tl

@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b_ptrs = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K - k * BK), other=0.0)
        b = tl.load(b_ptrs, mask=(rk[:, None] < K - k * BK) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)                 # becomes tensor-core MMA/WGMMA
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    c = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptrs, c, mask=(rm[:, None] < M) & (rn[None, :] < N))
```

Launch with `grid = (cdiv(M, BM), cdiv(N, BN))`. What you did **not** write: thread indices, shared memory, `__syncthreads`, `cp.async`, the swizzle, the MMA instruction. Triton picked them from the tile shapes and `num_warps` / `num_stages` launch options (the same `STAGES` knob as Lesson 3).

You tune with `@triton.autotune` over `BM, BN, BK, num_warps, num_stages`. On Hopper and newer, the compiler can use WGMMA and TMA (version dependent; check your Triton release notes and inspect the generated PTX with `kernel.asm['ptx']`).

Where Triton shines: fused ops (softmax, layernorm, attention variants, dequantize-then-matmul, MoE routing), fast iteration, and correct-enough speed in tens of lines. Where it struggles: the last 10 to 20% on the newest hardware features (explicit warp specialization, exotic layouts, cluster-level control), because those need decisions the compiler does not expose or makes conservatively.

---

## CUTLASS and CuTe

**CUTLASS** is NVIDIA's open-source C++ template library for GEMM and convolution, and the reference for how to use each architecture's features. Version 3 builds on **CuTe**, a **layout algebra**: a `Layout` is a function from logical coordinates to memory offsets, with operations to compose, partition and tile layouts. A swizzle, a tensor-core operand layout and a TMA box are all expressed as CuTe layouts, which is why one mainloop can target Ampere and Hopper by changing the "atom" and "collective".

Structure of a CUTLASS 3 kernel:

```
Kernel (grid-level scheduling, persistent / stream-K)
 └─ CollectiveMainloop  (TMA + pipeline + WGMMA, warp-specialized)
 └─ CollectiveEpilogue  (accumulator → fused epilogue → store)
Tile shape, cluster shape, stage count, schedule: template parameters
```

What you gain: speed equal to or close to cuBLAS (cuBLAS often uses these kernels), epilogue fusion (bias, activation, scaling, quantization) inside the GEMM, grouped GEMM for MoE, FP8/block-scaled variants. The price: C++ template complexity, long compile times, and steep learning for CuTe.

---

## Choosing the tool

| Need | Use |
|---|---|
| Standard dense GEMM / conv | **cuBLAS / cuDNN** (via PyTorch). Do not write it |
| A fused op around a GEMM (bias, GELU, scaling, quant) | CUTLASS epilogue visitor, or Triton, or `torch.compile` |
| New op, fast prototype, research | **Triton** |
| Attention variants, softmax, norms, small fused kernels | Triton, or a library kernel (FlashAttention, FlashInfer) |
| Peak performance on the newest chip, custom schedule | **CUTLASS/CuTe** |
| Instruction-level control, a feature the libraries do not expose yet | Inline PTX in CUDA C++ |
| Elementwise / reduction, memory-bound | Plain CUDA or Triton; no tensor cores needed |

A rule you can defend in review: **start one level higher than you think you need, and only drop down when a profile says the lower level is faster by enough to pay for its maintenance.** A 10% win in a kernel that is 3% of step time is 0.3% of the step.

---

## Worked example: how far is the kernel from the roof?

You wrote a Triton BF16 GEMM, `M = N = K = 8192`, and measured **0.95 ms** on an H100 SXM.

1. FLOPs: `2 × 8192³ = 1.0995e12` (1.10 TFLOP).
2. Achieved: `1.0995e12 / 0.95e-3 = 1,157 TFLOPS`? That is above the 989 TFLOPS peak, so the measurement or the problem statement is wrong. (A common cause: clocks measured without sync, so you timed the launch.) Redo with events and warm-up: **1.60 ms**.
3. Achieved: `1.0995e12 / 1.60e-3 = 687 TFLOPS` = **69% of peak**. cuBLAS on the same shape typically lands in the 70 to 80% range (verify on your hardware).
4. Memory floor: `3 × 8192² × 2 B = 403 MB / 3.35e12 = 120 µs`, so this is nowhere near memory-bound; the roof is compute.
5. Where is the 31% going? Candidates, in order: tile too small for the shape (try 128 × 256, `num_stages` 4 to 5), wave quantization (`(8192/128)·(8192/256) = 2,048` tiles on 132 SMs = 15.5 waves → 96.9% efficiency, fine), no warp specialization/TMA in this Triton version, clocks throttling under load (check `nvidia-smi -q -d CLOCK`).
6. Decision: spend a day tuning Triton configs; if still < 75%, compare against cuBLAS and, only if the op is on the critical path, look at CUTLASS.

The method is the point: **achieved / peak, then find which resource is binding** (Module 3 shows how to read that off Nsight Compute).

---

## Common pitfalls

### 1. Timing the wrong thing

Without events/sync and warm-up you will "beat" the hardware peak. If your result exceeds peak, the measurement is wrong.

### 2. Layout and dtype mismatches

WGMMA/MMA want specific layouts (K-major vs MN-major for each operand) and swizzles. The result is wrong values or bank conflicts, not an error.

### 3. Reading accumulators too early

On Hopper, touching the accumulator registers between `wgmma` issue and `wait_group` is a race. Insert the fence/wait the instruction requires.

### 4. Precision surprises

BF16 has 8 bits of mantissa precision; FP16 10. Accumulate in FP32 and compare against an FP32 reference with tolerances suited to the dtype (Lesson 5).

### 5. Sparsity-inflated peaks

Using a 2:4-sparse TFLOPS number as the roof for a dense kernel makes every kernel look 2× worse than it is.

### 6. Autotuning on one shape

The best Triton config at 4096³ can be slow at the skinny shapes of decode (`M = 8 to 64`). Autotune per shape bucket, and know that small-`M` GEMMs are memory-bound on the weights (Module 1, Lecture 5).

### 7. Dropping to PTX too early

A hand-written kernel is a maintenance liability and may be slower on the next architecture. Ship the library kernel unless the profile justifies it.

---

## Practice problems

**P1.** A BF16 GEMM with `M = 16, N = 8192, K = 8192` (decode with batch 16). FLOPs? Bytes of weights? Arithmetic intensity? Which roof binds on an H100, and what does that say about tensor-core tuning for this shape?

**P2.** A Triton GEMM measures 4,000 µs at `M = N = K = 6144`. Achieved TFLOPS and % of BF16 peak (989)?

**P3.** On Hopper, why can a WGMMA-based kernel use a bigger per-warpgroup tile than an `mma.sync` kernel in the same register budget?

**P4.** You must add a fused "scale + bias + GELU + FP8 quantize" epilogue to a GEMM. Which tool do you start with and why?

**P5.** Your kernel reaches 1,300 TFLOPS BF16 on an H100 SXM. What is the most likely mistake?

### Answers

**A1.** FLOPs `2 × 16 × 8192 × 8192 = 2.15 GFLOP`. Weights `8192 × 8192 × 2 B = 134 MB` (activations are tiny). AI `= 2.15e9 / 1.34e8 ≈ 16 FLOP/byte`, far below the BF16 ridge (~295). **Memory-bound**: the time floor is `134e6 / 3.35e12 = 40 µs`. Tensor-core tuning is irrelevant; what matters is streaming the weights at peak bandwidth (wide loads, enough bytes in flight, split-K to fill the SMs), and lower precision weights (FP8/INT4) cut the bytes.

**A2.** `2 × 6144³ = 4.638e11` FLOP. `4.638e11 / 4.0e-3 = 116 TFLOPS`, i.e. **11.7% of 989**. Something is badly wrong (not using tensor cores, FP32 path, tiny tiles, or unsynchronized timing in the other direction). Check the PTX for `mma`/`wgmma`.

**A3.** Operands are read from shared memory by the tensor core directly (via descriptors), so registers hold only accumulators (and optionally A). Under `mma.sync` the A and B fragments also occupy registers and must be loaded through `ldmatrix` for each k-slice. More registers for accumulators means a bigger output tile per warpgroup, and a bigger tile means more reuse per byte loaded.

**A4.** Start with **CUTLASS** (epilogue visitor tree) or **Triton**. Both fuse the epilogue so the BF16/FP32 accumulator is never written to HBM and re-read. Triton if you need it in an afternoon and the GEMM is not the top kernel; CUTLASS if this GEMM dominates and you need cuBLAS-level mainloop speed.

**A5.** The measurement. 1,300 TFLOPS exceeds the dense BF16 peak (989); likely causes: timing without synchronization, comparing against the sparse (2×) peak, a problem smaller than claimed, or a miscounted FLOP total (a GEMM is `2·M·N·K`). Fix the timing before celebrating.

---

## Deep dive: how it works (core logic)

### Why accumulation is FP32
A tensor core multiplies low-precision operands exactly and adds into a wider accumulator, so error from summing thousands of products does not grow like it would in BF16. Splitting K across blocks (split-K) changes the order of that sum (Lesson 5).

### Why layout is the whole game
An MMA instruction defines which thread (or warpgroup) holds which element. Getting data from memory into exactly that arrangement, without bank conflicts and without extra instructions, is what ldmatrix, swizzles, TMA boxes and WGMMA descriptors are for. CuTe exists because writing those mappings by hand does not scale.

### Read the originals

- [PTX ISA · mma, wgmma, tcgen05](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [CUDA C++ Programming Guide · Warp matrix functions (WMMA)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-matrix-functions)
- [Triton tutorials · Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- [CUTLASS documentation and CuTe tutorials](https://github.com/NVIDIA/cutlass/tree/main/media/docs)
- [Inside NVIDIA GPUs: Anatomy of High-Performance Matmul Kernels](https://www.aleksagordic.com/blog/matmul)
- [NVIDIA Blackwell architecture technical brief](https://resources.nvidia.com/en-us-blackwell-architecture)
- [CUTLASS GEMM measurement methodology](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary. Instruction shapes, memory sizes and peak numbers vary by SKU and software version; confirm them in the PTX ISA, the architecture whitepaper and your CUDA/Triton/CUTLASS release notes.
