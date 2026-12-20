# Lecture 02: Memory Coalescing + Shared Memory

## Learning Objectives

By the end of this lesson, you will be able to:

- Tell a coalesced access from a strided one by reading the index math, and count the sectors a warp touches
- Write a tiled matmul and compute its arithmetic intensity from the tile size
- Size a register tile: accumulators, fragments and the resulting registers per thread and occupancy
- Compute the bank-conflict degree of a shared-memory access pattern and remove it with padding or a swizzle
- Explain why tiling alone reaches ~13% of cuBLAS, register tiling ~69%, and why that still stops short of a tensor-core GPU

## Assumed from earlier

Coalescing, shared memory and the memory latency table are in Module 1, Lecture 3. The compiler and register mechanics are Lesson 1 of this module. This lesson applies them to a real kernel and puts numbers on each rung.

## Coalescing

Threads in a warp access memory simultaneously. If consecutive threads access
consecutive memory addresses (aligned), the GPU coalesces them into one
128-byte transaction. Otherwise, each thread takes a separate transaction.

```cpp
// Coalesced (good): each thread reads its own element from a row
c[blockIdx.x * blockDim.x + threadIdx.x] = ...

// Strided (bad): thread i reads element i * 32 — separate transactions
c[threadIdx.x * 32] = ...
```

## Shared memory

Shared memory is a per-block on-chip scratchpad: ~20–30 cycles latency vs
~400–800 for global memory, and much higher aggregate bandwidth.
Use it for data reused within a block.

### Tiled matmul (classic example)

Naive matmul reads each A and B element multiple times from global memory.
Tile-based matmul loads tiles into shared memory once + each block reuses
them many times.

```cpp
#define TS 32   // tile size; TS*TS threads per block, so TS <= 32
// Assumes N is a multiple of TS; add bounds checks for general N.
__global__ void matmul_tiled(int N, const float* A, const float* B, float* C) {
    __shared__ float As[TS][TS];
    __shared__ float Bs[TS][TS];
    int row = blockIdx.y * TS + threadIdx.y;
    int col = blockIdx.x * TS + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < N / TS; t++) {
        As[threadIdx.y][threadIdx.x] = A[row * N + t * TS + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TS + threadIdx.y) * N + col];
        __syncthreads();
        for (int k = 0; k < TS; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    C[row * N + col] = sum;
}
```

On its own this reaches only ~10–15% of cuBLAS FP32 (12.8% in Boehm's
worklog, see the deep dive below): each thread still does one FMA per two
shared-memory loads. The big jumps come next, from **register tiling**
(each thread computes an 8×8 patch of C, ~69% of cuBLAS), then vectorized
loads, autotuning and warp tiling (~94%). All of that is hand-writable;
tensor cores (TF32/BF16) are a separate, larger step.

## Counting transactions

A warp's load is split into **32-byte sectors**. A fully coalesced warp reading 32 consecutive floats (128 bytes, aligned) touches **4 sectors**, 100% of the bytes fetched are used. The same warp reading with a stride of 32 floats touches **32 sectors** (one per thread) and uses 4 of every 32 bytes fetched: **12.5% efficiency**, an 8× traffic penalty on a memory-bound kernel.

```
efficiency = useful bytes / (sectors touched × 32)
```

This is the number to compute before you look at a profiler: `ncu` reports it as `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` vs requests, and as "uncoalesced global accesses" in the source view.

## Arithmetic intensity of a tile

A thread block that computes a `BM × BN` output tile and steps through K in chunks of `BK` loads `(BM + BN) × BK` elements and does `2 × BM × BN × BK` FLOPs per step.

```
AI (FLOP per byte loaded, FP32) = 2·BM·BN·BK / ((BM + BN)·BK·4) = BM·BN / (2·(BM + BN))
```

| Tile | AI (FP32) | Note |
|---|---|---|
| 1 × 1 (naive) | 0.25 | each FMA needs two loads |
| 32 × 32 | 8 | shared-memory tiling |
| 128 × 128 | 32 | register-tiled blocks |
| 128 × 256 | 42.7 | bigger tile, more reuse, more shared memory |

A bigger tile raises reuse but costs shared memory and registers, which lowers occupancy. Picking the tile *is* the optimization.

## Register tiling: the 69% step

Tiling in shared memory leaves each thread doing one FMA per two shared-memory loads, so the shared-memory pipe, not the FMA units, is the limit. Register tiling gives each thread a `TM × TN` patch of C (say 8 × 8). Per k-step it loads `TM` values of A and `TN` values of B into registers and does `TM × TN` FMAs:

```
FMAs per shared-memory load = TM·TN / (TM + TN) = 64 / 16 = 4      (vs 0.5 before)
```

Cost: registers. An 8 × 8 patch is 64 accumulators, plus the A/B fragments (16), addresses and loop state: ~100 to 128 registers per thread. At 256 threads per block and 128 registers that is 32,768 registers per block, so **2 blocks per SM** on a 64K-register SM, 16 warps, 25% occupancy. This is a case where *low occupancy is the right answer*: the accumulators are the latency-hiding mechanism (many independent FMAs per thread, which is ILP) and spills would cost more than lost warps.

## Vectorized loads

`float4` (128-bit) global and shared loads issue one instruction per four elements instead of four. They need 16-byte alignment, so cast pointers and make the row stride a multiple of 4. Benefits: fewer instructions competing with FFMA for issue slots, and a full 128-bit access per thread helps the memory system reach peak bandwidth. Check the SASS for `LDG.E.128` / `LDS.128` (Lesson 1); if you see four 32-bit loads, the alignment was not provable.

## Bank conflicts

Shared memory has **32 banks**, each 4 bytes wide; word `w` is in bank `w % 32`. A warp access is conflict-free if its 32 threads hit 32 different banks, or the same word (broadcast). If `d` threads hit different words in the same bank, the access takes `d` passes: a **d-way conflict**.

Classic case, a column read of a 32 × 32 float tile:

```cpp
__shared__ float tile[32][32];
float v = tile[threadIdx.x][c];     // thread t reads word t*32 + c  →  bank (t*32 + c) % 32 = c
```

Every thread hits bank `c`: a **32-way conflict**, 32 serialized passes instead of 1. Padding the row to 33 words shifts each row by one bank:

```cpp
__shared__ float tile[32][33];      // word t*33 + c  →  bank (t + c) % 32: all different
```

Cost of padding: 3% more shared memory, and 128-bit vector accesses can no longer be aligned. For tiles that must stay vector-aligned (tensor-core operand tiles, Lessons 3 and 4), kernels use an **XOR swizzle** instead: store element `(r, c)` at column `c ^ (r % 8)` (in 16-byte units), which spreads a column over banks with no padding. CUTLASS and TMA's `SWIZZLE_128B` mode do exactly this.

Check: `ncu` metric `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` should be near zero for the hot loops.

## Reading

- [GPU Memory Bandwidth (Mark Harris)](https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/)
- [Shared Memory Bank Conflicts](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory)

## Practice problems

**P1.** A warp reads `float x = a[threadIdx.x * 4]` from an aligned array. How many 32-byte sectors does it touch, and what is the efficiency?

**P2.** A block computes a 64 × 128 output tile in FP32. What is its arithmetic intensity (FLOP per byte loaded)? Is it above or below an H100's FP32 ridge point (67 TFLOPS / 3.35 TB/s)?

**P3.** Each thread computes a 4 × 8 patch of C. FMAs per shared-memory load? If it needs 80 registers and the block has 128 threads, how many blocks fit per SM (64K registers)?

**P4.** `__shared__ float t[64][64]`; a warp reads `t[threadIdx.x][5]`. What is the conflict degree? What padding fixes it?

**P5.** Your register-tiled kernel is at 69% of cuBLAS FP32 on an H100. Why is the remaining gap not the right thing to chase for an LLM workload?

### Answers

**A1.** Thread t reads bytes `16t .. 16t+3`. The warp spans 512 bytes = 16 sectors, but only 4 of every 16 bytes in each are used: efficiency 4/16 = **25%**, 16 sectors touched instead of 4.

**A2.** `BM·BN / (2(BM+BN)) = 8192 / (2 × 192) = 21.3` FLOP/byte. H100 FP32 ridge: 67e12 / 3.35e12 = **20 FLOP/byte**. 21.3 is just above it, so with perfect reuse from HBM it would be borderline compute-bound; in practice L2 reuse across blocks makes the real traffic lower, which is why the tile fits.

**A3.** `32 / 12 = 2.67` FMAs per load (vs 0.5 for plain tiling). Registers per block: 128 × 80 = 10,240 → `floor(65,536 / 10,240) = 6` blocks (register-bound; threads and shared memory allow more) = 24 warps = 37.5%.

**A4.** Thread t reads word `t × 64 + 5`, bank `(64t + 5) % 32 = 5` for every t: a **32-way conflict**. Pad to `t[64][65]` (word `65t + 5`, bank `(t + 5) % 32`: all distinct), or swizzle.

**A5.** LLM matmuls run on **tensor cores** at BF16/FP8, whose peak is ~15× the FP32 CUDA-core peak (989 vs 67 TFLOPS dense BF16 on an H100 SXM). An FP32 CUDA-core kernel at 100% of cuBLAS is still an order of magnitude below the hardware's useful ceiling. The next two lessons are about the instructions and data movement that reach it.

---

## Deep dive: how it works (core logic)

### The matmul optimization ladder ([How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM))
The task: C = A·B. Each step removes one bottleneck, and each is ~2–10× faster than the last:

1. **Naive:** one thread per C element, loops over K reading A row and B column straight from global memory. Neighbouring threads read non-adjacent B elements → uncoalesced.
2. **Coalesced:** reassign indices so a warp reads consecutive addresses.
3. **Shared-memory tiling:** each block loads a tile of A and a tile of B into shared memory, then computes from there:
```
for t in range(K/T):
    sA[ty][tx] = A[row][t*T + tx]      # coalesced load
    sB[ty][tx] = B[t*T + ty][col]
    __syncthreads()
    for k in range(T): acc += sA[ty][k] * sB[k][tx]
    __syncthreads()
C[row][col] = acc
```
Each loaded element is reused T times → global traffic ÷ T.
4. **Register tiling (1D/2D blocktiling):** each thread computes a small TM×TN block of C. Per step it loads TM values of A and TN values of B into registers and does TM×TN multiply-adds (an outer product). FLOPs per shared-memory load rise from 1 to ~TM·TN/(TM+TN).
5. **Vectorized loads, warp-level tiling, double buffering:** `float4` loads, a warp works on its own sub-tile, and the next tile loads while the current computes. This lands close to cuBLAS.

### Drills that build the instincts
- **Reduction ([Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)):** contiguous active threads, warp shuffles. (See Mod 1 Lesson 04.)
- **Prefix scan ([Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)):** a naive scan reads data multiple times. *Decoupled look-back* has each block publish its local sum plus a status flag; later blocks look back at predecessors' flags to compute their offset, all in **one pass** over memory. Idea to remember: use flags in global memory to chain blocks without a second kernel.
- **Transpose ([Efficient Matrix Transpose in CUDA C/C++](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)):** coalesce both sides through a padded shared tile.

### Going further
[Inside NVIDIA GPUs: Anatomy of High-Performance Matmul Kernels](https://www.aleksagordic.com/blog/matmul) connects layouts, tiling, PTX and the roofline; [Outperforming cuBLAS on H100: A Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) shows the Hopper-era steps (tensor cores, async movement).

### Read the originals

- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM)
- [Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
- [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)
- [Efficient Matrix Transpose in CUDA C/C++](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
- [Inside NVIDIA GPUs: Anatomy of High-Performance Matmul Kernels](https://www.aleksagordic.com/blog/matmul)
- [Outperforming cuBLAS on H100: A Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the papers for exact figures.
