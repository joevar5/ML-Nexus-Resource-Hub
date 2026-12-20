# Lecture 01: Compiler and Kernel Tooling

## Learning Objectives

By the end of this lesson, you will be able to:

- Trace a `.cu` file through nvcc to PTX, SASS and a fat binary, and pick the right `-arch` / `-gencode`
- Read `-Xptxas -v` output and `cuobjdump -sass` to see registers, spills and the instructions the compiler chose
- Use `__launch_bounds__` and `-maxrregcount` to trade registers against occupancy, and predict the spill cost
- Run the four Compute Sanitizer tools and say which bug each one finds
- Decide when a kernel is correct enough to start optimizing

## Assumed from Phase 2 and Module 1

- You can write and launch a kernel with correct index math and a bounds guard (Phase 2, CUDA fundamentals; Module 1, Lecture 2).
- You know the three occupancy caps (registers, shared memory, threads) and that occupancy is a means, not a goal (Module 1, Lecture 4). This lesson does not re-teach occupancy; it shows how the **compiler** sets the register cap.

## Table of Contents

1. [From source to silicon](#from-source-to-silicon)
2. [Choosing the target architecture](#choosing-the-target-architecture)
3. [Registers, spills and `__launch_bounds__`](#registers-spills-and-__launch_bounds__)
4. [Reading SASS](#reading-sass)
5. [Compute Sanitizer: be correct first](#compute-sanitizer-be-correct-first)
6. [Worked example: a register-limited kernel](#worked-example-a-register-limited-kernel)
7. [Common pitfalls](#common-pitfalls)
8. [Practice problems](#practice-problems)

---

## From source to silicon

```
kernel.cu
  │  nvcc splits host and device code
  ├── host code ──► host C++ compiler (gcc/clang/MSVC) ──► object file
  └── device code ─► cicc ──► PTX  (virtual ISA, stable across GPUs)
                              │
                              ▼ ptxas
                            SASS  (real machine code, one per architecture, e.g. sm_90)
                              │
                              ▼ fatbinary
                        embedded in the executable: SASS for chosen archs + optional PTX
```

Why two levels? **PTX** is a virtual instruction set with infinite virtual registers. It stays valid for future GPUs, because the **driver can JIT-compile PTX** to SASS for a GPU that did not exist when you built. **SASS** is what actually runs and is tied to one architecture family. NVIDIA lists the SASS instruction set per architecture in the CUDA Binary Utilities docs but does not publish a full encoding reference, so `cuobjdump` output is what you learn from.

Everything that matters for performance (register allocation, instruction scheduling, whether `float4` loads became one `LDG.E.128`) happens in **ptxas**, after PTX. Looking only at PTX can mislead you: PTX has no spills, and ptxas decides them.

---

## Choosing the target architecture

Two flags control what ends up in the binary:

| Flag | Meaning |
|---|---|
| `-arch=compute_90 -code=sm_90` | Virtual arch for PTX (`compute_90`), real arch for SASS (`sm_90`) |
| `-gencode arch=compute_80,code=sm_80` | Repeat for each real arch you ship; one fat binary holds several |
| `-gencode arch=compute_90,code=compute_90` | Embed **PTX** so newer GPUs can JIT |
| `-arch=sm_90a` | Arch-specific features (Hopper's `wgmma`, TMA, `setmaxnreg`); **not forward-compatible** |

Rules that save hours:

- **Build for the GPU you run on.** If the binary has no SASS for your GPU and no PTX, you get `no kernel image is available for execution`. If it has only PTX, the first launch JIT-compiles (slow start, cache in `~/.nv/ComputeCache`).
- **`sm_90a` is a different target from `sm_90`.** Hopper-specific instructions (Mod 2, Lessons 3 and 4) only assemble with the `a` suffix, and the resulting SASS runs on Hopper only. Blackwell has its own (`sm_100a`) with the same caveat.
- **Ship a fat binary** with SASS for each architecture you deploy plus PTX for the newest, and test that the JIT fallback works.
- Compile time grows with each arch and with heavy templates (CUTLASS-style kernels can take minutes each); restrict `-gencode` in development.

---

## Registers, spills and `__launch_bounds__`

Each SM has a 64K-entry register file of 32-bit registers (65,536). A thread can use at most 255. ptxas picks a count per kernel by default, trying to run fast with no regard for occupancy.

See what it picked:

```bash
nvcc -O3 -arch=sm_90 -Xptxas -v kernel.cu
# ptxas info : Compiling entry function '_Z6matmulPKfS0_Pfi' for 'sm_90'
# ptxas info : Used 168 registers, 8192 bytes smem, 392 bytes cmem[0]
# ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
```

- **registers**: per thread. This is the number that feeds the occupancy cap.
- **smem**: static shared memory per block.
- **spill stores/loads**: registers that did not fit and were pushed to **local memory**, which is a per-thread slice of global memory (cached in L1/L2). Spills turn register-speed operands into memory-speed operands.

Two knobs limit registers:

```cpp
// Per kernel: "I will launch with at most 256 threads, and I want at least 2 blocks per SM"
__global__ void __launch_bounds__(256, 2) matmul(...) { ... }
```

`__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` lets ptxas compute a register cap: `65,536 / (256 × 2) = 128` registers per thread. It will spill if it must to stay under. The second argument is what makes it useful; without it you only promise a maximum block size.

```bash
nvcc -maxrregcount=128 ...     # global cap for every kernel in the file; blunt tool
```

Prefer `__launch_bounds__` (per kernel, tied to your intended launch) to `-maxrregcount` (everything).

**Register allocation granularity.** Hardware allocates registers to warps in chunks (typically 256 registers per warp, so a multiple of 8 per thread). A kernel using 129 registers is charged as 136. Use the CUDA occupancy API or `ncu` for the exact limit rather than dividing by hand near a boundary.

**The trade, in one sentence:** fewer registers → more resident warps (better latency hiding) but more risk of spills (worse per-thread speed). Neither extreme is right: Volkov's result (Module 1) is that high-ILP kernels with *few* warps and *many* registers often win. Measure both ends.

---

## Reading SASS

You do not need to write SASS. You need to read enough to answer "did the compiler do what I meant?"

```bash
cuobjdump -sass ./a.out | less        # SASS for the embedded arch
cuobjdump -ptx  ./a.out | less        # PTX
nvdisasm kernel.cubin                 # richer disassembly (control flow graph with -cfg)
nvcc -lineinfo ...                    # lets ncu map SASS back to your source lines
```

A short glossary for the instructions you will see most:

| SASS | Meaning |
|---|---|
| `LDG.E.128` | Global load, 128 bits (a `float4`). One instruction per thread instead of four |
| `LDG.E`, `STG.E` | 32-bit global load / store |
| `LDS`, `STS` | Shared memory load / store (`LDS.128` for vector) |
| `LDGSTS` | Async copy global → shared (the Ampere `cp.async`; Lesson 3) |
| `FFMA` | FP32 fused multiply-add; the ideal inner-loop instruction |
| `HMMA` / `HGMMA` | Tensor core MMA (Ampere warp-level / Hopper warpgroup-level; Lesson 4) |
| `STL`, `LDL` | **Store / load to local memory = a spill** (or a local array) |
| `BAR.SYNC` | `__syncthreads()` |
| `SHFL` | Warp shuffle |

What to look for:

1. **Vectorization.** You wrote `float4` loads and the SASS shows four `LDG.E`? Alignment was not provable; add `__restrict__` and alignment assumptions.
2. **Spills.** Any `STL` / `LDL` in the hot loop is a red flag. Check `-Xptxas -v` too.
3. **Inner loop density.** In a tiled GEMM inner loop, most instructions should be `FFMA` (or `HMMA`), not integer address math or `LDS`. The ratio of FFMA to everything else is your compute efficiency ceiling.
4. **Unrolling.** `#pragma unroll` on a loop with a compile-time bound removes branches and lets loads move ahead. If the loop did not unroll, the trip count was not a constant.

---

## Compute Sanitizer: be correct first

A fast wrong kernel is worse than a slow right one, and GPU races are silent and nondeterministic. Run the sanitizer before you tune.

```bash
compute-sanitizer --tool memcheck  ./app    # out-of-bounds / misaligned global & shared accesses
compute-sanitizer --tool racecheck ./app    # shared-memory data races
compute-sanitizer --tool initcheck ./app    # reads of uninitialized global memory
compute-sanitizer --tool synccheck ./app    # invalid __syncthreads() / warp sync usage
```

| Tool | Catches | Typical bug it found |
|---|---|---|
| memcheck | OOB, misaligned, `cudaFree` leaks | Missing `if (i < n)` guard; tile index off by one |
| racecheck | RAW/WAR/WAW hazards in **shared** memory | Missing `__syncthreads()` between load and compute phases |
| initcheck | Uninitialized device memory reads | `cudaMalloc` buffer used as an accumulator without a zero fill |
| synccheck | Barriers in divergent code, bad masks | `__syncthreads()` inside `if (tid < 64)` |

Notes:

- Run with small inputs. The tools slow a kernel 10 to 100×.
- racecheck sees shared-memory hazards only. Races on global memory need your own reference comparison.
- Always compare against a trusted reference (`torch.matmul`, a CPU loop) with a tolerance that accounts for reduction order (Lesson 5).
- Add `cudaGetLastError()` after every launch in debug builds, and `CUDA_LAUNCH_BLOCKING=1` to localize which launch failed.

---

## Worked example: a register-limited kernel

Your tiled GEMM block has 256 threads. The compile output says **168 registers/thread**, 24 KB shared memory per block. H100: 65,536 registers/SM, 64 warps/SM max, 228 KB shared memory per SM.

1. Registers per block: 256 × 168 = 43,008 → blocks by registers: `floor(65,536 / 43,008) = 1`.
2. Shared memory: 24 KB → 9 blocks. Threads: 2,048 / 256 = 8 blocks. So **registers bind**: 1 block/SM.
3. Resident warps: 256 / 32 = 8 of 64 → **12.5% occupancy**.

Now add `__launch_bounds__(256, 2)`: cap = 65,536 / 512 = 128 registers. Compile again:

```
Used 128 registers, ... 96 bytes spill stores, 96 bytes spill loads
```

- Occupancy: 2 blocks = 16 warps = **25%**.
- Cost: 96 bytes per thread of spill traffic (24 values). If those spills sit in the hot loop, every iteration pays an L1 round trip. If they sit outside it (the epilogue), it is nearly free.

How to decide: measure both in `ncu` (Module 3): achieved occupancy, `smsp__warps_issue_stalled_*`, and total time. If the 168-register version has few stalls waiting on memory, its 8 warps hide latency fine and 128 will only add spills. If it is stalled on memory dependency, 128 may win. **You cannot decide from the numbers alone**, which is the point of the module's Exercise 4.

---

## Common pitfalls

### 1. Optimizing before sanitizing

Tuning a kernel with a latent race gives numbers you cannot trust.

### 2. Reading PTX to find spills

PTX never spills. Use `-Xptxas -v` or SASS.

### 3. `-maxrregcount` on a whole library

It caps kernels that needed more registers and silently slows them down. Use `__launch_bounds__` on the kernel you mean.

### 4. Benchmarking a debug build

`-G` (device debug) disables optimizations and can be 10× slower; `-lineinfo` is the one to keep for profiling.

### 5. Wrong arch for the machine

`no kernel image is available`, or silent JIT on every start. Check `nvidia-smi` compute capability against your `-gencode`.

### 6. Assuming a launch bound is free

`__launch_bounds__(256, 4)` on a kernel that needs 200 registers forces a cap of 64 and a pile of spills. Compile and read the spill line.

---

## Practice problems

**P1.** A kernel uses 96 registers/thread with 128-thread blocks and no shared memory. On a 64K-register SM with a 2,048-thread limit and a 32-block limit, how many blocks fit and what limits them? What is occupancy?

**P2.** What cap does `__launch_bounds__(512, 3)` produce, ignoring granularity? Is it satisfiable if the kernel needs 100 registers without spilling?

**P3.** You see `LDL` and `STL` in the inner loop of a GEMM. Name two causes and two fixes.

**P4.** Which Compute Sanitizer tool finds a missing `__syncthreads()` between "load tile" and "compute from tile"? Which finds `if (i <= n)` instead of `<`?

**P5.** You build with `-arch=sm_90a` and deploy to an A100. What happens, and what flags would have avoided it?

---

### Answers

**A1.** Registers: 128 × 96 = 12,288 per block → `floor(65,536 / 12,288) = 5` blocks. Threads: 2,048 / 128 = 16. Block limit 32. So 5 blocks, bound by **registers**; 640 threads = 20 warps of 64 → **31.25%**. (After granularity, 96 is a multiple of 8, so no change.)

**A2.** `65,536 / (512 × 3) = 42.7` → about 40 registers per thread (rounded down to a multiple of 8). A kernel needing 100 registers must spill about 60 values per thread, or fewer than 3 blocks/SM will fit. Not satisfiable cheaply; the bound was a mistake.

**A3.** Causes: register pressure beyond the cap (large accumulator tile, tight `__launch_bounds__`/`-maxrregcount`); a dynamically indexed local array (indexed by a runtime variable, so it cannot live in registers). Fixes: shrink the per-thread tile or relax the register cap; make the index compile-time (unroll) or move the array to shared memory.

**A4.** racecheck finds the missing sync (a shared-memory hazard). memcheck finds the `<=` bug (an out-of-bounds write of element `n`).

**A5.** `sm_90a` SASS runs on Hopper only, so on an A100 you get `no kernel image is available for execution` (the embedded `compute_90a` PTX cannot be JIT-compiled for an older GPU either). Avoid it with a fat binary: `-gencode arch=compute_80,code=sm_80` for A100 and `-gencode arch=compute_90a,code=sm_90a` for Hopper, selecting the path at runtime.

---

## Deep dive: how it works (core logic)

### Register allocation is the compiler's real job
ptxas lowers PTX's unlimited virtual registers to physical ones with a graph-coloring-style allocator, scheduling instructions so loads issue early and dependent math comes later (so memory latency overlaps independent work inside one thread, **instruction-level parallelism**). More ILP needs more live values, which needs more registers. That is the tension `__launch_bounds__` arbitrates.

### Spills are not always bad
A spill in a cold path costs almost nothing, and L1 often absorbs it. Judge by *where* the `STL`/`LDL` are and by the profiler's local-memory traffic, not by the count in the compile log.

### Read the originals

- [NVCC Compiler Driver](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [CUDA Binary Utilities (cuobjdump, nvdisasm, SASS)](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/)
- [CUDA C++ Programming Guide · `__launch_bounds__`](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#launch-bounds)
- [Better Performance at Lower Occupancy (Volkov, GTC 2010)](https://www.nvidia.com/content/GTC-2010/pdfs/2238_GTC2010.pdf)
- [Understanding PTX](https://developer.nvidia.com/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the official docs for exact limits on your architecture.
