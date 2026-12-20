# Lecture 02: Async Execution, Waves and Cross-Block Cooperation

## Learning Objectives

By the end of this lesson, you will be able to:

- Compute the number of waves a grid needs and the tail-effect efficiency loss
- Explain why a kernel launch returns before the kernel runs, and where the host really waits
- Build a stream and event dependency graph, and estimate the gain from copy/compute overlap
- Find the implicit synchronizations that quietly serialize an inference loop
- Choose between kernel boundaries, cooperative groups and Hopper thread block clusters for cross-block work

> Lesson 2 of 6. About 60 minutes. The code is meant to be *read*: this module is
> CPU-only. Your goal is to look at a launch or a stream program and predict the
> timeline it produces on the hardware.

## Assumed from Phase 2

You already know this, so it is not re-taught here ([Phase 2 · CUDA fundamentals](../../../../Phase%202%20-%20Advanced%20AI%20Infrastructure/lessons/mod-07-gpu-computing/02-cuda-programming-fundamentals.md)):

- A launch is `kernel<<<grid, block>>>`; the global index is `blockIdx.x * blockDim.x + threadIdx.x` with an `if (i < n)` guard.
- Block size is a multiple of 32. Threads in a block share shared memory and sync with `__syncthreads()`.
- Host and device memory are separate pools; `cudaMemcpy` moves data; pinned memory speeds transfers.

If any of that is shaky, go back first. This lesson starts where it ends.

## Table of Contents

1. [Waves and the tail effect](#waves-and-the-tail-effect)
2. [Launches are asynchronous](#launches-are-asynchronous)
3. [Streams, events and dependency graphs](#streams-events-and-dependency-graphs)
4. [Copy/compute overlap, with numbers](#copycompute-overlap-with-numbers)
5. [Implicit synchronization: the silent serializers](#implicit-synchronization-the-silent-serializers)
6. [Cooperating across blocks](#cooperating-across-blocks)
7. [Worked example: one decode step](#worked-example-one-decode-step)
8. [Common pitfalls](#common-pitfalls)
9. [Practice problems](#practice-problems)

---

## Waves and the tail effect

A grid is a pool of independent blocks. The block scheduler hands them to SMs as resources free up. If each SM can hold `b` blocks at once (set by registers, shared memory, threads and the block limit; Lecture 4), the chip holds `SMs × b` blocks, called one **wave**.

```
waves        = ceil(grid_blocks / (SMs × b))
efficiency   = grid_blocks / (waves × SMs × b)
```

The last wave is usually partial. When blocks have equal runtime, the SMs without a block in that wave sit idle. This is the **tail effect**.

Take an H100 SXM5 (132 SMs) and a kernel where one block fills an SM (`b = 1`, for example a large-tile GEMM kernel using ~200 KB of shared memory):

| Grid blocks | Waves | Efficiency |
|---|---|---|
| 132 | 1 | 100% |
| 133 | 2 | 133 / 264 = **50.4%** |
| 264 | 2 | 100% |
| 200 | 2 | 200 / 264 = 75.8% |

One extra block costs you half the chip. This is why a GEMM with a 128×128 tile on a 1,792 × 1,792 output (14 × 14 = 196 tiles) runs at 196 / 264 = 74% of what the same GEMM would at 264 tiles, and why a tiny change in batch size can move latency in a step, not a smooth line.

Fixes, in the order you meet them in real libraries:

1. **Choose tile sizes so tiles ≈ a multiple of the SM count.** Libraries search tile shapes for exactly this.
2. **Split-K:** split the reduction dimension so one output tile is computed by several blocks, then reduce. More blocks, smaller tail, an extra reduction pass.
3. **Stream-K / persistent kernels:** launch exactly `SMs × b` blocks that loop over work items, so no block is left over at the end. CUTLASS and cuBLAS use this on Hopper.
4. **Overlap the tail with the next kernel** by putting independent work in another stream (below).

Waves also explain a trap in benchmarks: a kernel that is "fast" at one problem size can be much slower at a size with one extra tile. Always sweep sizes.

---

## Launches are asynchronous

`kernel<<<...>>>(...)` returns as soon as the launch is **enqueued**. The CPU does not wait for the GPU. Three consequences:

1. **Errors show up late.** A bad index in kernel 3 may be reported by the call to kernel 7, or the next `cudaMemcpy`. Check `cudaGetLastError()` after launches and synchronize while debugging (`CUDA_LAUNCH_BLOCKING=1` makes every launch synchronous).
2. **Timing with a CPU clock measures the enqueue, not the kernel.** Use CUDA events or synchronize before you stop the clock.
3. **The CPU can run ahead.** While the GPU works on kernel 1, the CPU is already enqueuing kernels 2 to 100. As long as the queue is never empty, the GPU stays busy.

That last point is the whole game for small kernels. Each launch costs the CPU a few microseconds (framework + driver, typically 2 to 10 µs from PyTorch; measure on your stack). A kernel shorter than the launch cost makes the GPU wait for the CPU:

```
GPU busy fraction ≈ kernel_time / max(kernel_time, launch_cost)
```

An LLM decode step on a 70B model launches on the order of a thousand small kernels per token. At a 5 µs launch cost that is ~5 ms of CPU work per token; if the GPU work is faster than that, you are **CPU-bound** and a faster GPU buys nothing. The fixes are CUDA graphs (record the launch sequence once, replay it with one launch; Mod 8) and kernel fusion (Mod 4). Both exist because of this section.

---

## Streams, events and dependency graphs

A **stream** is an in-order queue. Work in one stream runs in order; work in different streams *may* run concurrently, and the hardware decides.

An **event** is a marker in a stream. It gives you two things: a GPU-side timestamp, and a way to make one stream wait for another **without blocking the CPU**.

```cpp
cudaStream_t copy_s, comp_s;
cudaStreamCreateWithFlags(&copy_s, cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&comp_s, cudaStreamNonBlocking);
cudaEvent_t copied;
cudaEventCreateWithFlags(&copied, cudaEventDisableTiming);

cudaMemcpyAsync(x_d, x_h, bytes, cudaMemcpyHostToDevice, copy_s);   // x_h must be pinned
cudaEventRecord(copied, copy_s);              // marker after the copy
cudaStreamWaitEvent(comp_s, copied, 0);       // comp_s waits on the GPU, CPU keeps going
kernel<<<G, B, 0, comp_s>>>(x_d, y_d, n);
```

This builds a small dependency graph: `copy → kernel`. The CPU enqueued everything in microseconds and moved on.

Things that decide whether two streams really overlap:

- **Hardware resources.** Two kernels overlap only if the first leaves SMs free. A kernel that fills all SMs for its whole run leaves nothing for a second one. Overlap helps most when one side is a **copy** (DMA copy engines, not SMs) or a **small kernel** that cannot fill the chip.
- **Priorities.** `cudaStreamCreateWithPriority` lets a latency-critical stream's blocks be scheduled first when SMs free up. It does not preempt running blocks.
- **The default stream.** The legacy default stream (stream 0) synchronizes with every other blocking stream. Create non-blocking streams or compile with per-thread default streams (`--default-stream per-thread`). PyTorch uses its own non-default streams, so mixing raw stream 0 code with PyTorch can serialize it.
- **Pinned memory.** `cudaMemcpyAsync` from pageable memory silently becomes synchronous for the staging step. Overlap needs pinned host memory.

---

## Copy/compute overlap, with numbers

Split a job into `N` chunks. Each chunk needs a host-to-device copy taking `c` and a kernel taking `k`. In one stream everything serializes. With double buffering over two streams, chunk `i+1` copies while chunk `i` computes.

```
serial      = N × (c + k)
overlapped  = c + (N − 1) × max(c, k) + k
```

Example: `N = 8`, `c = 4 ms`, `k = 3 ms`.

- Serial: 8 × 7 = **56 ms**
- Overlapped: 4 + 7 × 4 + 3 = **35 ms** (1.6× faster)

The overlapped time is limited by the slower side, `max(c, k)`. If `c = 4` and `k = 3`, you are **copy-bound**: making the kernel 2× faster saves nothing. If the copy path is PCIe Gen4 x16 (about 25 GB/s in practice, 32 GB/s peak), a 100 MB chunk takes ~4 ms, which matches `c` above. The fix for a copy-bound pipeline is fewer bytes (keep data on the device, compress, or use a faster link), not a faster kernel.

Check yourself against the roofline mindset from Lecture 5: this is the same question, applied to a pipeline. What is the slowest stage, and is it the one you are optimizing?

---

## Implicit synchronization: the silent serializers

You can write a perfectly overlapped design and lose it to an innocent call. Calls that make the CPU wait for the GPU, or the GPU wait for the CPU:

| Call | What happens |
|---|---|
| `cudaDeviceSynchronize()` | CPU waits for all streams |
| `cudaMemcpy` (not `Async`) | Waits and blocks the legacy stream |
| `cudaMalloc`, `cudaFree` | `cudaFree` synchronizes the device; `cudaMalloc` can too |
| `cudaMemcpyAsync` from pageable memory | Staging step is synchronous |
| PyTorch `.item()`, `.cpu()`, `.tolist()`, `print(tensor)` | CPU blocks until the value exists |
| PyTorch `if tensor_condition:` | Calls `.item()` under the hood |
| A kernel launch that needs new CUDA context state or lazy module load | One-time stall on first use |

In an inference loop the usual offender is a **per-token `.item()`** (checking for the end-of-sequence token on the CPU). Every token the CPU waits for the whole GPU queue to drain, the queue is empty, and the next token's launches start from zero. The fix is to keep the stop check on the GPU, or to check every N tokens.

A second, subtler issue: PyTorch's **caching allocator** reuses freed memory by stream. If you free a tensor on stream A while stream B is still reading it, the allocator can hand the memory to the next allocation on A and corrupt B's read. Tell it with `tensor.record_stream(B)`, or make A wait on an event from B first. This is the number-one source of "works on one stream, random garbage with two".

---

## Cooperating across blocks

Inside a kernel, blocks are independent: there is no safe general way for block A to wait on block B (a block that spins waiting for one that was never scheduled deadlocks). That restriction is why the model scales. Real kernels still need cross-block cooperation, so there is a ladder:

### 1. Kernel boundary (default)

End the kernel. The boundary is a full grid barrier. Cost: a launch gap and flushing results through global memory/L2. Right choice for most multi-phase algorithms.

### 2. Cooperative groups

`cooperative_groups` gives named groups with explicit sync scopes:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void k(...) {
    cg::thread_block blk = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(blk);      // 32-thread tile
    float v = ...;
    for (int off = 16; off > 0; off >>= 1) v += warp.shfl_down(v, off);   // warp reduce
    blk.sync();                                     // same as __syncthreads()

    cg::grid_group grid = cg::this_grid();
    grid.sync();                                    // barrier across ALL blocks
}
```

`grid.sync()` has a hard condition: **every block must be resident at once**, otherwise the blocks that have not started never reach the barrier. So you must launch with `cudaLaunchCooperativeKernel` and keep `grid_blocks ≤ SMs × blocks_per_SM`. On an H100 with `b = 2` that caps you at 264 blocks. The launch fails if you ask for more. Use it for iterative solvers or persistent kernels where relaunching costs more than the barrier; do not use it as a general tool.

### 3. Thread block clusters (Hopper, sm_90+)

A **cluster** is a small group of blocks (up to 8 portable, 16 with an opt-in on H100) that the hardware schedules together onto one **GPC** (a group of SMs that share a fast local network). Blocks in a cluster can:

- **Barrier** with `cluster.sync()`.
- **Read and write each other's shared memory**, called **distributed shared memory (DSMEM)**.
- Share a **multicast** load: one TMA load can deliver the same tile to several blocks' shared memory (Module 2, lesson 3).

```cpp
__global__ void __cluster_dims__(2, 1, 1) k(...) {   // 2 blocks per cluster
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    extern __shared__ float smem[];
    float* peer = cluster.map_shared_rank(smem, cluster.block_rank() ^ 1);  // neighbour's smem
    ...
    cluster.sync();                                   // everyone's writes now visible
}
```

DSMEM access is slower than local shared memory but much faster than going through L2 or HBM, and it does not use global memory bandwidth. It is why a histogram or a split reduction that used to need atomics in global memory can stay on chip, and why GEMM kernels on Hopper pair blocks to share loaded tiles.

| Mechanism | Scope | Cost | Constraint |
|---|---|---|---|
| `__syncthreads()` | one block | tens of cycles | all threads must arrive |
| `cluster.sync()` | ≤ 8 to 16 blocks | higher than a block barrier | sm_90+, launched as a cluster |
| `grid.sync()` | whole grid | microseconds | all blocks resident, cooperative launch |
| Kernel boundary | whole grid | launch gap + L2/HBM round trip | none |

---

## Worked example: one decode step

A single-token decode step for a transformer on an H100: 80 layers, about 12 kernels per layer, ~960 launches, each GPU kernel averaging 6 µs.

1. **GPU time:** 960 × 6 µs = 5.8 ms.
2. **CPU launch time** at 5 µs per launch from Python: 960 × 5 µs = 4.8 ms. This runs *ahead of* the GPU, so as long as it is below GPU time the GPU never starves. Here it is close: any extra Python work (sampling logic, a `.item()`) tips the step into CPU-bound.
3. **With a per-token `.item()`:** the CPU blocks until the GPU finishes (5.8 ms), then spends 4.8 ms refilling the queue while the GPU idles: ~10.6 ms per token instead of ~5.8 ms. Throughput drops 45% from one innocent call.
4. **With a CUDA graph:** the 960 launches become one launch of a few tens of µs. CPU cost nearly disappears; the step is GPU-bound at ~5.8 ms, and you can add the sampling check on the GPU.
5. **Tail effect inside the step:** decode kernels with small batch often launch fewer blocks than 132. A kernel with 60 blocks uses 45% of the SMs for its whole duration. This is why small-batch decode leaves compute idle even when it is "busy", and why batching and fusion help twice.

---

## Common pitfalls

### 1. Timing a launch

```cpp
auto t0 = now(); kernel<<<G,B>>>(...); auto t1 = now();   // measures enqueue, ~5 µs
```
Use events, or synchronize before reading the clock, and warm up first.

### 2. Overlap that is not there

Two streams, pageable host memory, and a kernel that fills all SMs: the timeline shows serial execution. Check with Nsight Systems before believing the design.

### 3. A rogue `cudaMalloc` in the loop

It can stall the whole device. Allocate once, reuse.

### 4. `grid.sync()` with an oversized grid

Deadlock or launch failure. Size the grid from `cudaOccupancyMaxActiveBlocksPerMultiprocessor × SMs`.

### 5. Assuming events measure the CPU

`cudaEventElapsedTime` measures GPU timeline between two markers, in ms with ~0.5 µs resolution. It does not include CPU launch gaps if the queue was empty.

### 6. Cross-stream use after free

Fixed with `record_stream` or an event wait. If it only fails under load, suspect this.

---

## Practice problems

**P1.** A kernel uses one block per SM. On an H100 (132 SMs), a grid has 400 blocks. How many waves, and what is the efficiency? What grid size nearby gives 100%?

**P2.** `N = 10` chunks, copy `c = 2 ms`, kernel `k = 5 ms`. Serial time? Overlapped time? Which side should you optimize, and by how much does a 2× faster kernel help?

**P3.** Decode step: 600 launches, 7 µs of CPU cost each, GPU work 3.0 ms total. Is it CPU- or GPU-bound? What does a per-token `.item()` do to the token rate?

**P4.** Why can `grid.sync()` deadlock with a grid of 1,000 blocks on a GPU that holds 264 at once?

**P5.** Two streams are used, yet Nsight Systems shows the copy and the kernel back to back. Name three causes you would check.

---

### Answers

**A1.** `ceil(400/132) = 4` waves; efficiency `400 / (4 × 132) = 400/528 = 75.8%`. A grid of 396 (= 3 × 132) gives 3 full waves; 528 gives 4 full waves.

**A2.** Serial: 10 × 7 = 70 ms. Overlapped: 2 + 9 × 5 + 5 = 52 ms. The kernel is the slower side (`k > c`), so optimize it. A 2× faster kernel (`k = 2.5`) gives `2 + 9 × 2.5 + 2.5 = 27 ms`. The kernel is still the slower side (`2.5 > 2`), so you are 2.5 ms per chunk away from the copy floor of 2 ms; past that point only a faster copy helps.

**A3.** CPU launch cost: 600 × 7 µs = 4.2 ms > 3.0 ms GPU time, so **CPU-bound** at 4.2 ms per token. With a per-token `.item()` the CPU waits for the GPU, then refills: ≈ 3.0 + 4.2 = 7.2 ms, instead of 4.2 ms. Token rate drops from ~238 to ~139 per second (−42%). A CUDA graph removes most of the 4.2 ms.

**A4.** `grid.sync()` needs every block to reach the barrier. With 1,000 blocks and room for 264, the first 264 run, wait at the barrier, and never free their SMs, so the other 736 can never start. Deadlock. (Cooperative launch refuses the grid instead.)

**A5.** (1) Host memory is pageable, so the copy is staged and serialized. (2) The kernel fills all SMs, or an earlier kernel does, leaving nothing to overlap with (copies do not need SMs, so check the copy's direction and engine too). (3) An implicit sync or the legacy default stream sits between them (`cudaMalloc`, a blocking stream, `.item()`). Also check that both streams are non-blocking and that an event does not force the order.

---

## Deep dive: how it works (core logic)

### Where the time goes in one launch
`cudaLaunchKernel` validates arguments, writes a launch descriptor into a **pushbuffer** the GPU reads, and rings a doorbell. The GPU front end (the "grid management unit") queues grids per stream and hands blocks to SMs. Independent streams map to hardware queues (limited; `CUDA_DEVICE_MAX_CONNECTIONS`, default 8, sets how many connections the driver uses, and more streams than connections can falsely serialize).

### Why streams alone do not make things faster
Concurrency needs spare resources. Measure with Nsight Systems: look for gaps between kernels (CPU-bound), kernels that never overlap (resource-bound or a hidden sync), and copies on the timeline running alone (pageable memory).

### Read the originals

- [CUDA C++ Programming Guide · Asynchronous concurrent execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)
- [CUDA C++ Programming Guide · Thread block clusters](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters)
- [CUDA C++ Programming Guide · Cooperative groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)
- [PyTorch CUDA semantics: streams and the caching allocator](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA Hopper architecture in-depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the official docs for exact limits (cluster sizes, queue counts) on your architecture.

*End of Lecture 1.2. Next: Lecture 1.3 — CUDA Memory Hierarchy.*
