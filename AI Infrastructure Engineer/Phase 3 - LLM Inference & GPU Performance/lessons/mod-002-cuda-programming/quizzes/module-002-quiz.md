# Module 002 Quiz: CUDA programming

15 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
A sensible default block size for a simple elementwise kernel is:

A) 1,024, always
B) A prime number, to spread work evenly
C) A multiple of 32, usually 128 or 256
D) Exactly the number of SMs

**Answer**: C
**Explanation**: Whole warps, with room for several blocks per SM. 256 is the usual start; tune from there.

---

### Question 2
Coalesced global memory access means:

A) All threads read the same address
B) Consecutive threads in a warp access consecutive, aligned addresses
C) Every access goes through atomics
D) Reads go through texture memory

**Answer**: B
**Explanation**: A warp's 32 × 4-byte reads fall in one 128-byte span → 4 sectors, one request.

---

### Question 3
Compared with global memory (HBM), shared memory has roughly:

A) The same latency, but larger capacity
B) 2× lower latency
C) 20× lower latency (~20–30 vs ~400–800 cycles) and much higher aggregate bandwidth
D) 1,000× lower latency

**Answer**: C
**Explanation**: ~20–30 vs ~400–800 cycles. "1000× faster" is a myth; see Mod 1 Lecture 1.3.

---

### Question 4
A shared-memory bank conflict happens when:

A) Several threads of one warp access different addresses in the same bank at the same time
B) The block uses more than 48 KB of shared memory
C) Two blocks on different SMs read the same global address
D) All 32 threads read the same shared-memory word

**Answer**: A
**Explanation**: Same bank, *different* address, same warp → serialized. Same address is a broadcast, not a conflict (so d is wrong).

---

### Question 5
Warp divergence means:

A) Two warps of one block run on different SMs
B) A warp's 32 threads finish at different times because of cache misses
C) Blocks are scheduled out of order
D) Threads of one warp take different branches, so the warp runs each path in turn with the other lanes masked off

**Answer**: D
**Explanation**: Lanes are masked off per path; cost ≈ sum of both paths.

---

### Question 6
Which of these limit how many warps can be resident on one SM? (pick all)

A) Registers per thread
B) Shared memory per block
C) The maximum warps (threads) per SM
D) The maximum blocks per SM

**Answer**: A, B, C, D
**Explanation**: All four are occupancy caps; the smallest one binds (Mod 1 Lecture 1.4).

---

### Question 7
A shared-memory tiled matmul (one output per thread, no register tiling) typically reaches what share of cuBLAS FP32 throughput?

A) ~10–15%
B) ~95%
C) More than 100%
D) ~0.1%

**Answer**: A
**Explanation**: 12.8% in Boehm's SGEMM worklog (kernel 3). Each thread still does one FMA per two shared loads.

---

### Question 8
What raises a hand-written SGEMM from ~13% to ~70% of cuBLAS?

A) Increasing the block size to 1,024
B) Register tiling: each thread computes a small TM×TN patch of C from values held in registers
C) Removing `__syncthreads()`
D) Switching from row-major to column-major output

**Answer**: B
**Explanation**: 2D blocktiling (8×8 per thread) reached 68.7%. More outputs per thread → more FLOPs per byte loaded.

---

### Question 9
PyTorch C++/CUDA extensions are usually built with:

A) `gcc` directly
B) `make` and a hand-written Makefile only
C) `torch.utils.cpp_extension` (`CUDAExtension` + setuptools, or `load`/`load_inline` for JIT)
D) `pip install cuda`

**Answer**: C
**Explanation**: `CUDAExtension` wraps nvcc + the host compiler; `load_inline` JIT-builds for quick experiments.

---

### Question 10
Why must a GPU benchmark call `torch.cuda.synchronize()` (or use CUDA events)?

A) Kernel launches are asynchronous; without it you time the launch (~µs), not the kernel
B) It speeds the kernel up
C) It triggers JIT compilation
D) setuptools requires it

**Answer**: A
**Explanation**: The host returns right after queuing the launch. Time with CUDA events or sync before stopping the clock.

---

### Question 11
In `kernel<<<A, B>>>(...)`, `A` is:

A) Threads per block
B) Shared memory bytes
C) The grid: number of blocks
D) The stream

**Answer**: C
**Explanation**: Grid first, block second. Easy to flip when new.

---

### Question 12
`__shfl_down_sync(0xffffffff, v, 1)` lets a thread:

A) Read `v` from the lane one above it in the same warp, without shared memory
B) Atomically add `v` to global memory
C) Synchronize all blocks in the grid
D) Coalesce its next load

**Answer**: A
**Explanation**: Register-to-register exchange inside a warp; the building block of warp reductions.

---

### Question 13
`cudaOccupancyMaxPotentialBlockSize` gives you:

A) The guaranteed fastest block size
B) A block size that maximizes theoretical occupancy — a starting point to benchmark from
C) The number of SMs
D) The warp size

**Answer**: B
**Explanation**: It maximizes *theoretical occupancy*, which is not the same as speed (Volkov). Benchmark.

---

### Question 14
Declaring `__shared__ float tile[32][33]` instead of `[32][32]`:

A) Prevents register spills
B) Doubles shared-memory bandwidth for row reads
C) Shifts each row by one bank, so column reads by a warp hit 32 different banks
D) Is required for `__syncthreads()` to work

**Answer**: C
**Explanation**: Row stride 33 words → lane *i* reading column 0 hits bank *i*.

---

### Question 15
Why is the first call to a CUDA op slower than later calls?

A) GPUs always run slower when cold, permanently
B) One-time costs: CUDA context creation, lazy module loading/JIT of PTX, library handle init (cuBLAS/cuDNN), caching-allocator growth
C) Network latency to the driver
D) The first call runs on the CPU

**Answer**: B
**Explanation**: Warm up (several iterations) before timing. CUDA graphs are not involved unless you use them.

---
