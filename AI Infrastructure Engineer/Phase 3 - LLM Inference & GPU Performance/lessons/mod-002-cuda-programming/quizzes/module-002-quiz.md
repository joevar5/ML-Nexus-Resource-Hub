# Module 002 Quiz: CUDA programming

20 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
`-Xptxas -v` reports 168 registers per thread for your kernel, launched with 256-thread blocks on an H100 (65,536 registers per SM). How many blocks fit on one SM, and what is the occupancy (64 warps max)?

A) 1 block, 12.5%
B) 2 blocks, 25%
C) 4 blocks, 50%
D) 8 blocks, 100%

**Answer**: A
**Explanation**: 256 × 168 = 43,008 registers per block; `floor(65,536 / 43,008) = 1`. One block is 8 warps of 64 = 12.5%. Registers bind long before threads (8 blocks) or shared memory. `__launch_bounds__(256, 2)` would cap the kernel at 128 registers for 2 blocks, at the risk of spills. *Lesson 1.*

---

### Question 2
Coalesced global memory access means:

A) All threads of the warp read the same address, so the hardware sends one request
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
D) 1,000× lower latency (under one cycle), because it is part of the register file of each SM

**Answer**: C
**Explanation**: ~20–30 vs ~400–800 cycles. "1000× faster" is a myth; see Mod 1 Lecture 1.3.

---

### Question 4
A shared-memory bank conflict happens when:

A) Several threads of one warp access different addresses in the same bank at the same time
B) The block uses more than 48 KB of shared memory
C) Two blocks on different SMs read the same global address
D) All 32 threads of a warp read the same shared-memory word, so 31 of them have to wait their turn

**Answer**: A
**Explanation**: Same bank, *different* address, same warp → serialized. Same address is a broadcast, not a conflict (so d is wrong).

---

### Question 5
`__launch_bounds__(256, 2)` on a kernel, on an SM with 65,536 registers, tells ptxas to:

A) Launch exactly 2 blocks of 256 threads on every SM and keep the other blocks in a queue until both of those have finished
B) Limit the kernel to about 128 registers per thread so that 2 blocks of 256 threads can be resident, spilling if it must
C) Reserve 2 KB of shared memory per block
D) Force the grid to be a multiple of 256

**Answer**: B
**Explanation**: `65,536 / (256 × 2) = 128`. It constrains register allocation at compile time; it does not change the launch. The cost shows up as spill stores/loads in `-Xptxas -v` (and `STL`/`LDL` in SASS). *Lesson 1.*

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
D) Switching from row-major to column-major output, so each thread writes to one cache line only

**Answer**: B
**Explanation**: 2D blocktiling (8×8 per thread) reached 68.7%. More outputs per thread → more FLOPs per byte loaded.

---

### Question 9
PyTorch C++/CUDA extensions are usually built with:

A) `gcc` directly
B) `make` and a hand-written Makefile that calls `nvcc` first and then links against the PyTorch libraries
C) `torch.utils.cpp_extension` (`CUDAExtension` + setuptools, or `load`/`load_inline` for JIT)
D) `pip install cuda`

**Answer**: C
**Explanation**: `CUDAExtension` wraps nvcc + the host compiler; `load_inline` JIT-builds for quick experiments.

---

### Question 10
Why must a GPU benchmark call `torch.cuda.synchronize()` (or use CUDA events)?

A) Kernel launches are asynchronous; without it you time the launch (~µs), not the kernel
B) It empties the caches between runs, so each measurement starts from the same cold state and is comparable
C) It triggers JIT compilation
D) setuptools requires it

**Answer**: A
**Explanation**: The host returns right after queuing the launch. Time with CUDA events or sync before stopping the clock.

---

### Question 11
You need to know whether a kernel spills registers to local memory. Where do you look?

A) The PTX, because it is closest to your source
B) `-Xptxas -v` output and `STL`/`LDL` instructions in the SASS
C) `cudaGetLastError()` after the launch
D) `nvidia-smi` memory usage

**Answer**: B
**Explanation**: PTX has unlimited virtual registers, so it never spills; ptxas does register allocation and reports spill stores/loads. SASS `STL`/`LDL` in the hot loop confirm it. *Lesson 1.*

---

### Question 12
A tiled kernel gives wrong answers only some of the time. Which Compute Sanitizer tool is most likely to find a missing `__syncthreads()` between "load tile into shared memory" and "compute from it"?

A) memcheck
B) initcheck
C) racecheck
D) synccheck

**Answer**: C
**Explanation**: racecheck reports shared-memory hazards (read-after-write and others) between threads. memcheck finds out-of-bounds accesses, initcheck uninitialized reads, synccheck invalid barrier usage (such as a barrier in divergent code). *Lesson 1.*

---

### Question 13
`cudaOccupancyMaxPotentialBlockSize` gives you:

A) The guaranteed fastest block size for this kernel, measured by running it with several sizes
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
D) Leaves room for a copy of the first row, which `__syncthreads()` needs to work across blocks

**Answer**: C
**Explanation**: Row stride 33 words → lane *i* reading column 0 hits bank *i*.

---

### Question 15
Why is the first call to a CUDA op slower than later calls?

A) GPUs always run slower when cold, permanently
B) One-time costs: CUDA context creation, lazy module loading/JIT of PTX, library handle init (cuBLAS/cuDNN), caching-allocator growth
C) Network latency to the driver
D) The first call runs on the CPU while the driver copies the weights to the GPU, and the next calls find them there and skip that copy

**Answer**: B
**Explanation**: Warm up (several iterations) before timing. CUDA graphs are not involved unless you use them.

---

### Question 16
A `cp.async` main loop uses 4 stages (prefetch distance 3). Which `__pipeline_wait_prior(N)` argument guarantees the tile you are about to compute has landed?

A) 0
B) 1
C) 2
D) 3

**Answer**: C
**Explanation**: With `STAGES = 4` there are 3 groups outstanding at the top of an iteration (tiles `k .. k+2`). `wait_prior(STAGES - 2) = 2` waits until at most 2 remain, so tile `k`, the oldest, is complete. `wait_prior(3)` would not wait at all. You still need a `__syncthreads()` so other threads' copies are visible. *Lesson 3.*

---

### Question 17
What is the main difference between `cp.async` and Hopper's TMA?

A) TMA is slower but uses less power
B) With TMA, one thread issues a whole multi-dimensional tile copy from a tensor map, with hardware address generation, swizzle and out-of-bounds fill, and completion tracked on an `mbarrier`
C) TMA copies shared memory to registers
D) `cp.async` can send one tile to many SMs with multicast, while TMA copies one tile to one SM at a time, needs the CPU to calculate each address, and blocks the thread that started it until the copy is complete

**Answer**: B
**Explanation**: `cp.async` is per-thread (up to 16 bytes each), so every thread does address math and bookkeeping. TMA moves the whole tile from one instruction and frees registers and issue slots. TMA also supports multicast to a cluster. *Lesson 3.*

---

### Question 18
In a warp-specialized Hopper GEMM, why can the producer warp run with far fewer registers than the consumer warpgroups?

A) The producer only issues TMA copies and barrier operations; consumers hold the large accumulator tile in registers
B) The producer runs at a lower clock
C) Producers use shared memory instead of registers for everything
D) Hopper allocates registers by block priority

**Answer**: A
**Explanation**: Accumulators (e.g. 128+ FP32 values per thread) dominate the consumers' register use. `setmaxnreg` lets the kernel shrink the producer's allocation and grow the consumers'. *Lesson 3.*

---

### Question 19
Which statement about Hopper `wgmma` is correct?

A) It is a warp-level instruction issued by 32 threads, is synchronous, reads both operands from registers, and writes the result to shared memory at the end
B) It is issued by a warpgroup (128 threads), is asynchronous, reads operand B from shared memory via a descriptor, and accumulates in registers
C) It keeps accumulators in a separate tensor memory
D) It only supports FP32 inputs

**Answer**: B
**Explanation**: WGMMA is warpgroup-level and async (`commit_group` / `wait_group`). Separate tensor memory for accumulators is Blackwell (`tcgen05`). The accumulator registers must not be touched between issue and wait. *Lesson 4.*

---

### Question 20
A BF16 GEMM with `M = 16, N = K = 8192` (decode, batch 16) runs on an H100 (989 TFLOPS BF16, 3.35 TB/s). What binds its performance?

A) Tensor-core throughput; tune the MMA schedule
B) Memory bandwidth for streaming the 134 MB weight matrix; arithmetic intensity is about 16 FLOP/byte against a ridge near 295
C) Shared-memory bank conflicts
D) Kernel launch overhead only

**Answer**: B
**Explanation**: FLOPs `2·16·8192·8192 = 2.15 GFLOP` over ~134 MB of weights gives AI ≈ 16 FLOP/byte, far below the ridge. The floor is `134 MB / 3.35 TB/s = 40 µs`. Gains come from bytes (lower-precision weights), not from the tensor-core mainloop. *Lessons 4 and Module 1 Lecture 5.*

---

