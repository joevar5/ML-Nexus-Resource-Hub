# Module 001 Quiz: GPU fundamentals

12 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

## Section A: SIMT and warp execution (LO 1)

### Question 1
A CUDA programmer writes a kernel that branches based on `threadIdx.x % 2`. Inside a single warp, what happens at the branch?

A) The 32 threads divide into two warps of 16; each takes one branch.
B) The warp executes both sides serially with predication; half the threads idle on each side.
C) The warp scheduler picks the more-common branch and discards the other 16 threads' work.
D) The compiler statically rewrites the branch into an `else`-free form; there is no runtime cost.

**Answer**: B
**Explanation**: Predicated execution. The warp executes both sides of the branch serially; threads on the inactive side sit idle. *Lesson 1.4.*

---

### Question 2
Why is the warp size of 32 a particularly important number?

A) It equals the number of CUDA cores per SM on every NVIDIA GPU since Fermi, so one warp always fills the whole SM and no other warp can run in that cycle.
B) It is the unit of scheduling on the GPU; one instruction is issued per warp per cycle, and warp-level primitives operate on exactly 32 lanes.
C) It is the L1 cache line size in 32-bit words.
D) It is the maximum number of threads per block.

**Answer**: B
**Explanation**: Warp size 32 is the unit of scheduling. One instruction is issued per warp per cycle (per SM sub-partition), and warp-level primitives (shuffles, votes) operate on exactly 32 lanes. (a) is wrong: SMs typically have 64 or 128 FP32 cores. *Lesson 1.1.*

---

## Section B: Performance metrics (LOs 2, 4)

### Question 3
Compute the peak FP32 throughput of an NVIDIA A100 SXM4 80GB (108 SMs, 64 FP32 CUDA cores per SM, boost ≈ 1.41 GHz).

A) 4.9 TFLOPS
B) 9.7 TFLOPS
C) 19.5 TFLOPS
D) 39.0 TFLOPS

**Answer**: C
**Explanation**: 108 × 64 × 1.41 × 2 / 1000 ≈ 19.49 TFLOPS. *Lesson 1.6, Exercise 2.*

---

### Question 4
A kernel achieves an arithmetic intensity of 0.5 FLOP/byte on an A100. Is it memory-bound or compute-bound? (A100 ridge point ≈ 9.6 FLOP/byte.)

A) Compute-bound — the FLOPS ceiling will be hit before the bandwidth ceiling.
B) Memory-bound — the bandwidth ceiling will be hit first, so adding more FLOP throughput cannot help.
C) Neither — at 0.5 FLOP/byte the kernel is in the "balanced" region.
D) Cannot be determined without knowing the kernel's launch configuration, its block size and its measured occupancy.

**Answer**: B
**Explanation**: 0.5 FLOP/byte is far below the ~9.6 FLOP/byte ridge point. The kernel is memory-bound; FLOP-side optimization cannot help until the bytes-moved-per-FLOP is reduced or the data is moved faster. *Lesson 1.5.*

---

### Question 5
What is the arithmetic intensity of an FP32 vector add (`c[i] = a[i] + b[i]`)?

A) 0.083 FLOP/byte
B) 0.5 FLOP/byte
C) 1.0 FLOP/byte
D) 8.0 FLOP/byte

**Answer**: A
**Explanation**: 1 FLOP per element / 12 bytes per element (read 4 + read 4 + write 4 in FP32) = 0.083 FLOP/byte. *Lesson 1.5, Exercise 4.*

---

### Question 6
A kernel running on an A100 hits 80% of peak HBM bandwidth (≈ 1631 GB/s) at an arithmetic intensity of 0.25 FLOP/byte. What is its achieved throughput?

A) ≈ 410 GFLOPS (memory-bound)
B) ≈ 19.5 TFLOPS (compute-bound at peak)
C) ≈ 4.0 TFLOPS
D) Cannot be computed without occupancy data.

**Answer**: A
**Explanation**: Throughput = 1631 GB/s × 0.25 FLOP/byte = 408 GFLOPS. The kernel is memory-bound, so multiplying achieved bandwidth by arithmetic intensity gives the achieved FLOP throughput. *Lesson 1.5.*

---

## Section C: Memory hierarchy (LO 6)

### Question 7
Which order runs from lowest to highest latency?

A) Registers → L1/shared memory → L2 cache → global HBM → PCIe host memory
B) Registers → L2 cache → L1/shared memory → global HBM → PCIe host memory
C) L1/shared memory → registers → L2 cache → PCIe host memory → global HBM
D) Registers → L1/shared memory → global HBM → L2 cache → PCIe host memory

**Answer**: A
**Explanation**: Registers ~1 cycle, L1/shared ~20–30, L2 ~200, HBM ~500, PCIe host memory thousands of cycles plus the transfer. *Lesson 1.3.*

---

### Question 8
A warp issues a load where the 32 threads access 32 contiguous 4-byte words starting at an aligned 128-byte boundary. What does the hardware send to memory?

A) One coalesced 128-byte request, served as four 32-byte sectors.
B) Four requests, each one to a different 128-byte cache line.
C) Eight requests of 16 bytes, one for every four threads.
D) Thirty-two requests of 4 bytes, one for every thread.

**Answer**: A
**Explanation**: 32 contiguous, aligned 4-byte words fill exactly one 128-byte line. NVIDIA's guides also describe this as "four coalesced 32-byte transactions": same bytes, counted per sector. *Lesson 1.3.*

---

### Question 9
Which of these scenarios most likely benefits from using *shared memory* instead of going to global memory each access?

A) A vector-add kernel where each thread reads two inputs and writes one output, with no reuse.
B) A matrix multiply where threads in a block repeatedly read the same row of A and column of B.
C) A pointer-chasing kernel where each thread follows its own data-dependent path through a large linked list.
D) A reduction kernel that processes 1 GB of input once and writes out a single scalar.

**Answer**: B
**Explanation**: Matrix multiply: threads in a block repeatedly use the same row of A and column of B, so loading them once into shared memory and reusing pays for itself many times over. (a) has no reuse (shared memory does not help); (c) is data-dependent (cannot pre-stage); (d) is one-pass streaming (also no reuse). *Lesson 1.3.*

---

## Section D: Occupancy (LO 5)

### Question 10
A kernel uses 128 threads per block and 80 registers per thread. On an Ampere SM (65,536 32-bit registers, max 64 warps), how many concurrent blocks can fit on one SM (register-limit only)?

A) 1
B) 4
C) 6
D) 16

**Answer**: C
**Explanation**: Register cap = floor(65536 / (128 × 80)) = floor(65536 / 10240) = 6 blocks per SM if registers are the only constraint. (The other caps — block-count = 32, warp-cap = 64/4 = 16 — are looser here, so registers do bind in this configuration.) *Lesson 1.4, Exercise 3.*

---

### Question 11
Which statement is most accurate?

A) Maximizing occupancy is always the goal; a kernel at 100% occupancy will outperform the same kernel at 50% occupancy.
B) Occupancy is a tool for hiding latency. A low-occupancy kernel with high instruction-level parallelism can outperform a high-occupancy kernel.
C) Occupancy is a function of the launch configuration only and does not depend on per-thread register usage.
D) Occupancy is irrelevant once tensor cores are used.

**Answer**: B
**Explanation**: High occupancy is one tool for hiding latency, not a target in itself. Volkov 2010 ("Better Performance at Lower Occupancy") is the canonical counterexample. *Lesson 1.4.*

---

## Section E: Putting it together (LO 4)

### Question 12
You are handed a kernel that, after profiling, shows 92% of peak HBM bandwidth and 8% of peak FP32 throughput. Which of these is the *next* optimization to try?

A) Increase the block size and the number of blocks to raise occupancy, because more resident warps can hide the memory latency that keeps the FP32 units idle.
B) Reduce per-thread register usage to fit more warps per SM.
C) Find a way to reduce bytes moved per FLOP (e.g., fuse with a neighboring kernel, use shared memory tiling, switch to a lower precision).
D) Inline more arithmetic to bring FP32 utilization closer to peak.

**Answer**: C
**Explanation**: At 92% of peak HBM, the kernel is firmly memory-bound. Adding more arithmetic, increasing occupancy, or reducing registers cannot help — the bottleneck is bytes, not FLOPS. Reducing bytes moved per FLOP (operator fusion, shared-memory tiling, lower precision) is the only path to higher throughput. *Lesson 1.5.*

---
