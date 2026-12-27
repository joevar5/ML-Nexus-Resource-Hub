# Module 003 Quiz: Performance profiling

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
nsys vs ncu — what's the right split of work?

A) They are synonyms; pick one
B) nsys for memory problems on one GPU; ncu for compute problems on many GPUs
C) nsys is the older deprecated tool
D) nsys for system-level timeline + workflow; ncu for per-kernel deep dive

**Answer**: D
**Explanation**: nsys = system-level timeline (workflow); ncu = single-kernel deep dive (tuning). Different layers; both needed.

---

### Question 2
NVTX ranges in your training code:

A) Annotate code regions so nsys shows them as named bands on the timeline
B) Replace nsys: they write their own trace file, which any browser can open
C) Only track memory allocations
D) Are required for the CUDA compiler

**Answer**: A
**Explanation**: NVTX is the marker API both nsys + ncu consume to label timeline ranges with human-meaningful names.

---

### Question 3
The roofline model classifies kernels into:

A) Fast vs slow
B) PyTorch ops vs raw CUDA
C) Latency-bound (many small launches) vs launch-bound (few large launches)
D) Memory-bound (under the slope) vs compute-bound (under the ceiling)

**Answer**: D
**Explanation**: Roofline plots arithmetic intensity (FLOPS/byte) vs achieved performance. Kernels sit under the bandwidth slope (memory-bound) or under the FLOPS ceiling (compute-bound).

---

### Question 4
If GPU Speed-of-Light shows both compute % and memory % below 30%, the diagnosis is usually:

A) The kernel is latency-bound — too few blocks/warps to fill the GPU, dependency stalls, or launch overhead
B) Add more memory to the GPU
C) The kernel is memory-bound — use a bigger batch, because larger batches always raise both percentages at once
D) Switch the workload to CPU

**Answer**: A
**Explanation**: Both axes low = latency-bound: too few blocks to fill the SMs, warps stalled on dependencies, or a kernel so short that launch overhead dominates. Warp stall reasons in ncu tell you which.

---

### Question 5
PyTorch memory snapshots can be uploaded to:

A) Console-only output; no visualization
B) PagerDuty for incident routing
C) The Apple App Store
D) pytorch.org/memory_viz for interactive exploration

**Answer**: D
**Explanation**: `torch.cuda.memory._dump_snapshot()` produces a binary that uploads to memory_viz for interactive memory-trace exploration.

---

### Question 6
Gradient checkpointing trades:

A) Some accuracy in the final model for a faster training step
B) Accuracy for speed
C) Nothing — it's a free optimization
D) ~30% more recompute time for ~50% less activation memory

**Answer**: D
**Explanation**: Activations dropped during forward, recomputed during backward. Halves activation memory at ~30% wall-clock cost.

---

### Question 7
AdamW8bit (from bitsandbytes) reduces:

A) Optimizer state memory by roughly 4× (fp32 → int8)
B) Wall-clock training time
C) Final model accuracy
D) Gradient magnitude

**Answer**: A
**Explanation**: 8-bit quantization of optimizer states (`m`, `v` for Adam) cuts the per-param optimizer overhead from 8 bytes (fp32 × 2) down to ~2.

---

### Question 8
FlashAttention's primary benefit:

A) Always slower but more numerically accurate
B) Required for GPT-style architectures
C) Replaces the softmax function
D) Memory: O(N²) → O(N) in sequence length; often faster too

**Answer**: D
**Explanation**: FlashAttention tiles attention computation so the N×N attention matrix never materializes in HBM. Memory drops to O(N) and the tiled compute is often faster too.

---

### Question 9
A kernel that's small but called thousands of times per second is bottlenecked by:

A) Per-launch overhead — batch the work or capture as a CUDA graph
B) Nothing; small kernels are always good
C) Memory bandwidth — small kernels always read from HBM and never the cache
D) Required by autograd machinery

**Answer**: A
**Explanation**: Each kernel launch costs ~5μs of overhead. For sub-100μs kernels, batching or CUDA Graphs is the only way to escape the overhead floor.

---

### Question 10
To benchmark GPU code accurately:

A) A single call is sufficient
B) Measure the wall-clock time from process start to end, then divide it by the number of calls
C) Trust the IDE / debugger timer
D) Warm up the kernel, use `torch.cuda.synchronize()` between runs, report the median

**Answer**: D
**Explanation**: Single-call timing measures cold-start (JIT compile, allocator warmup). Warmup + `torch.cuda.synchronize()` between calls + median over many runs is the correct protocol.

---
