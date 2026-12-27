# Module 008 Quiz: Advanced topics

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
CUDA Graphs primarily eliminate:

A) GPU memory pressure, by freeing the inputs of each kernel as soon as it has started
B) GPU thermal throttling
C) Per-kernel-launch overhead by capturing an op sequence + replaying it
D) Inter-kernel synchronization

**Answer**: C
**Explanation**: CUDA Graphs capture an op sequence and replay it as a single launch, amortizing per-kernel overhead. Big win for short-kernel workloads.

---

### Question 2
CUDA streams enable:

A) Overlapping independent operations (e.g., compute on one stream while copying on another)
B) Lower memory use, because two kernels on different streams share the same buffers automatically
C) A requirement for any GPU code (they aren't)
D) Higher numeric precision

**Answer**: A
**Explanation**: Independent ops on separate streams execute concurrently — overlap compute with H2D/D2H transfers to hide them.

---

### Question 3
NVLink vs PCIe (for GPU-to-GPU communication):

A) Roughly the same speed
B) PCIe is the faster option since Gen5, and NVLink is only needed to connect GPUs in different servers
C) NVLink is a software-only abstraction
D) NVLink is ~10× faster than PCIe; effectively required for in-node tensor parallelism

**Answer**: D
**Explanation**: NVLink 4 ≈ 900 GB/s per GPU (450 each way); PCIe Gen5 x16 ≈ 64 GB/s each way, Gen4 ≈ 32. TP across PCIe is rarely worth it.

---

### Question 4
InfiniBand's role in distributed ML training:

A) A storage-only protocol
B) Inter-node fabric with RDMA + low latency for multi-node collectives
C) A replacement for NVLink within a node
D) Required even for single-GPU training

**Answer**: B
**Explanation**: InfiniBand is the standard inter-node fabric for HPC and ML training clusters — RDMA + low latency.

---

### Question 5
GPUDirect RDMA is:

A) A replacement for NCCL that runs all-reduce on the network card
B) Requires local SSDs
C) Remote GPU memory access without involving the CPU on either side
D) Identical to PCIe peer access

**Answer**: C
**Explanation**: GPUDirect RDMA moves data directly between GPU memories across nodes without staging via CPU memory.

---

### Question 6
MIG (Multi-Instance GPU) partitioning:

A) Splits one A100/H100 into hardware-isolated independent GPU instances
B) A multi-GPU NCCL configuration
C) Shares one GPU between processes in software, by giving each a time slice
D) Always degrades performance vs full GPU

**Answer**: A
**Explanation**: MIG provides true hardware isolation — different MIG instances can run different workloads with no contention for compute, memory bandwidth, or cache.

---

### Question 7
FP8 training on H100 with Transformer Engine typically yields (vs BF16):

A) Same speed as bf16
B) Always significant accuracy loss
C) 30-50% training speedup with minimal accuracy loss
D) Is required for any inference workload

**Answer**: C
**Explanation**: FP8 with Transformer Engine routinely shows 30-50% speedup with sub-1pp accuracy delta on transformer benchmarks.

---

### Question 8
The dynamic range issue with FP8:

A) Same range as fp16
B) Not a real concern, because FP8 covers the same range as FP16 and only loses a little precision in the last digits
C) Wider range than bf16
D) Narrow range and few mantissa bits — scaling factors (per tensor, per row or per block) are required

**Answer**: D
**Explanation**: E4M3 has 3 mantissa bits and a max of 448; E5M2 has 2 bits and max 57,344. Values must be scaled into range — TE, vLLM and llm-compressor manage the scales.

---

### Question 9
CUDA Graph capture is bounded by:

A) GPU hardware model
B) Input shape — new shapes require recapture
C) NVIDIA driver version
D) Container runtime version

**Answer**: B
**Explanation**: Captured graphs are shape-specific; dynamic-shape workloads need either recapture per shape or fallback to eager mode.

---

### Question 10
The right first diagnostic for "slow distributed training":

A) Replace the model architecture
B) Add more GPUs and check whether throughput grows, which shows that the network is fine
C) Switch frameworks
D) Run nccl-tests (all-reduce benchmark) — rules out interconnect-fabric issues

**Answer**: D
**Explanation**: nccl-tests immediately answers "is the fabric slow?" — rule out hardware/interconnect before debugging model code.

---
