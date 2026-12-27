# Module 006 Quiz: Distributed inference

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
Tensor parallelism is the right tool when:

A) The model doesn't fit on one GPU AND fast interconnect (NVLink) is available
B) The model fits comfortably on one GPU, but you want a second copy in case the first one fails
C) Single-GPU latency is the only concern
D) Storage I/O is the bottleneck

**Answer**: A
**Explanation**: TP requires high-bandwidth interconnect (NVLink) on every layer. Only worth the comm overhead when the model can't fit on one GPU.

---

### Question 2
Pipeline parallelism vs tensor parallelism:

A) Always faster than TP
B) Lower communication cost than TP, but pipeline bubbles add latency
C) Functionally identical
D) Higher communication cost than TP, because every layer exchanges its gradients

**Answer**: B
**Explanation**: PP saves activation-transfer bandwidth but creates "bubbles" at pipeline boundaries where some stages idle.

---

### Question 3
3D parallelism is:

A) Three independent TP groups
B) Three different model architectures stacked
C) Tensor-parallel within a node + pipeline-parallel across nodes + data-parallel across replicas
D) Random per-layer sharding

**Answer**: C
**Explanation**: 3D = TP (within node) + PP (across nodes) + DP (across replicas). Required for 100B+ models on multi-node clusters.

---

### Question 4
Configuring HPA on CPU utilization for GPU inference is:

A) The best default, because the CPU has to prepare every token that the GPU produces
B) Required by the Kubernetes spec
C) Mandatory for any GPU workload
D) Poor — CPU is rarely the bottleneck on GPU-saturated serving

**Answer**: D
**Explanation**: GPU jobs typically run at <10% CPU; CPU-based HPA never triggers. Use queue-based metrics instead.

---

### Question 5
The right autoscaling metric for a vLLM deployment is:

A) `vllm:num_requests_waiting` (queue depth) or generated tokens/s
B) CPU utilization
C) Memory use of the container, because the KV cache grows with each new request
D) Disk I/O latency

**Answer**: A
**Explanation**: `vllm:num_requests_waiting` is the canonical metric; tokens/s also works. Both reflect actual saturation.

---

### Question 6
Cold start time for a 70B LLM deployment is typically:

A) Sub-second
B) Minutes: node provisioning, image pull, weight download, 30–90 s weight load, then warmup
C) Several hours: the weights must be quantized again on each new node before the engine can load them
D) Not measurable in practice

**Answer**: B
**Explanation**: Node provisioning + image pull + weight download + weight load + warmup add up to several minutes on a cold node; local weight caches and warm pools cut it to under a minute.

---

### Question 7
Round-robin load balancing for LLM serving is:

A) The recommended best practice
B) Required by HTTP/2
C) Poor — request cost varies wildly with generation length
D) Identical to least-loaded routing

**Answer**: C
**Explanation**: RR distributes request *count* evenly. LLM requests vary 10-100× in cost. Least-loaded or token-aware routing is needed.

---

### Question 8
Prefix-aware routing helps most when:

A) Always; it's a universal optimization
B) Only for embedding workloads
C) Required by Kubernetes service mesh
D) Many requests share a system prompt — route to the replica with the cached prefix

**Answer**: D
**Explanation**: Routing a shared prefix to the replica that already holds it skips that prefill and cuts TTFT; pure hashing can overload one replica, so real routers also weigh load.

---

### Question 9
How should you size spare GPU capacity (headroom) above current load?

A) From scale-up time: enough to absorb the traffic growth that can arrive while a new replica starts
B) Always 200% above peak (run at one-third utilization)
C) Zero — run at peak to minimize cost
D) A fixed 10% of the current fleet, whatever the workload, because cloud providers can always add GPUs within a few seconds

**Answer**: A
**Explanation**: Headroom only has to cover the growth during one cold start. Faster starts (Lecture 02) mean less idle capacity to pay for.

---

### Question 10
When NOT to tensor-parallel a 7B model:

A) Always TP regardless of size
B) When it fits on one GPU; replicate to N pods instead of TP-sharding across N GPUs
C) Only on H100 hardware
D) Required for accuracy

**Answer**: B
**Explanation**: TP costs comm overhead. A 7B model that fits on one GPU should be replicated horizontally; you get redundancy + throughput without the comm tax.

---
