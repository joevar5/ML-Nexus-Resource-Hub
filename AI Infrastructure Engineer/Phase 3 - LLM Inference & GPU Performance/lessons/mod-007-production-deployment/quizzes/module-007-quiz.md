# Module 007 Quiz: Production deployment

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
The best serving framework for an autoregressive LLM:

A) An LLM engine such as vLLM, SGLang or TensorRT-LLM — continuous batching + paged KV cache
B) TorchServe — model-based serving for PyTorch
C) FastAPI alone (with a generation loop)
D) TensorFlow Serving

**Answer**: A
**Explanation**: LLM engines bake in continuous batching + paged KV. Generic servers would need months of custom work to match.

---

### Question 2
The best serving framework for an embedding model (high-QPS request/response):

A) vLLM
B) Triton Inference Server or TorchServe
C) A bash curl wrapper
D) Argo Workflows

**Answer**: B
**Explanation**: Triton + TorchServe are tuned for stateless request/response with dynamic batching. vLLM's KV-cache machinery is wasted on embedding workloads.

---

### Question 3
Canary deployment fits best for:

A) Trivial bugfixes with no metric impact
B) Schema-breaking changes (blue-green is better)
C) Cron jobs
D) Risky model changes with measurable success metrics that gate the rollout

**Answer**: D
**Explanation**: Canary's value is gating on real metrics. Trivial bugfixes don't need it; schema-breaking changes need blue-green's atomic flip.

---

### Question 4
Shadow deployment serves:

A) 100% real traffic to the new version
B) 50/50 split between old + new
C) Internal users only
D) 0% real traffic; mirror traffic to the candidate; ignore its responses

**Answer**: D
**Explanation**: Shadow's defining property: real traffic mirrored, but responses ignored — zero risk to users.

---

### Question 5
Spot instances are appropriate for:

A) Critical real-time inference
B) etcd / control plane
C) Ingress load balancers
D) Batch training that can checkpoint + resume

**Answer**: D
**Explanation**: Spot pricing comes with eviction risk. Batch training that can checkpoint + resume is the canonical workload type that tolerates it.

---

### Question 6
The auto-revert metric on a canary should be:

A) Image size delta
B) Replica count
C) Time of day
D) Success rate or 5xx rate or a custom signal (model accuracy delta)

**Answer**: D
**Explanation**: Auto-gate metrics must reflect user impact: error rate, latency p95, accuracy delta. Image size + replica count tell you nothing about correctness.

---

### Question 7
Per-tier routing saves cost by:

A) Always using the cheapest model
B) Always using the most expensive model
C) Sending simple requests to cheap models; escalating to expensive only when needed
D) Routing randomly across tiers

**Answer**: C
**Explanation**: Tier routing exploits the cost gap between model sizes. Savings depend on the share of traffic the small model can handle at acceptable quality (Ex 04).

---

### Question 8
Continuous batching's typical speedup over naive padded batching:

A) Marginal (<10%)
B) Strictly slower
C) Required for accuracy (changes outputs)
D) Often 5–20× higher throughput on variable-length traffic

**Answer**: D
**Explanation**: Static batches wait for their longest member; iteration-level scheduling doesn't. Anyscale measured up to 23× in 2023; 5–20× is typical.

---

### Question 9
Stacking AWQ int4 + speculative decoding:

A) They combine: smaller weights leave more memory for KV cache, and speculation cuts latency at low concurrency (less at high load)
B) Cannot be combined (mutually exclusive)
C) Halves accuracy
D) Locks the model into fp32

**Answer**: A
**Explanation**: AWQ frees memory (more KV cache → more concurrent requests); speculation helps per-request latency mostly at low batch (Mod 4 digest §7).

---

### Question 10
The right place to start production deployment work is:

A) Start with HPA configuration
B) Pick the right serving framework first; then containerize, add observability, attribute cost
C) Custom FastAPI always
D) vLLM regardless of workload

**Answer**: B
**Explanation**: Framework choice is the most consequential decision; all subsequent layers (k8s, observability, cost) depend on it.

---
