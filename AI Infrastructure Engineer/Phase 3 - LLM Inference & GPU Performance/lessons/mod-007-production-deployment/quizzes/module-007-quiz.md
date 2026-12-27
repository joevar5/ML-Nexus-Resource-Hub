# Module 007 Quiz: Production deployment

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
The best serving framework for an autoregressive LLM:

A) An LLM engine such as vLLM, SGLang or TensorRT-LLM — continuous batching + paged KV cache
B) TorchServe — model-based serving for PyTorch
C) FastAPI with your own generation loop — full control over each request, and async code handles the batching for you
D) TensorFlow Serving

**Answer**: A
**Explanation**: LLM engines bake in continuous batching + paged KV. Generic servers would need months of custom work to match.

---

### Question 2
You need to serve a ResNet image classifier at high traffic. Best fit:

A) vLLM, because it is the fastest engine for every model
B) Triton Inference Server, with dynamic batching
C) FastAPI, handling one image per GPU call
D) TorchServe, the official PyTorch server

**Answer**: B
**Explanation**: Each image is one short request with no KV cache, so an LLM engine has nothing to add. Triton groups waiting images into batches. TorchServe was archived in 2025 and gets no security fixes. Embedding models are different: vLLM can serve many of them in pooling mode.

---

### Question 3
Canary deployment fits best for:

A) Small fixes that can't change any metric, because they are the safest way to practise
B) Schema-breaking changes (blue-green is better)
C) Cron jobs
D) Risky model changes with measurable success metrics that gate the rollout

**Answer**: D
**Explanation**: Canary's value is gating on real metrics. Trivial bugfixes don't need it; schema-breaking changes need blue-green's atomic flip.

---

### Question 4
Shadow deployment serves:

A) 100% real traffic to the new version
B) Half of the real traffic to each version, so that you can compare their answers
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

A) Image size compared with the old version, because larger images start more slowly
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
A ten-second traffic spike ends, but the service still answers nobody ten minutes later. The most likely reason:

A) The GPUs are still hot from the spike, so they run at a lower clock until the whole data center has cooled down again
B) Clients keep timing out and retrying, so the engines work on requests whose users have already left
C) The model weights have to be reloaded after a spike
D) The queue is processed in random order

**Answer**: B
**Explanation**: This is a metastable failure. The trigger is gone, but retries keep arrivals above what the engines can finish. Backoff only delays the retries. Refusing work early, or capping retries with a budget, breaks the loop.

---

### Question 9
One of four engines starts to answer every request with an instant error, and the router picks the engine with the least work. What happens?

A) About a quarter of users see an error
B) Nothing, because the router avoids it automatically
C) Most users see an error, until a circuit breaker stops traffic to that engine
D) Retrying at once fixes it, because the router remembers the failure and sends the next try to another engine

**Answer**: C
**Explanation**: An engine that fails instantly always looks the least busy, so it attracts most of the traffic, retries included. A circuit breaker skips it after a few failures in a row, then sends one test request at a time to see if it has recovered.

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
