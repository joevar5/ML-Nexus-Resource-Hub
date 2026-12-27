# Module 004 Quiz: Transformer optimization

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
FlashAttention reduces attention memory from:

A) O(N²) to O(N)
B) O(N) to O(log N)
C) O(N²) to O(N²) — only speed improved
D) O(1) regardless of sequence length

**Answer**: A
**Explanation**: FlashAttention tiles the attention computation so the intermediate N×N matrix never lives in HBM. Memory drops from O(N²) to O(N).

---

### Question 2
PagedAttention's primary value is:

A) A smaller model, because the weights are stored in pages and loaded on demand
B) Faster training
C) Better generation accuracy
D) Eliminates KV-cache fragmentation → more concurrent requests per GPU

**Answer**: D
**Explanation**: Vanilla KV-cache allocation fragments memory; PagedAttention's fixed-page approach (analogous to virtual memory) eliminates that, increasing concurrent requests/GPU by 2-4×.

---

### Question 3
Speculative decoding requires:

A) Two models of equal size, so that each one can check the other's tokens
B) A pre-trained vocab swap step
C) That it always be slower than greedy decoding
D) A small draft model that shares a tokenizer with the target model

**Answer**: D
**Explanation**: Verification compares draft + target token distributions; that requires sharing a tokenizer. Same-family fine-tunes are the typical pairing.

---

### Question 4
Continuous batching speeds LLM serving by:

A) Padding all requests in a batch to the length of the longest one, so they all finish together
B) Batching by time-of-day buckets
C) Disabling batching entirely
D) Dropping finished requests + adding new ones at every step (no fixed batches)

**Answer**: D
**Explanation**: Continuous batching's distinguishing move is removing head-of-line blocking — finished requests drop, new ones join at every decoding step.

---

### Question 5
Prefix caching benefits workloads where:

A) Many requests share a common system prompt or context
B) Every prompt is unique, so each result can be stored once
C) Only during training
D) Only for embedding generation

**Answer**: A
**Explanation**: The prefix that's worth caching is one that repeats across requests — system prompts in chat/RAG/agent workloads are the canonical fit.

---

### Question 6
`torch.compile(model, mode="reduce-overhead")`:

A) Disables most optimizations
B) Reduces memory by recomputing activations, which makes each step slower but lets you use bigger batches
C) Is required for any inference workload
D) Captures CUDA graphs (on top of Inductor's usual fusion) to cut per-launch overhead

**Answer**: D
**Explanation**: `mode="reduce-overhead"` adds CUDA graph capture so launch overhead amortizes across replays. Fusion comes from Inductor in every mode; `max-autotune` adds kernel autotuning.

---

### Question 7
KV cache size scales as:

A) batch × seq_len × num_layers × num_kv_heads × head_dim × 2 (K + V) × precision_bytes
B) Just batch size
C) Only sequence length
D) A constant regardless of inputs

**Answer**: A
**Explanation**: Memorize: batch × seq × layers × **KV** heads × head_dim × 2 (K + V) × precision_bytes. With GQA, KV heads < query heads (e.g. 8 vs 64), which cuts the cache 8×.

---

### Question 8
Triton is:

A) An LLM developed by Anthropic
B) A vendored inference server (NVIDIA)
C) A profiler that shows which GPU kernels take the most time in a run
D) A Python-style language + JIT compiler for authoring GPU kernels

**Answer**: D
**Explanation**: Triton (OpenAI) is a Python-style DSL that compiles to PTX; it is the code generator behind `torch.compile` (Inductor) and many vLLM/SGLang kernels. The official FlashAttention kernels are CUDA/CUTLASS.

---

### Question 9
The combined speedup from FlashAttn + continuous batching + prefix cache + spec decode is typically:

A) Strictly additive; rarely exceeds 2×
B) Cannot be combined (mutually exclusive)
C) Always exactly 100×
D) Large but not cleanly multiplicative (gains overlap); up to ~24× throughput over a HuggingFace baseline was reported at vLLM's launch

**Answer**: D
**Explanation**: The gains overlap (e.g. prefix caching and chunked prefill both cut prefill work), so they do not multiply cleanly. vLLM's launch blog reported up to 24× throughput over HF Transformers.

---

### Question 10
The right place to start optimizing transformer inference is:

A) Use vLLM defaults; profile + tune from there
B) Write hand-rolled CUDA kernels from scratch
C) Add more GPUs before tuning
D) Quantize to int4 immediately, no profiling

**Answer**: A
**Explanation**: vLLM defaults capture ~80% of the wins. Hand-rolling kernels before measuring is premature optimization.

---
