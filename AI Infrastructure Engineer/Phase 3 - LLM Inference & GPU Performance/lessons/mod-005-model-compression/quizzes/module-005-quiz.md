# Module 005 Quiz: Model compression

10 questions. Pick an answer to see if you were right and why.

**Passing Score**: 70%

---

### Question 1
AWQ is most useful for:

A) CPU-only inference acceleration
B) Training-time acceleration
C) Embedding model compression
D) Weight-only int4 quantization of large language models

**Answer**: D
**Explanation**: AWQ (Activation-aware Weight Quantization) is engineered around LLM weight distributions — weight-only int4 with per-channel scaling.

---

### Question 2
The hardware feature that natively accelerates 2:4 structured sparsity is:

A) NVIDIA Sparse Tensor Cores (A100 generation onward)
B) Any GPU with CUDA support
C) CPU AVX-512 instructions
D) TPU-only

**Answer**: A
**Explanation**: Sparse Tensor Cores (Ampere+) natively skip zeros in 2:4 patterns; on other hardware, "sparse" multiplies still touch the zero values.

---

### Question 3
QLoRA combines:

A) 4-bit base model quantization + LoRA fine-tuning
B) Quantization-aware training + pruning
C) Knowledge distillation + structured sparsity
D) Pruning + post-training quantization

**Answer**: A
**Explanation**: QLoRA = quantize the frozen base model to 4-bit + train a LoRA adapter on top. Puts 13B fine-tuning on a single 24GB GPU.

---

### Question 4
Distillation requires:

A) A smaller training dataset
B) Fewer GPUs than full training
C) A different optimizer
D) A teacher model that already performs well on the target task

**Answer**: D
**Explanation**: Distillation transfers the teacher's behavior to the student via soft labels. A weak teacher produces a weak student.

---

### Question 5
Typical AWQ int4 accuracy hit on a 7B+ LLM:

A) < 0.5pp drop on most academic benchmarks
B) 5-10pp drop (substantial regression)
C) Unmeasurable — no tooling exists
D) > 20pp drop (model effectively broken)

**Answer**: A
**Explanation**: AWQ's published results consistently show < 0.5pp drop on MMLU/HellaSwag/etc. for 7B+ models; smaller models suffer more.

---

### Question 6
A LoRA adapter for a 7B model at rank 16 is roughly:

A) The same size as the base model
B) Larger than the base model
C) Zero bytes (LoRA stores nothing on disk)
D) Tens of MB (≈ 16–80 MB in FP16, depending on which layers get adapters)

**Answer**: D
**Explanation**: Per adapted 4096×4096 matrix: 16·(4096+4096) = 131K params. Llama-7B (32 layers): q,v only → 8.4M params ≈ 17 MB in FP16; all 7 linear layers → ~40M ≈ 80 MB. Either way ~0.1–0.6% of the 13 GB base.

---

### Question 7
vLLM's LoRA hot-swap supports:

A) Replacing the vLLM server with a custom one per adapter
B) Requiring full retraining per request
C) Latency that scales linearly with the number of adapters loaded
D) One base model + N adapters in memory; clients pick an adapter by name in the request

**Answer**: D
**Explanation**: vLLM `--enable-lora` keeps N adapters next to one base model; the `model` field in the request picks the adapter, and requests for different adapters share a batch.

---

### Question 8
To make weights smaller while keeping architecture identical:

A) Quantization
B) Distillation (changes the model)
C) Pruning (changes weights to zeros — architecture varies)
D) Fine-tuning (orthogonal to size)

**Answer**: A
**Explanation**: Quantization changes the bit-width of weights but leaves architecture + structure unchanged.

---

### Question 9
To produce a smaller model with a different architecture:

A) Quantization
B) Pruning
C) LoRA adaptation
D) Distillation

**Answer**: D
**Explanation**: Distillation is the only method that lets you change the architecture (different layer count, hidden size, etc.) while preserving behavior.

---

### Question 10
Stacking INT8 quantization + 2:4 sparsity on an FP16 model:

A) Cannot be combined
B) Halves accuracy
C) Doubles inference latency
D) Combines memory savings: ≈ 3.5× smaller weights overall

**Answer**: D
**Explanation**: vs FP16: INT8 = 2×; 2:4 keeps half the values plus ~12% index metadata ≈ 1.8×; together ≈ 3.5×. (vs FP32 it would be ≈ 7×.)

---
