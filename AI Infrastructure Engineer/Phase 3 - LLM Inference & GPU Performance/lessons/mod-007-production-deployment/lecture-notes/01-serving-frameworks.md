# Lecture 01: Serving Frameworks

## Learning Objectives

By the end of this lesson, you will be able to:

- Pick a serving framework for LLMs, vision models and custom logic
- Compare vLLM, SGLang and TensorRT-LLM
- Avoid the anti-patterns: FastAPI alone for LLMs, an LLM engine for image models
- Decide by benchmarking your own traffic

## The landscape

| Framework | Best for |
|---|---|
| FastAPI + custom | small models, control over every request |
| Triton Inference Server | multi-model, multi-framework, NVIDIA-shop (also fronts TensorRT-LLM) |
| TorchServe | nothing new: the project was archived in August 2025 and gets no security fixes. You may meet it in older systems |
| TensorFlow Serving | TF models |
| **vLLM** | LLMs: broadest model/hardware support, the default choice |
| **SGLang** | LLMs: prefix-heavy, agentic and structured-output workloads (RadixAttention) |
| **TensorRT-LLM** | LLMs: high performance on NVIDIA GPUs; loads Hugging Face checkpoints directly |
| TGI (Hugging Face) | LLMs; check project status (HF now points users to vLLM/SGLang backends) |
| BentoML | model-ops mature; pythonic |
| Ray Serve | streaming + composition heavy (can host vLLM) |

## Decision tree

- LLM inference (autoregressive) → vLLM, SGLang or TensorRT-LLM; pick by benchmarking your traffic (question 18 of the [mock interview](../../../resources/interview-prep/mock-interview-25-questions.md))
- Classification / vision → Triton
- Embeddings → a pooling server: vLLM in pooling mode, or Triton with an ONNX model
- Custom logic per request → FastAPI
- Need composition (chain of model calls) → Ray Serve / BentoML
- Already in TF ecosystem → TF Serving

## Anti-patterns

- One serving framework per model → fragmented ops
- An LLM engine for image classification (the wrong tool)
- FastAPI alone for high-QPS LLM (no continuous batching)
- Starting a new project on an archived server such as TorchServe

---

## Deep dive: how it works (core logic)

### The evolution, one idea at a time

Each system below fixed the biggest problem that the one before it left open.

**1. [Orca](https://www.usenix.org/conference/osdi22/presentation/yu): let requests join and leave at any step.**

- **Problem:** old systems ran a batch from start to end. A 10-token answer had to wait for a 1,000-token answer in the same batch.
- **Idea:** plan the batch again after every step, where one step makes one new token per request. Finished requests leave, and waiting ones take their place.
- **Name:** this is **continuous batching**.

**2. [PagedAttention and vLLM](https://arxiv.org/html/2309.06180): store the KV cache in small blocks.**

- **Problem:** nobody knows how long an answer will be, so each request reserved memory for the longest one. Most of that memory stayed empty.
- **Idea:** cut the KV cache into small **blocks** of, say, 16 tokens, and hand them out as the text grows. A **block table** is a list that says where each block is:

```
token position p  →  physical_block = table[p // 16],  offset = p % 16
```

- **Result:** a request wastes at most part of one block, so more requests fit on the GPU.
- **Bonus:** two requests that start with the same text can share the same blocks. When one of them needs to change a shared block, it gets its own copy first. That is called **copy-on-write**.
- **Cost:** attention has to look up each block in the table.

**3. [Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf): cut long prompts into pieces.**

- **Problem:** one very long prompt fills a whole step, and everyone else's answer freezes.
- **Idea:** give each step a **token budget**, a maximum number of tokens. Running answers go first, one token each. The rest of the budget goes to a piece of the waiting prompt.
- **Result:** every step takes about the same time, so answers keep flowing. This is **chunked prefill**.

**4. [SGLang](https://arxiv.org/html/2312.07104): never compute the same start twice.**

- **Problem:** many requests begin with the same system prompt, examples or chat history.
- **Idea:** keep finished KV blocks in a **radix tree**. It works like a family tree of texts: requests that start the same way share a branch, and split where they differ. When memory runs out, the branch that was unused for longest goes first.
- **Name:** SGLang calls this **RadixAttention**.

### Structured output: [XGrammar](https://proceedings.mlsys.org/paper_files/paper/2025/file/5c20ca4b0b20b0bd2f1d839dc605e70f-Paper-Conference.pdf)

Sometimes the answer must follow a format, such as valid JSON. The engine makes sure of that by blocking every token that would break the format, just before it picks the next one.

The slow way is to test all 100,000+ tokens at every step. XGrammar sorts them into two groups:

- **Most tokens** depend only on where you are in the format, for example inside a string. Their yes or no is worked out once and saved.
- **A few tokens** also depend on what is still open, such as how many brackets need closing. Only these are checked at every step.

So the check costs almost nothing.

### The engines

[vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) all use these ideas, with different strengths. vLLM supports the most models and hardware. SGLang is strong when requests share a lot of text. TensorRT-LLM aims for top speed on NVIDIA GPUs. Older guides tell you to build an engine with `trtllm-build` first; [version 1.3 removed that step](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/tensorrt-backend-removal.html), and it now runs on PyTorch only. Choose by testing with your own traffic: [Lecture 03](03-cost-optimization.md) shows what to test with, and [Project 203](../../../projects/project-203-llm-serving-engine/arena.md) lets you build an engine yourself.

### Read the originals

- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu)
- [PagedAttention and vLLM](https://arxiv.org/html/2309.06180)
- [Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf)
- [SGLang](https://arxiv.org/html/2312.07104)
- [XGrammar](https://proceedings.mlsys.org/paper_files/paper/2025/file/5c20ca4b0b20b0bd2f1d839dc605e70f-Paper-Conference.pdf)
- [vLLM](https://github.com/vllm-project/vllm)
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the papers for exact figures.
