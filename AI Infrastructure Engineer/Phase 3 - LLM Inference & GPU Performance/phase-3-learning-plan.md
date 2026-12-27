---
level: Advanced
read: 3
eyebrow: Phase 3 plan
hook: Your star chef is hired. Now find out why every dish takes as long as it does, and make each one faster and cheaper.
highlight: faster and cheaper
art: network
knows:
  - everything from Phase 2 (vLLM serving, fine-tuning, GPUs on Kubernetes)
  - Python and PyTorch; some C or C++ helps for the CUDA modules
missions:
  - Make the GPU fast
  - Shrink the model
  - Serve it at scale
  - Ship it, inference for a million users
path:
  - lessons/mod-001-gpu-fundamentals
  - lessons/mod-002-cuda-programming
  - lessons/mod-003-performance-profiling
  - lessons/mod-004-transformer-optimization
  - projects/project-202-custom-gpu-kernels
  - lessons/mod-005-model-compression
  - projects/project-201-llm-optimization-pipeline
  - lessons/mod-006-distributed-inference
  - lessons/mod-007-production-deployment
  - lessons/mod-008-advanced-topics
  - projects/project-203-llm-serving-engine
  - final
  - projects/project-204-million-user-inference
---

# Phase 3 Learning Plan: LLM Inference & GPU Performance

**The story.** Phase 1 opened the restaurant. Phase 2 hired a star chef, a large language model, and built the kitchen around it. Phase 3 opens the kitchen up: where every millisecond of a dish goes, which stove is idle, which ingredient is carried back and forth for no reason. You learn to answer "why is this slow?" and "what will this cost?" **with numbers**, then use those answers to build a faster kitchen yourself.

**How it works.** **3 missions**, each ending in one project, then **one Final Project** that puts them together. Each mission project builds a part you keep:

| Mission project | The part you keep |
|---|---|
| **202** Custom GPU Kernels | **Fast kernels**: GELU, LayerNorm, fused RoPE and FlashAttention, each beating PyTorch and explained by a profile |
| **201** Model Optimization Pipeline | **A smaller model**: FP16 → INT8 → pruned → TensorRT, 3× faster behind an accuracy gate |
| **203** LLM Serving Engine | **Your own engine**: paged KV, continuous batching, chunked prefill and streaming, at half of vLLM's goodput or better |

The Final Project is one game, **Inference for a Million Users**: take a product brief for 1M daily users and a 70B model, then **plan it** (peak load, GPU and format), **build it** (the serving path and the capacity plan), and **run it** (cut cost by 70% and survive launch week).

> Every module is built around 25 interview questions, run as a [mock interview](resources/interview-prep/mock-interview-25-questions.md). If you can answer all 25 with numbers, you know LLM inference.

---

## Your 3 missions and the Final Project

<div class="course-map">
  <div class="course-phase">
    <span class="cp-num">Mission 1</span>
    <strong>Make the GPU fast</strong>
    <span class="cp-desc"><em>Learn how the stove works.</em> Count the GPU's lanes, place kernels on the roofline, write CUDA from a first kernel up to a tiled matmul, profile with Nsight, then make attention fast with FlashAttention, fusion and speculative decoding.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-001-gpu-fundamentals/README.md">GPU fundamentals</a> · <a href="lessons/mod-002-cuda-programming/README.md">CUDA</a> · <a href="lessons/mod-003-performance-profiling/README.md">Profiling</a> · <a href="lessons/mod-004-transformer-optimization/README.md">Transformer optimization</a></span>
    <a class="cp-foot" href="projects/project-202-custom-gpu-kernels/arena.md">Build: Project 202 Custom Kernels Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 2</span>
    <strong>Shrink the model</strong>
    <span class="cp-desc"><em>Same dish, smaller pot.</em> Quantize (INT8, FP8, INT4), prune, distill and use adapters, then build a pipeline that ships only the variants that are faster and smaller and still pass an accuracy gate.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-005-model-compression/README.md">Model compression</a></span>
    <a class="cp-foot" href="projects/project-201-llm-optimization-pipeline/arena.md">Build: Project 201 Optimization Pipeline Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 3</span>
    <strong>Serve it at scale</strong>
    <span class="cp-desc"><em>Run the whole kitchen.</em> Split models across GPUs, scale and route replicas, learn how engines batch, page and stream, plan capacity and cost, keep serving when traffic goes past the plan, and squeeze out launch overhead with CUDA graphs. Then write your own serving engine.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-006-distributed-inference/README.md">Distributed inference</a> · <a href="lessons/mod-007-production-deployment/README.md">Production deployment</a> · <a href="lessons/mod-008-advanced-topics/README.md">Advanced topics</a></span>
    <a class="cp-foot" href="projects/project-203-llm-serving-engine/arena.md">Build: Project 203 Serving Engine Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Final Project</span>
    <strong>Ship it, inference for a million users</strong>
    <span class="cp-desc"><em>Open for everyone.</em> No new modules: one game in 3 acts. Turn a brief into 173.6 peak req/s, pick FP8 on H100 with TP=2, design the path, size 124 GPUs at peak, cut the bill from $7,440 to $2,800 a day, and keep the SLO through launch week.</span>
    <span class="cp-mods">Uses: Project 202 kernels · Project 201 quantization gates · Project 203 engine</span>
    <a class="cp-foot" href="projects/project-204-million-user-inference/arena.md">Final Project: Inference for a Million Users <em>Play →</em></a>
  </div>
</div>

---

## How to work through a module

| Step | What you do |
|---|---|
| **Watch** | The module overview animation: one concrete example, real numbers. |
| **Read** | The lessons, one at a time. |
| **Build** | The module's Build Lab. Pick the right fix at each step and watch the numbers move. |
| **Check** | The module quiz. Pass it, then move to the next module. |

Already know a topic? Take its quiz first. If you pass, skip the module.

**Budget:** you can read everything and play every Build Lab and Arena without a GPU. To run real kernels and benchmarks, rent an A10G, L4 or A100 by the hour; an H100 only matters for FP8. Set a spend alert before you start.

---

## Keep open while you work

- **[Mock interview: 25 questions](resources/interview-prep/mock-interview-25-questions.md):** answer each one out loud, with numbers, after its module.
- **[LLM Inference & GPU Performance cheat sheet](resources/cheat-sheets/llm-inference-perf-cheat-sheet.md):** the formulas, numbers, commands and flags from every module.
- **Source digests:** each module has a `source-digest.md` with what the papers and docs actually say, e.g. [GPU fundamentals](lessons/mod-001-gpu-fundamentals/source-digest.md) · [Profiling](lessons/mod-003-performance-profiling/source-digest.md) · [Distributed inference](lessons/mod-006-distributed-inference/source-digest.md) · [Production deployment](lessons/mod-007-production-deployment/source-digest.md)
- **Reading list:** [GPU performance reading list](resources/reading-lists/wafer-gpu-perf-reading-list.md) (~130 links, from [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources), MIT)
- **Phase 2 cheat sheets:** [vLLM](../Phase%202%20-%20Advanced%20AI%20Infrastructure/resources/cheat-sheets/vllm-cheat-sheet.md) · [Serving optimization](../Phase%202%20-%20Advanced%20AI%20Infrastructure/resources/cheat-sheets/llm-serving-optimization-cheat-sheet.md) · [GPU ops & sizing](../Phase%202%20-%20Advanced%20AI%20Infrastructure/resources/cheat-sheets/gpu-ops-cheat-sheet.md)

> Hardware figures and prices change by vendor and date, and the numbers in the games are illustrative. Check them before you spend money.
