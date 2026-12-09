---
level: Advanced
read: 4
scenes: infra/mod-07-gpu-computing.scenes.json
knows:
  - PyTorch basics: tensors, a training loop
  - Docker (Phase 1)
---

# GPU Computing

**Why this module.** An LLM is mostly matrix math and memory traffic, and the GPU decides how fast and how cheap it runs. Before you serve one, you need to know why a GPU is fast, where its memory goes, and why a job sits at 30% utilization. This module covers one GPU first, then many.

**By the end you can:**

- Explain why GPUs beat CPUs for ML, and read a GPU spec sheet
- Write a simple CUDA kernel and use the GPU well from PyTorch
- Train on many GPUs with DDP, and know when model or pipeline parallelism is needed
- Find and fix out-of-memory errors and low GPU utilization

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-introduction-gpu-computing.md"><b>Introduction to GPU computing</b><span>CPU vs GPU, NVIDIA architecture, compute capability and when to use a GPU.</span></a></li>
  <li><a href="02-cuda-programming-fundamentals.md"><b>CUDA fundamentals</b><span>Threads, blocks, warps, memory and your first kernel.</span></a></li>
  <li><a href="03-pytorch-gpu-acceleration.md"><b>PyTorch on the GPU</b><span>Moving data and models, mixed precision, profiling and data loading.</span></a></li>
  <li><a href="04-distributed-training-fundamentals.md"><b>Distributed training fundamentals</b><span>Parallelism strategies, collectives and gradient sync.</span></a></li>
  <li><a href="05-multi-gpu-training-strategies.md"><b>Multi-GPU training</b><span>DataParallel vs DDP, a complete DDP example, mixed precision with DDP.</span></a></li>
  <li><a href="06-model-pipeline-parallelism.md"><b>Model and pipeline parallelism</b><span>Tensor and pipeline parallelism, DeepSpeed and memory maths.</span></a></li>
  <li><a href="07-gpu-memory-management.md"><b>GPU memory management</b><span>Where memory goes, gradient checkpointing, efficient attention and OOMs.</span></a></li>
  <li><a href="08-advanced-gpu-optimization.md"><b>Advanced GPU optimization</b><span>Profilers, bottlenecks, batch size and production monitoring.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 5 levels, played on a map: **Know the GPU → Feed it → Fit it in memory → Scale out → Share and save**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-gpu-build-lab.md"><b>GPU Build Lab: From One Kernel to a Shared Cluster</b><span>CUDA kernels, data loading, mixed precision, profiling, OOM fixes, DDP, FSDP, 3D parallelism, MIG, inference and cost.</span><em>5 levels · ~55 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on GPU architecture, CUDA, distributed training and memory. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
