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
- Find and fix out-of-memory errors and low GPU utilization
- Train on many GPUs, and on several computers, with DDP
- Split a model that is too big for one GPU with FSDP, tensor or pipeline parallelism

---

## 1. Lessons

Read these in order: 1 and 2 explain the GPU, 3 to 5 use one GPU well, 6 and 7 use many. Each topic has one home, so nothing is taught twice.

<ol class="step-list">
  <li><a href="01-introduction-gpu-computing.md"><b>Introduction to GPU Computing</b><span>Why is a GPU fast? CPU vs GPU, cores, memory and spec sheets.</span></a></li>
  <li><a href="02-cuda-programming-fundamentals.md"><b>CUDA Programming Fundamentals</b><span>How does code run on it? Threads, blocks, warps and your first kernel.</span></a></li>
  <li><a href="03-pytorch-gpu-acceleration.md"><b>PyTorch GPU Acceleration</b><span>How do I train on it? Moving data and models, mixed precision, one training loop.</span></a></li>
  <li><a href="04-gpu-memory-management.md"><b>GPU Memory Management</b><span>Why did it run out of memory? What fills it, the calculator, checkpointing and efficient attention.</span></a></li>
  <li><a href="05-gpu-performance-profiling.md"><b>GPU Performance Profiling and Optimization</b><span>Why is my GPU idle? Profilers, data loading and the best batch size.</span></a></li>
  <li><a href="06-distributed-data-parallel.md"><b>Distributed Data Parallel (DDP) Training</b><span>How do many GPUs share the work? AllReduce, torchrun, several computers, checkpoints and hangs.</span></a></li>
  <li><a href="07-model-parallelism.md"><b>Model Parallelism: FSDP, Tensor and Pipeline</b><span>What if the model doesn't fit on one GPU? Three ways to split it, and how to choose.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 7 levels, played on a map. Levels 1 to 6 follow the lessons: **Program the GPU → Train on one GPU → Fit it in memory → Make it fast → Data parallel → Split the model**. Level 7, **Share and save**, is a bonus about running a GPU cluster. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-gpu-build-lab.md"><b>GPU Build Lab: From One Kernel to a Shared Cluster</b><span>CUDA kernels, mixed precision, out-of-memory fixes, profiling, DDP on several computers, FSDP, tensor and pipeline splits, MIG and cost.</span><em>7 levels · ~75 min</em></a></li>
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
