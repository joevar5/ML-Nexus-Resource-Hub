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

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-cuda-hello-world.md"><b>CUDA hello world</b><span>Query the device and run your first kernel.</span><em>After lesson 2</em></a></li>
  <li><a href="labs/lab-02-pytorch-gpu-inference.md"><b>PyTorch GPU inference</b><span>Benchmark CPU vs GPU inference.</span><em>After lesson 3</em></a></li>
  <li><a href="labs/lab-05-mixed-precision.md"><b>Mixed precision with torch.amp</b><span>Train faster with less memory.</span><em>After lesson 3</em></a></li>
  <li><a href="labs/lab-03-multi-gpu-training.md"><b>Multi-GPU training with DDP</b><span>Spread one training job across GPUs.</span><em>After lesson 5</em></a></li>
  <li><a href="labs/lab-06-memory-profiling.md"><b>GPU memory profiling</b><span>Diagnose an OOM and fix it.</span><em>After lesson 7</em></a></li>
  <li><a href="labs/lab-04-gpu-cluster-on-k8s.md"><b>GPU pod on Kubernetes</b><span>Run a GPU workload on a cluster.</span><em>After lesson 8</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-gpu-introspection/README.md"><b>GPU introspection</b><span>Inspect the device and run a first CUDA op.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-02-cuda-kernel/README.md"><b>Your first CUDA kernel</b><span>Write, launch and check a kernel.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-pytorch-gpu-pipeline/README.md"><b>PyTorch GPU pipeline</b><span>An end-to-end training pipeline on the GPU.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-08-mixed-precision/README.md"><b>Mixed precision benchmarks</b><span>FP32 vs FP16 vs BF16, measured.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-06-distributed-gpu-training/README.md"><b>Distributed GPU training</b><span>Scale training across GPUs and nodes.</span><em>After lesson 5</em></a></li>
  <li><a href="exercises/exercise-07-gpu-memory-profiling/README.md"><b>Memory profiling and OOMs</b><span>Find what eats memory and shrink it.</span><em>After lesson 7</em></a></li>
  <li><a href="exercises/exercise-05-gpu-performance-optimization/README.md"><b>Performance optimization</b><span>Profile and remove bottlenecks.</span><em>After lesson 8</em></a></li>
  <li><a href="exercises/exercise-09-inference-optimization/README.md"><b>Inference optimization</b><span>Make GPU inference faster and cheaper.</span><em>After lesson 8</em></a></li>
  <li><a href="exercises/exercise-04-gpu-cluster-management/README.md"><b>GPU cluster management</b><span>Schedule jobs on a shared GPU cluster.</span><em>After lesson 8</em></a></li>
  <li><a href="exercises/exercise-10-gpu-sharing-strategies/README.md"><b>GPU sharing</b><span>MIG, MPS and time-slicing compared.</span><em>After lesson 8</em></a></li>
  <li><a href="exercises/exercise-11-gpu-cost-optimization/README.md"><b>GPU cost playbook</b><span>Spend less per training run and per token.</span><em>Capstone</em></a></li>
</ol>

---

## 4. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on GPU architecture, CUDA, distributed training and memory. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
