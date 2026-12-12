---
level: Advanced
read: 2
scenes: infra/p3-mod-002-cuda-programming.scenes.json
knows:
  - GPU fundamentals (module 001)
  - reading C or C++
---

# CUDA Programming

**Why this module.** Libraries cover most of a model, but the hottest op is often the one nobody wrote for your shape. This module is the matmul ladder: write a kernel, feed it from fast memory, and ship it as a PyTorch op.

**By the end you can:**

- Write and launch a CUDA kernel with correct index math and error checks
- Coalesce loads, tile through shared memory and remove bank conflicts
- Explain each rung from 1% to 94% of cuBLAS
- Wrap a kernel as a PyTorch extension and benchmark it fairly

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-kernels-and-launch-config.md"><b>Kernels and launch configuration</b><span>The shape of a kernel, block sizes, occupancy limits and common mistakes.</span></a></li>
  <li><a href="lecture-notes/02-memory-coalescing-shared-memory.md"><b>Memory coalescing and shared memory</b><span>Coalescing, tiled matmul, register tiling and bank-conflict padding.</span></a></li>
  <li><a href="lecture-notes/03-pytorch-c-extension.md"><b>PyTorch C++ extensions</b><span>Wrap, build and benchmark your kernel from Python.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **First kernel → Matmul ladder → Ship it to PyTorch**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-cuda-build-lab.md"><b>CUDA Build Lab: From First Kernel to PyTorch Op</b><span>Index math, error checks, timing, coalescing, tiling, bank conflicts, register tiling, reductions and extensions.</span><em>3 levels · ~36 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-002-quiz.md"><b>Module quiz</b><span>15 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 202: Custom GPU Kernels**](../../projects/project-202-custom-gpu-kernels/arena.md), where you write fused attention, RoPE, LayerNorm and GELU kernels.
