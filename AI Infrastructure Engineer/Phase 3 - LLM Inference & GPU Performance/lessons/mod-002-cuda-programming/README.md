---
level: Advanced
read: 5
scenes: infra/p3-mod-002-cuda-programming.scenes.json
knows:
  - GPU fundamentals (module 001)
  - basic CUDA kernels and launches (Phase 2 GPU computing)
  - reading C or C++
---

# CUDA Programming

**Why this module.** Libraries cover most of a model, but the hottest op is often the one nobody wrote for your shape or your precision. This module is the matmul ladder from a correct kernel to tensor-core speed: understand what the compiler gives you, feed the math units from fast memory, hide latency with async pipelines, drive the tensor cores, pick the right tool (Triton, CUTLASS, cuBLAS), and ship the result as a PyTorch op.

**By the end you can:**

- Read nvcc output and SASS to see registers, spills and instruction choices, and fix them with launch bounds
- Count memory sectors and bank conflicts, and size tiles from arithmetic intensity
- Size a multi-stage `cp.async`/TMA pipeline from latency, bandwidth and the shared-memory budget
- Explain MMA, Hopper WGMMA and Blackwell tensor memory, and read a roofline gap for a GEMM
- Write a Triton GEMM and justify Triton vs CUTLASS vs cuBLAS for a given op
- Register a kernel as a `torch.compile`-friendly custom op and benchmark it fairly

New to CUDA? Phase 2's GPU computing module covers threads, blocks, warps and a first kernel. This module assumes it.

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-compiler-and-kernel-tooling.md"><b>Compiler and kernel tooling</b><span>nvcc, PTX and SASS, target architectures, registers and spills, launch bounds, Compute Sanitizer.</span></a></li>
  <li><a href="lecture-notes/02-memory-coalescing-shared-memory.md"><b>Memory coalescing and shared memory</b><span>Sector counting, tile arithmetic intensity, register tiling, vector loads and bank-conflict math.</span></a></li>
  <li><a href="lecture-notes/03-async-copy-pipelines.md"><b>Async copy pipelines</b><span>Pipeline sizing, cp.async, TMA, warp specialization, clusters and multicast.</span></a></li>
  <li><a href="lecture-notes/04-tensor-cores-triton-cutlass.md"><b>Tensor cores, Triton and CUTLASS</b><span>MMA, WGMMA and Blackwell tcgen05, a Triton GEMM, CuTe, and how to choose the tool.</span></a></li>
  <li><a href="lecture-notes/05-pytorch-c-extension.md"><b>Shipping a kernel as a PyTorch op</b><span>Custom ops for torch.compile, honest benchmarking, numerics tests.</span></a></li>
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
  <li><a href="quizzes/module-002-quiz.md"><b>Module quiz</b><span>20 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 202: Custom GPU Kernels**](../../projects/project-202-custom-gpu-kernels/arena.md), where you write fused attention, RoPE, LayerNorm and GELU kernels.
