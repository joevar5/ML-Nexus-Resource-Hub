---
level: Advanced
read: 3
scenes: infra/p3-mod-001-gpu-fundamentals.scenes.json
knows:
  - Python and PyTorch basics
  - what a GPU is for, and a first CUDA kernel (Phase 2 GPU computing)
---

# GPU Fundamentals

**Why this module.** Every later module asks "why is this slow?". The answer is always one of a few hardware facts: how many lanes the GPU has, how far away the data is, and whether the work has enough math per byte. This module gives you those facts with numbers you can derive on a whiteboard.

**By the end you can:**

- Derive peak TFLOPS and bandwidth from a datasheet, and spot sparsity-inflated numbers
- Count waves and the tail effect for a launch, and overlap copies, kernels and streams without hidden syncs
- Calculate occupancy and find the resource that limits it
- Place any kernel on the roofline and say whether it is memory- or compute-bound
- Explain why LLM decode is memory-bound

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-gpu-architecture.md"><b>GPU architecture deep dive</b><span>SMs, SIMT, tensor cores, and counting FP32 lanes on an H100.</span></a></li>
  <li><a href="lecture-notes/02-async-execution.md"><b>Async execution and cross-block cooperation</b><span>Waves and the tail effect, async launches, streams and events, copy/compute overlap, cooperative groups and thread block clusters.</span></a></li>
  <li><a href="lecture-notes/03-cuda-memory-hierarchy.md"><b>CUDA memory hierarchy</b><span>Registers to HBM, coalescing, shared memory and bank conflicts.</span></a></li>
  <li><a href="lecture-notes/04-warps-and-occupancy.md"><b>Warps and occupancy</b><span>Latency hiding, the three occupancy caps, divergence and warp shuffles.</span></a></li>
  <li><a href="lecture-notes/05-roofline-model.md"><b>The roofline model</b><span>Arithmetic intensity, the ridge point and why decode is memory-bound.</span></a></li>
  <li><a href="lecture-notes/06-gpu-generations.md"><b>GPU generations and specs</b><span>A100, H100, L40S, Blackwell, and how to pick one.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Count it → Fill it → Roofline it**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-gpu-fundamentals-build-lab.md"><b>GPU Fundamentals Build Lab: Read the Machine</b><span>Peak TFLOPS, tensor-core numbers, launch geometry, occupancy, divergence and the roofline.</span><em>3 levels · ~15 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-001-quiz.md"><b>Module quiz</b><span>12 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Code it yourself

Short Python exercises with starter code and a checker that grades you. No GPU needed. Get the code with `git clone`, open the exercise's folder and run `python check.py`.

<ol class="step-list">
  <li><a href="exercises/exercise-01-cpu-gpu-comparison/README.md"><b>CPU or GPU?</b><span>Predict which of three jobs a GPU speeds up, and by how much.</span><em>~45 min</em></a></li>
  <li><a href="exercises/exercise-02-peak-throughput/README.md"><b>Peak throughput</b><span>Work out the speed of three GPUs from their data sheets.</span><em>~30 min</em></a></li>
  <li><a href="exercises/exercise-03-occupancy-calculator/README.md"><b>Occupancy calculator</b><span>Find what limits how many blocks run at once.</span><em>~60 min</em></a></li>
  <li><a href="exercises/exercise-04-roofline-analysis/README.md"><b>Roofline</b><span>Place six kernels on the roofline and draw it. Needs matplotlib.</span><em>~60 min</em></a></li>
  <li><a href="exercises/exercise-05-warp-divergence-analyzer/README.md"><b>Warp divergence</b><span>Calculate what an `if` costs a warp.</span><em>~45 min</em></a></li>
  <li><a href="exercises/exercise-06-tensor-core-throughput/README.md"><b>Tensor core speed</b><span>Predict the speed of a matrix multiply, and learn when the prediction is only a ceiling.</span><em>~60 min</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 202: Custom GPU Kernels**](../../projects/project-202-custom-gpu-kernels/arena.md), where you write kernels that beat PyTorch and prove why with Nsight.
