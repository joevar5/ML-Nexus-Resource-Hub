---
level: Advanced
read: 2
scenes: infra/p3-mod-008-advanced-topics.scenes.json
knows:
  - production deployment (module 007)
---

# Advanced Topics

**Why this module.** The last 2×. Each tool here fixes one specific bottleneck and does little anywhere else: CUDA graphs for launch overhead, the interconnect for tensor parallel, MIG for small tenants, FP8 for big matmuls.

**By the end you can:**

- Capture decode as CUDA graphs and overlap copies with streams
- Read a node's topology and measure all-reduce bandwidth
- Split a GPU with MIG
- Decide where FP8 pays and which layers stay in BF16

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-cuda-graphs-streams.md"><b>CUDA graphs and streams</b><span>Overlap work and replay launches as one.</span></a></li>
  <li><a href="lecture-notes/02-interconnect.md"><b>NVLink, InfiniBand and GPUDirect</b><span>The wires between GPUs and how to check them.</span></a></li>
  <li><a href="lecture-notes/03-mig-fp8.md"><b>MIG and FP8</b><span>Partition big GPUs; shrink numbers on the hardware that supports it.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Cut launch overhead → Check the fabric → Share and shrink**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-advanced-build-lab.md"><b>Advanced Build Lab: Graphs, Fabric, MIG and FP8</b><span>CUDA graphs per batch size, copy streams, topology, nccl-tests, TP placement, MIG and FP8 layer choices.</span><em>3 levels · ~36 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-008-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 203: LLM Serving Engine**](../../projects/project-203-llm-serving-engine/arena.md), where CUDA graphs and FP8 are your last speed-ups.
