---
level: Advanced
read: 2
scenes: infra/p3-mod-003-performance-profiling.scenes.json
knows:
  - GPU fundamentals (module 001)
  - running a PyTorch model
---

# Performance Profiling

**Why this module.** Most optimization time is wasted on the wrong kernel. This module is the method: find where the time goes with Nsight Systems, find why with Nsight Compute, and find where the memory goes with a snapshot.

**By the end you can:**

- Capture an nsys timeline and mark your phases with NVTX
- Classify a kernel as memory-, compute- or latency-bound from Speed of Light
- Match each bottleneck to its fix
- Find what fills GPU memory with a memory snapshot

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-nsys-nsight.md"><b>nsys and Nsight Compute</b><span>Timeline first, then one kernel deep.</span></a></li>
  <li><a href="lecture-notes/02-bottleneck-identification.md"><b>Bottleneck identification</b><span>Roofline, Speed of Light, NVTX and the symptom-to-fix table.</span></a></li>
  <li><a href="lecture-notes/03-memory-profiling.md"><b>Memory profiling</b><span>Snapshots, where inference memory goes and how to free it.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Find the hotspot → Why is it slow? → Out of memory**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-profiling-build-lab.md"><b>Profiling Build Lab: Measure, Classify, Fix</b><span>nsys, NVTX, host stalls, Speed of Light, fusion vs batching vs graphs, memory snapshots and the KV cache.</span><em>3 levels · ~36 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-003-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 202: Custom GPU Kernels**](../../projects/project-202-custom-gpu-kernels/arena.md), where every speed-up has to be explained with an Nsight profile.
