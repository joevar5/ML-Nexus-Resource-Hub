---
level: Advanced
read: 2
scenes: infra/p3-mod-004-transformer-optimization.scenes.json
knows:
  - profiling (module 003)
  - how a transformer generates tokens
---

# Transformer Optimization

**Why this module.** Same model, same answers, many times faster. This module covers the tricks every serving engine uses: FlashAttention and paged KV, kernel fusion, continuous batching, prefix caching and speculative decoding.

**By the end you can:**

- Explain why FlashAttention is faster with the same math
- Size the KV cache per request, with and without GQA
- Fuse ops with torch.compile and write a Triton kernel
- Say when speculative decoding helps and when it hurts

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-attention-optimization.md"><b>Attention optimization</b><span>FlashAttention, the KV cache and PagedAttention.</span></a></li>
  <li><a href="lecture-notes/02-kernel-fusion.md"><b>Kernel fusion</b><span>torch.compile modes and Triton kernels.</span></a></li>
  <li><a href="lecture-notes/03-speculative-decoding.md"><b>Speculative decoding and other inference tricks</b><span>Speculation, continuous batching and prefix caching.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Attention and KV → Fuse it → Decode faster**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-transformer-build-lab.md"><b>Transformer Build Lab: Attention, Fusion, Decode</b><span>FlashAttention, KV sizing, paged KV, torch.compile, a Triton RMSNorm, continuous batching, prefix caching and speculation.</span><em>3 levels · ~36 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-004-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Code it yourself

Short Python exercises with starter code and a checker that grades you. No GPU needed. Get the code with `git clone`, open the exercise's folder and run `python check.py`.

<ol class="step-list">
  <li><a href="exercises/exercise-06-inference-arithmetic/README.md"><b>Inference arithmetic</b><span>Work out KV cache size, prefill time and decode time for real models.</span><em>~2 h</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 202: Custom GPU Kernels**](../../projects/project-202-custom-gpu-kernels/arena.md), where you write the FlashAttention kernel yourself.
