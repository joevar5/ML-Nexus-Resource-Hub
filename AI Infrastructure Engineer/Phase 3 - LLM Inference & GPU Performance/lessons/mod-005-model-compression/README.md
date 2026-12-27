---
level: Advanced
read: 2
scenes: infra/p3-mod-005-model-compression.scenes.json
knows:
  - transformer optimization (module 004)
  - running an eval
---

# Model Compression

**Why this module.** Smaller weights mean cheaper GPUs, faster decode and more room for users, but every trick costs some quality. This module is about picking the format your hardware runs natively and proving the quality held.

**By the end you can:**

- Pick FP8, INT8, INT4 or NVFP4 for a given GPU
- Quantize a model and measure the loss on your task
- Use 2:4 sparsity and distillation where they pay
- Fine-tune with LoRA/QLoRA and serve many adapters on one base

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-quantization.md"><b>Quantization</b><span>Formats, methods, which to pick, and llm-compressor.</span></a></li>
  <li><a href="lecture-notes/02-pruning-distillation.md"><b>Pruning and distillation</b><span>2:4 sparsity, distillation, and when to use each.</span></a></li>
  <li><a href="lecture-notes/03-lora-adapters.md"><b>LoRA and adapter patterns</b><span>LoRA, QLoRA and multi-adapter serving.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Quantize it → Prune and distill → Adapters**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-compression-build-lab.md"><b>Compression Build Lab: Smaller, Same Answers</b><span>FP8 vs INT4 by GPU, task evals, 2:4 sparsity, distillation, LoRA rank and multi-LoRA serving.</span><em>3 levels · ~15 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-005-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Code it yourself

Short Python exercises with starter code and a checker that grades you. No GPU needed. Get the code with `git clone`, open the exercise's folder and run `python check.py`.

<ol class="step-list">
  <li><a href="exercises/exercise-02-quantization-from-scratch/README.md"><b>Quantization from scratch</b><span>Write INT8 and INT4 quantization, and see why SmoothQuant exists. Needs numpy.</span><em>~2 h</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 201: Model Optimization Pipeline**](../../projects/project-201-llm-optimization-pipeline/arena.md), where you build a pipeline that compresses models behind hard quality gates.
