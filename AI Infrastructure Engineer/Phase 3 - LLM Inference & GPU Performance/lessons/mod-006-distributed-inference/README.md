---
level: Advanced
read: 2
scenes: infra/p3-mod-006-distributed-inference.scenes.json
knows:
  - compression (module 005)
  - Kubernetes autoscaling (Phase 2)
---

# Distributed Inference

**Why this module.** One model too big for one GPU, and traffic too big for one copy. This module covers splitting a model across GPUs, scaling replicas on the right signal and routing requests where their prefix is already cached.

**By the end you can:**

- Choose TP, PP or plain replicas for a model and a node
- Scale on queue depth and shorten cold starts
- Size headroom from scale-up time
- Route by load and by prompt prefix

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-tensor-pipeline-parallel.md"><b>Tensor and pipeline parallelism</b><span>TP inside a node, PP across nodes, and when not to split.</span></a></li>
  <li><a href="lecture-notes/02-multi-replica-autoscaling.md"><b>Multi-replica autoscaling</b><span>Scale signals, cold starts and headroom.</span></a></li>
  <li><a href="lecture-notes/03-load-balancing.md"><b>Load balancing for LLM inference</b><span>Least-loaded, power of two, prefix-aware routing and failure modes.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Split the model → Scale replicas → Route it**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-distributed-build-lab.md"><b>Distributed Inference Build Lab: Split, Scale, Route</b><span>TP vs PP vs replicas, queue-depth scaling, cold starts, headroom, load-aware and prefix-aware routing.</span><em>3 levels · ~15 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-006-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Code it yourself

Short Python exercises with starter code and a checker that grades you. No GPU needed. Get the code with `git clone`, open the exercise's folder and run `python check.py`.

<ol class="step-list">
  <li><a href="exercises/exercise-02-parallelism-math/README.md"><b>Parallelism maths</b><span>Calculate memory and communication for a split model.</span><em>~2 h</em></a></li>
  <li><a href="exercises/exercise-04-prefix-aware-routing/README.md"><b>Prefix-aware routing</b><span>Write four routing rules and compare them in a simulator.</span><em>~2 h</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 203: LLM Serving Engine**](../../projects/project-203-llm-serving-engine/arena.md), where you build the scheduler and KV manager these routers sit in front of.
