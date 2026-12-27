---
level: Advanced
read: 3
scenes: infra/p3-mod-007-production-deployment.scenes.json
knows:
  - distributed inference (module 006)
  - deployments and canaries (Phase 1 and 2)
---

# Production Deployment

**Why this module.** This is where the course meets real users: pick an engine by benchmark, stream tokens and cancel cleanly, ship changes behind automatic gates, explain the tail, and price the whole thing for a million users.

**By the end you can:**

- Choose a serving engine by goodput on your own traffic
- Stream over SSE and cancel generation end to end
- Roll out a new model or quantization with automatic rollback
- Diagnose "p99 is 10× p50"
- Plan GPUs and cost for 1M daily users, and cut cost 70%
- Keep serving through a traffic spike and a broken engine

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-serving-frameworks.md"><b>Serving frameworks</b><span>vLLM, SGLang, TensorRT-LLM and the rest, with a decision tree.</span></a></li>
  <li><a href="lecture-notes/02-deployment-patterns.md"><b>Deployment patterns</b><span>Rolling, blue-green, canary, shadow and auto-revert gates.</span></a></li>
  <li><a href="lecture-notes/03-cost-optimization.md"><b>Cost optimization</b><span>The cost levers and why they multiply.</span></a></li>
  <li><a href="lecture-notes/04-request-lifecycle-streaming.md"><b>Request lifecycle, streaming and cancellation</b><span>What makes up TTFT, SSE done right, disconnects.</span></a></li>
  <li><a href="lecture-notes/05-observability-tail-latency.md"><b>Observability and tail latency</b><span>The metrics that matter and how to diagnose p99.</span></a></li>
  <li><a href="lecture-notes/06-capacity-planning.md"><b>Capacity planning and cost</b><span>A worked design for 1M daily users.</span></a></li>
  <li><a href="lecture-notes/07-overload-and-recovery.md"><b>Overload and recovery</b><span>Why queues get stuck, retry storms, refusing early and circuit breakers.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 4 levels, played on a map: **Pick the engine → Stream it → Roll it out → Plan capacity**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p3-production-build-lab.md"><b>Production Build Lab: Pick, Stream, Ship, Plan</b><span>Engines and goodput, SSE buffering and heartbeats, cancellation, canaries, p99 diagnosis and the capacity plan.</span><em>4 levels · ~48 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-007-quiz.md"><b>Module quiz</b><span>10 questions on everything above. Pass mark 70%. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Code it yourself

Short Python exercises with starter code and a checker that grades you. No GPU needed. Get the code with `git clone`, open the exercise's folder and run `python check.py`.

<ol class="step-list">
  <li><a href="exercises/exercise-06-capacity-planning/README.md"><b>Capacity planning</b><span>Turn users into GPUs and dollars.</span><em>~2 h</em></a></li>
  <li><a href="exercises/exercise-07-sse-streaming-cancellation/README.md"><b>Streaming and cancellation</b><span>Write a relay that streams tokens and stops when the user leaves.</span><em>~2 h</em></a></li>
  <li><a href="exercises/exercise-08-overload-recovery/README.md"><b>Overload and recovery</b><span>Write the three defences from lesson 7.</span><em>~1.5 h</em></a></li>
</ol>

---

## Keep open while you work

- [Source digest](source-digest.md): what the papers, docs and worklogs behind this module actually say, as steps and numbers. Read it after the lessons.
- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds [**Project 203: LLM Serving Engine**](../../projects/project-203-llm-serving-engine/arena.md), where your own engine has to hold the SLOs from this module.
