---
level: Beginner
read: 4
eyebrow: Start here
hook: A model on a laptop helps one person. The same model behind a reliable platform helps millions.
highlight: reliable platform
art: pipeline
scenes: infra/00-what-is-ai-infrastructure.scenes.json
knows:
  - how to open a terminal and run a command
  - roughly what a machine learning model is: data in, prediction out
---

# AI Infrastructure Engineer

**What this track is.** A free, hands-on path from "I can run a script" to "I can run AI models in production for real users". Every lesson, exercise and project is open. No paywalls.

**How to read this page.** Two minutes. It tells you what the job is, how the course is laid out, and where to click first.

---

## 1. What does an AI Infrastructure Engineer do?

Data scientists and researchers **train** models. AI Infrastructure Engineers build everything that lets those models **run**: the servers, containers, clusters, pipelines and dashboards that keep predictions fast, cheap and up.

> [!NOTE]
> **In one line:** you close the gap between *a model that works on someone's laptop* and *a model that serves millions of users without falling over*.

A typical week might include:

| You get asked | You build |
|---|---|
| "Can other teams call this model?" | An API around it, packaged in a container |
| "Traffic tripled overnight." | Kubernetes autoscaling and load tests |
| "The model got worse and nobody noticed." | Monitoring, drift alerts and retraining pipelines |
| "Our GPU bill is huge." | Batching, quantization and faster inference |

---

## 2. How the course is laid out

Three phases. Each phase is a set of **modules**, and each module is a set of short **lessons**. Finish the modules, then prove it with **projects**.

<div class="course-map">
  <a class="course-phase" href="../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/phase-1-learning-plan.md">
    <span class="cp-num">Phase 1</span>
    <strong>Core AI Infrastructure &amp; Foundations</strong>
    <span class="cp-desc">Get a model from a notebook into a container, onto a cluster, and behind a monitored API.</span>
    <span class="cp-tags">Python · Linux · Git · ML basics · Docker · Kubernetes · APIs · SQL · Monitoring · Cloud</span>
    <span class="cp-foot">10 modules · 5 projects <em>Start here →</em></span>
  </a>
  <a class="course-phase" href="../Phase%202%20-%20Advanced%20AI%20Infrastructure/phase-2-learning-plan.md">
    <span class="cp-num">Phase 2</span>
    <strong>Advanced AI Infrastructure</strong>
    <span class="cp-desc">Run AI at company scale: multi-cloud, MLOps pipelines, GPUs, infrastructure as code and LLM platforms.</span>
    <span class="cp-tags">Cloud · Containers · Kubernetes · Data pipelines · MLOps · GPUs · Observability · Terraform · LLM infra</span>
    <span class="cp-foot">9 modules · 4 projects <em>Open →</em></span>
  </a>
  <a class="course-phase" href="../Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/phase-3-learning-plan.md">
    <span class="cp-num">Phase 3</span>
    <strong>LLM Inference &amp; GPU Performance</strong>
    <span class="cp-desc">Make large models fast and cheap: CUDA, profiling, transformer optimization, compression and distributed inference.</span>
    <span class="cp-tags">GPU fundamentals · CUDA · Profiling · Transformers · Compression · Distributed inference · Deployment</span>
    <span class="cp-foot">8 modules · 4 projects <em>Open →</em></span>
  </a>
</div>

---

## 3. How every lesson works

Each lesson is split into short sections. You see **one section at a time**, with a progress strip at the top and **Next section →** at the bottom.

| Step | What you do |
|---|---|
| **Watch** | Some lessons open with a short animation of the idea before any text. |
| **Read** | One idea per section, with a diagram beside the text on wide screens. |
| **Do** | A Build Lab after the lessons: you make the decisions and see what breaks. |
| **Check** | A quiz in most modules, then a project that ties them together. |

Tick the checkbox next to a lesson in the sidebar when you finish it. Each module shows a count like `3/15`, so you always know where you stand.

---

## 4. Where to start

- **New to all of this?** You need a little Python first: a variable, a loop and a function. Then start at [Phase 1](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/phase-1-learning-plan.md) and go in order. Skip a module only if you can pass its quiz.
- **Already ship Docker and Kubernetes at work?** Skim the Phase 1 quizzes, then jump to [Phase 2](../Phase%202%20-%20Advanced%20AI%20Infrastructure/phase-2-learning-plan.md).
- **Here for LLM serving and GPUs?** Make sure Phase 2's GPU and LLM modules feel easy, then go to [Phase 3](../Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/phase-3-learning-plan.md).

---

## Why this exists

Good material on AI infrastructure is usually either pure theory or behind an expensive paywall. This track was built with AI assistants, on my own API budget, as my own learning path, and it is shared so anyone willing to put in the hours can build real production confidence.
