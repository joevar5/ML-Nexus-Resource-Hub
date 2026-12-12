---
level: Intermediate
read: 3
eyebrow: Phase 2 plan
hook: Your restaurant is open. Now hire a star chef who is brilliant, slow and very expensive, and make the business work around them.
highlight: make the business work around them
art: network
knows:
  - everything from Phase 1 (APIs, Docker, Kubernetes, monitoring)
  - how to rent a cloud GPU and keep an eye on the bill
missions:
  - Serve an LLM fast and cheap
  - Teach it your domain
  - Scale it
  - Ship it, one product built from every mission
path:
  - lessons/mod-07-gpu-computing
  - lessons/mod-10-llm-infrastructure
  - lessons/mod-08-monitoring-observability
  - projects/project-101-llm-serving-platform
  - lessons/mod-05-data-pipelines
  - lessons/mod-06-mlops
  - projects/project-102-text-to-sql-finetuning
  - lessons/mod-02-cloud-computing
  - lessons/mod-03-containerization
  - lessons/mod-04-kubernetes
  - lessons/mod-09-infrastructure-as-code
  - projects/project-105-gpu-cluster-autoscaling
  - final
  - projects/project-108-gradic
---

# Phase 2 Learning Plan: Advanced AI Infrastructure

**The story.** Phase 1 opened a restaurant that serves a small model to the world. Phase 2 hires a star chef: a large language model. It cooks almost anything, but it needs a huge kitchen (GPU memory), takes a while per dish (tokens), and costs money every second it stands at the stove. Your job is to make that chef fast, teach it your house recipes, hand it the right ingredients, let many restaurants share it, and add stoves only when the queue grows.

**How it works.** **3 missions**, each ending in one project, then **one Final Project** that puts them together. Each mission project builds a part you keep:

| Mission project | The part you keep |
|---|---|
| **101** LLM Serving Platform | The **inference engine**: a vLLM endpoint with TTFT and goodput metrics |
| **102** Text-to-SQL Fine-Tuning | The **SQL model** (a LoRA adapter) and its **execution eval**, the quality gate |
| **105** GPU Cluster & Autoscaling | The **platform**: 101's engine serving 102's adapter on Kubernetes, autoscaled, built with Terraform |

The Final Project is one game, **Gradic**: a product that lets four teams ask their data anything. It plays in 4 acts on top of the 105 cluster: **Find it** (RAG retrieval finds the right tables) → **Gate it** (a multi-tenant gateway with limits and bills) → **Answer it** (102's SQL model behind a safe path and a CI gate) → **Route it** (a router over four experts), then a launch-week boss.

> Serving, Kubernetes, monitoring and MLOps basics were covered in Phase 1, so these modules are trimmed to the LLM and GPU parts.

---

## Your 3 missions and the Final Project

<div class="course-map">
  <div class="course-phase">
    <span class="cp-num">Mission 1</span>
    <strong>Serve an LLM fast and cheap</strong>
    <span class="cp-desc"><em>Hire the star chef and learn the whole kitchen.</em> The full LLM Infrastructure module in one go: serving with vLLM, fine-tuning, RAG and vector databases, gateways, guardrails and cost. Then serve an open model and drive cost per million tokens down, proven with TTFT and goodput numbers.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-07-gpu-computing/README.md">GPU computing</a> · <a href="lessons/mod-10-llm-infrastructure/README.md">LLM infrastructure</a> · <a href="lessons/mod-08-monitoring-observability/README.md">Observability</a></span>
    <a class="cp-foot" href="projects/project-101-llm-serving-platform/arena.md">Build: Project 101 Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 2</span>
    <strong>Teach it your domain</strong>
    <span class="cp-desc"><em>Train the chef on your house recipes.</em> Fine-tune a small code model with LoRA/QLoRA to write safe SQL, and show with an execution-based eval that it beats the base model.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-05-data-pipelines/README.md">Data quality</a> · <a href="lessons/mod-06-mlops/README.md">MLOps</a></span>
    <a class="cp-foot" href="projects/project-102-text-to-sql-finetuning/arena.md">Build: Project 102 Text-to-SQL Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 3</span>
    <strong>Scale it</strong>
    <span class="cp-desc"><em>Light more stoves when the queue grows.</em> Take the engine from 101 and the adapter from 102 to Kubernetes with GPU scheduling, autoscale on queue depth and survive spot interruptions, all built with Terraform.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-02-cloud-computing/README.md">Cloud</a> · <a href="lessons/mod-03-containerization/README.md">GPU Docker</a> · <a href="lessons/mod-04-kubernetes/README.md">Kubernetes for GPUs</a> · <a href="lessons/mod-09-infrastructure-as-code/README.md">Terraform</a></span>
    <a class="cp-foot" href="projects/project-105-gpu-cluster-autoscaling/arena.md">Build: Project 105 GPU Cluster Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Final Project</span>
    <strong>Ship it, one product built from every mission</strong>
    <span class="cp-desc"><em>Open the restaurants.</em> No new modules: one game, <b>Gradic</b>, in 4 acts on top of the cluster from Mission 3. Find the right tables, put a multi-tenant gateway in front, answer in safe SQL, then route each request to the cheapest expert that can handle it.</span>
    <span class="cp-mods">Uses: Project 101 engine · Project 102 SQL model and eval · Project 105 cluster</span>
    <a class="cp-foot" href="projects/project-108-gradic/arena.md">Final Project: Gradic, the enterprise AI data platform <em>Play →</em></a>
  </div>
</div>
</div>

---

## How to work through a module

| Step | What you do |
|---|---|
| **Read** | The lessons, one at a time. |
| **Do** | The exercises. Real models, real GPUs, real numbers. |
| **Check** | The module quiz. Pass it, then move to the next module. |

Already know a topic? Take its quiz first. If you pass, skip the module.

**Budget:** most work runs on one 16–24 GB GPU (T4, A10G, L4). Rent spot hours and set a spend alert before you start.

---

## Keep open while you work

- **Module resources:** each module has a `resources.md`, e.g. [LLM infrastructure](lessons/mod-10-llm-infrastructure/resources.md) · [GPU computing](lessons/mod-07-gpu-computing/resources.md) · [Kubernetes](lessons/mod-04-kubernetes/resources.md)
- **Phase 2 cheat sheets:** [vLLM](resources/cheat-sheets/vllm-cheat-sheet.md) · [Serving optimization](resources/cheat-sheets/llm-serving-optimization-cheat-sheet.md) · [Fine-tuning & eval](resources/cheat-sheets/llm-fine-tuning-cheat-sheet.md) · [RAG & vector DBs](resources/cheat-sheets/rag-vector-db-cheat-sheet.md) · [LLM platform](resources/cheat-sheets/llm-platform-cheat-sheet.md) · [GPU ops & sizing](resources/cheat-sheets/gpu-ops-cheat-sheet.md) · [Kubernetes for GPUs](resources/cheat-sheets/kubernetes-gpu-cheat-sheet.md)
- **Phase 1 cheat sheets:** [Docker](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/docker-cheat-sheet.md) · [Kubernetes](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/kubernetes-cheat-sheet.md) · [Prometheus](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/prometheus-cheat-sheet.md)
