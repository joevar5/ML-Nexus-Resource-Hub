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
  - Give it the right facts
  - Share it across teams
  - Scale it on a GPU cluster
  - Ship the Text-to-SQL platform
  - Run one platform for every task
path:
  - lessons/mod-07-gpu-computing
  - lessons/mod-10-llm-infrastructure/README.md
  - lessons/mod-10-llm-infrastructure/01-introduction-llm-infrastructure.md
  - lessons/mod-10-llm-infrastructure/02-vllm-deployment.md
  - lessons/mod-10-llm-infrastructure/06-llm-serving-optimization.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-01-production-llm-serving/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-03-vllm-deep-dive/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-06-inference-optimization-llm/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-09-llm-observability/README.md
  - lessons/mod-10-llm-infrastructure/labs/lab-01-vllm-deployment.md
  - lessons/mod-10-llm-infrastructure/labs/lab-05-streaming-responses.md
  - lessons/mod-08-monitoring-observability
  - projects/project-101-llm-serving-platform
  - lessons/mod-05-data-pipelines
  - lessons/mod-06-mlops
  - lessons/mod-10-llm-infrastructure/05-llm-fine-tuning-infrastructure.md
  - lessons/mod-10-llm-infrastructure/10-text-to-sql-and-execution-eval.md
  - lessons/mod-10-llm-infrastructure/12-preference-tuning-dpo.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-05-finetuning-at-scale/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-12-llm-evaluation-harness/README.md
  - lessons/mod-10-llm-infrastructure/labs/lab-04-lora-finetune.md
  - projects/project-102-text-to-sql-finetuning
  - lessons/mod-10-llm-infrastructure/03-rag-systems.md
  - lessons/mod-10-llm-infrastructure/04-vector-databases.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-02-production-rag-system/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-04-vector-db-benchmarking/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-14-hybrid-retrieval-reranking/README.md
  - lessons/mod-10-llm-infrastructure/labs/lab-02-rag-pipeline.md
  - lessons/mod-10-llm-infrastructure/labs/lab-03-vector-db-qdrant.md
  - projects/project-103-rag-vector-search
  - lessons/mod-10-llm-infrastructure/07-llm-platform-architecture.md
  - lessons/mod-10-llm-infrastructure/09-production-llm-best-practices.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-07-multi-tenant-llm-platform/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-08-llm-cost-routing/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-13-semantic-caching/README.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-10-prompt-management/README.md
  - lessons/mod-10-llm-infrastructure/labs/lab-06-cost-monitoring.md
  - lessons/mod-10-llm-infrastructure/labs/lab-08-multi-model-serving.md
  - projects/project-104-llm-gateway-multitenant
  - lessons/mod-02-cloud-computing
  - lessons/mod-03-containerization
  - lessons/mod-04-kubernetes
  - lessons/mod-10-llm-infrastructure/11-autoscaling-on-queue-depth-keda.md
  - lessons/mod-09-infrastructure-as-code
  - projects/project-105-gpu-cluster-autoscaling
  - lessons/mod-10-llm-infrastructure/08-llm-infrastructure-for-agents.md
  - lessons/mod-10-llm-infrastructure/exercises/exercise-11-llm-guardrails/README.md
  - lessons/mod-10-llm-infrastructure/labs/lab-07-prompt-injection-defense.md
  - lessons/mod-10-llm-infrastructure/quizzes/module-quiz.md
  - projects/project-106-text-to-sql-platform
  - lessons/mod-10-llm-infrastructure/exercises/exercise-08-llm-cost-routing/README.md
  - projects/project-107-llm-routing-platform
---

# Phase 2 Learning Plan: Advanced AI Infrastructure

**The story.** Phase 1 opened a restaurant that serves a small model to the world. Phase 2 hires a star chef: a large language model. It cooks almost anything, but it needs a huge kitchen (GPU memory), takes a while per dish (tokens), and costs money every second it stands at the stove. Your job is to make that chef fast, teach it your house recipes, hand it the right ingredients, let many restaurants share it, and add stoves only when the queue grows.

**How it works.** Same as Phase 1: **7 missions**, each one a real project, with the modules that give you the tools for it. Do the modules, ship the project, move on. Missions 2 to 4 reuse what you learned in Mission 1, so they need little new reading. Mission 6 ships the first product, and Mission 7 puts every module behind one shared endpoint.

> Serving, Kubernetes, monitoring and MLOps basics were covered in Phase 1, so these modules are trimmed to the LLM and GPU parts.

---

## Your 7 missions

<div class="course-map">
  <div class="course-phase">
    <span class="cp-num">Mission 1</span>
    <strong>Serve an LLM fast and cheap</strong>
    <span class="cp-desc"><em>Hire the star chef and price the menu.</em> Serve an open model with vLLM, then quantize, batch and cache until cost per million tokens drops, and prove it with TTFT and goodput numbers.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-07-gpu-computing/README.md">GPU computing</a> · <a href="lessons/mod-10-llm-infrastructure/README.md">LLM infrastructure</a> · <a href="lessons/mod-08-monitoring-observability/README.md">Observability</a></span>
    <a class="cp-foot" href="projects/project-101-llm-serving-platform/arena.md">Build: Project 101 Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 2</span>
    <strong>Teach it your domain</strong>
    <span class="cp-desc"><em>Train the chef on your house recipes.</em> Fine-tune a small code model with LoRA/QLoRA to write safe SQL, and show with an execution-based eval that it beats the base model.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-05-data-pipelines/README.md">Data quality</a> · <a href="lessons/mod-06-mlops/README.md">MLOps</a> · <a href="lessons/mod-10-llm-infrastructure/05-llm-fine-tuning-infrastructure.md">Fine-tuning</a> · <a href="lessons/mod-10-llm-infrastructure/10-text-to-sql-and-execution-eval.md">Text-to-SQL eval</a></span>
    <a class="cp-foot" href="projects/project-102-text-to-sql-finetuning/README.md">Build: Project 102 Text-to-SQL Fine-Tuning <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 3</span>
    <strong>Give it the right facts</strong>
    <span class="cp-desc"><em>Stock the pantry and find things fast.</em> Chunk, embed and index documents, add hybrid search and a reranker, and measure recall@k.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-10-llm-infrastructure/03-rag-systems.md">RAG systems</a> · <a href="lessons/mod-10-llm-infrastructure/04-vector-databases.md">Vector databases</a></span>
    <a class="cp-foot" href="projects/project-103-rag-vector-search/README.md">Build: Project 103 RAG &amp; Vector Search <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 4</span>
    <strong>Share it across teams</strong>
    <span class="cp-desc"><em>One kitchen, many restaurants.</em> Put a gateway in front of your models with routing, per-tenant keys, rate limits, caching and a bill per team.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-10-llm-infrastructure/07-llm-platform-architecture.md">Platform architecture</a> · <a href="lessons/mod-10-llm-infrastructure/09-production-llm-best-practices.md">Production best practices</a></span>
    <a class="cp-foot" href="projects/project-104-llm-gateway-multitenant/arena.md">Build: Project 104 Arena <em>Play →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 5</span>
    <strong>Scale it on a GPU cluster</strong>
    <span class="cp-desc"><em>Light more stoves when the queue grows, turn them off when it's quiet.</em> Run vLLM on Kubernetes with GPU scheduling, autoscale on queue depth, survive spot interruptions, all built with Terraform.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-02-cloud-computing/README.md">Cloud</a> · <a href="lessons/mod-03-containerization/README.md">GPU Docker</a> · <a href="lessons/mod-04-kubernetes/README.md">Kubernetes for GPUs</a> · <a href="lessons/mod-09-infrastructure-as-code/README.md">Terraform</a></span>
    <a class="cp-foot" href="projects/project-105-gpu-cluster-autoscaling/README.md">Build: Project 105 GPU Cluster &amp; Autoscaling <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 6 · Capstone 1</span>
    <strong>Ship the Text-to-SQL platform</strong>
    <span class="cp-desc"><em>Open the flagship.</em> Schema retrieval, the fine-tuned model, the gateway, guardrails and monitoring in one product, with a CI gate that fails if accuracy drops.</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-10-llm-infrastructure/08-llm-infrastructure-for-agents.md">LLM infra for agents</a> · everything above</span>
    <a class="cp-foot" href="projects/project-106-text-to-sql-platform/README.md">Build: Project 106 Capstone <em>Open →</em></a>
  </div>
  <div class="course-phase">
    <span class="cp-num">Mission 7 · Final capstone</span>
    <strong>Run one platform for every task</strong>
    <span class="cp-desc"><em>One front door, many kitchens.</em> A router inside your multi-tenant gateway sends each request to the cheapest expert that can handle it: the SQL model, RAG, a small chat model, or an agent. Prove it with cost and quality against "always use the big model".</span>
    <span class="cp-mods">Learn: <a href="lessons/mod-10-llm-infrastructure/exercises/exercise-08-llm-cost-routing/README.md">Cost routing</a> · every module above</span>
    <a class="cp-foot" href="projects/project-107-llm-routing-platform/arena.md">Build: Project 107 Arena <em>Play →</em></a>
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
- **Phase 2 cheat sheets:**
  - LLM: [vLLM](resources/cheat-sheets/vllm-cheat-sheet.md) · [Serving optimization](resources/cheat-sheets/llm-serving-optimization-cheat-sheet.md) · [RAG & vector DBs](resources/cheat-sheets/rag-vector-db-cheat-sheet.md) · [Fine-tuning & eval](resources/cheat-sheets/llm-fine-tuning-cheat-sheet.md) · [LLM platform](resources/cheat-sheets/llm-platform-cheat-sheet.md)
  - GPU: [GPU ops & sizing](resources/cheat-sheets/gpu-ops-cheat-sheet.md) · [GPU computing](resources/cheat-sheets/gpu-computing-cheat-sheet.md) · [GPU Docker](resources/cheat-sheets/gpu-docker-cheat-sheet.md) · [Kubernetes for GPUs](resources/cheat-sheets/kubernetes-gpu-cheat-sheet.md)
  - Platform: [Cloud for ML](resources/cheat-sheets/cloud-ml-cheat-sheet.md) · [Terraform](resources/cheat-sheets/terraform-cheat-sheet.md) · [Observability](resources/cheat-sheets/observability-cheat-sheet.md) · [MLOps](resources/cheat-sheets/mlops-cheat-sheet.md) · [Data quality](resources/cheat-sheets/data-quality-cheat-sheet.md)
- **Phase 1 cheat sheets:** [Docker](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/docker-cheat-sheet.md) · [Kubernetes](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/kubernetes-cheat-sheet.md) · [Prometheus](../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/resources/cheat-sheets/prometheus-cheat-sheet.md)
