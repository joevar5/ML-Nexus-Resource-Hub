---
level: Advanced
read: 5
scenes: infra/mod-10-llm-infrastructure.scenes.json
knows:
  - GPU basics (module 07)
  - serving a model as an API (Phase 1)
---

# LLM Infrastructure

**Why this module.** This is the core of Phase 2. A 7B model needs about 14 GB of GPU memory just for its weights, generates one token at a time, and costs money every second the GPU is on. This module covers serving it fast with vLLM, grounding it with retrieval, fine-tuning it cheaply, and running it as a shared platform. Every Phase 2 project uses something from here.

**By the end you can:**

- Serve an open model with vLLM and explain PagedAttention and continuous batching
- Build retrieval with embeddings, a vector database, hybrid search and reranking
- Fine-tune with LoRA/QLoRA and DPO, and score Text-to-SQL by executing the SQL
- Run a multi-tenant platform with routing, caching, rate limits and autoscaling on queue depth

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-introduction-llm-infrastructure.md"><b>Introduction to LLM infrastructure</b><span>Why LLMs are different, hardware needs, serving frameworks and deployment patterns.</span></a></li>
  <li><a href="02-vllm-deployment.md"><b>vLLM deployment</b><span>PagedAttention, continuous batching, the OpenAI-compatible server and tensor parallelism.</span></a></li>
  <li><a href="03-rag-systems.md"><b>RAG systems</b><span>Embeddings, chunking, retrieval and re-ranking, from query to grounded answer.</span></a></li>
  <li><a href="04-vector-databases.md"><b>Vector databases</b><span>Similarity search, indexing and quantization, Qdrant, and hosting choices.</span></a></li>
  <li><a href="05-llm-fine-tuning-infrastructure.md"><b>Fine-tuning infrastructure</b><span>How fine-tuning works and a step-by-step LoRA/QLoRA run.</span></a></li>
  <li><a href="06-llm-serving-optimization.md"><b>Serving optimization</b><span>Quantization, batching and caching, step by step, with numbers.</span></a></li>
  <li><a href="07-llm-platform-architecture.md"><b>Platform architecture</b><span>Multi-model serving, routing, caching, gateways, auth and quotas.</span></a></li>
  <li><a href="08-llm-infrastructure-for-agents.md"><b>Infrastructure for agents</b><span>Tool calling, state, multi-step loops, runaway costs and agent observability.</span></a></li>
  <li><a href="09-production-llm-best-practices.md"><b>Production best practices</b><span>Readiness checklist, HA, disaster recovery, canary and A/B tests.</span></a></li>
  <li><a href="10-text-to-sql-and-execution-eval.md"><b>Text-to-SQL and execution eval</b><span>Score the result, not the text: an execution-based eval.</span></a></li>
  <li><a href="11-autoscaling-on-queue-depth-keda.md"><b>Autoscaling on queue depth</b><span>Scale vLLM on waiting requests, not CPU, with KEDA.</span></a></li>
  <li><a href="12-preference-tuning-dpo.md"><b>Preference tuning with DPO</b><span>Run DPO after SFT. Optional.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 6 levels, played on a map: **Serve it → Make it fast and cheap → Ground it with RAG → Adapt it → Run the platform → Operate it safely**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-llm-build-lab.md"><b>LLM Build Lab: From One Server to a Safe Platform</b><span>vLLM sizing and streaming, prefix caching, quantization, semantic caching, RAG and evals, LoRA/QLoRA, gateways, KEDA, guardrails.</span><em>6 levels · ~65 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions across serving, RAG, fine-tuning and platforms. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
