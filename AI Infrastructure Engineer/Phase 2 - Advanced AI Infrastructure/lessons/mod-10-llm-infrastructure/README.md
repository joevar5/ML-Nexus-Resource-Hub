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

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-vllm-deployment.md"><b>Deploy an LLM with vLLM</b><span>Serve a model and call it like OpenAI.</span><em>After lesson 2</em></a></li>
  <li><a href="labs/lab-05-streaming-responses.md"><b>Streaming responses</b><span>Stream tokens to the client as they are generated.</span><em>After lesson 2</em></a></li>
  <li><a href="labs/lab-02-rag-pipeline.md"><b>RAG pipeline end to end</b><span>Chunk, embed, retrieve and answer.</span><em>After lesson 3</em></a></li>
  <li><a href="labs/lab-03-vector-db-qdrant.md"><b>Stand up Qdrant</b><span>Run a vector database and query it.</span><em>After lesson 4</em></a></li>
  <li><a href="labs/lab-04-lora-finetune.md"><b>LoRA fine-tune a small model</b><span>Your first adapter, trained and merged.</span><em>After lesson 5</em></a></li>
  <li><a href="labs/lab-08-multi-model-serving.md"><b>Multi-model serving with routing</b><span>Send each request to the right model.</span><em>After lesson 7</em></a></li>
  <li><a href="labs/lab-06-cost-monitoring.md"><b>Cost tracking and budget alerts</b><span>Know what every request costs.</span><em>After lesson 9</em></a></li>
  <li><a href="labs/lab-07-prompt-injection-defense.md"><b>Prompt-injection defenses</b><span>Block attacks before they reach the model.</span><em>After lesson 9</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-03-vllm-deep-dive/README.md"><b>vLLM deep dive</b><span>Tune the scheduler and measure throughput.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-01-production-llm-serving/README.md"><b>Production LLM serving</b><span>vLLM on Kubernetes, ready for traffic.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-02-production-rag-system/README.md"><b>Production RAG system</b><span>A RAG service with evaluation.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-14-hybrid-retrieval-reranking/README.md"><b>Hybrid retrieval and reranking</b><span>Keyword + vector search with a reranker.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-04-vector-db-benchmarking/README.md"><b>Vector database benchmarking</b><span>Recall vs latency across index settings.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-05-finetuning-at-scale/README.md"><b>Fine-tuning at scale</b><span>LoRA, QLoRA and multi-GPU runs.</span><em>After lesson 5</em></a></li>
  <li><a href="exercises/exercise-06-inference-optimization-llm/README.md"><b>Inference optimization</b><span>Quantize, batch and cache, then measure.</span><em>After lesson 6</em></a></li>
  <li><a href="exercises/exercise-13-semantic-caching/README.md"><b>Semantic caching</b><span>Reuse answers for similar questions.</span><em>After lesson 6</em></a></li>
  <li><a href="exercises/exercise-07-multi-tenant-llm-platform/README.md"><b>Multi-tenant platform</b><span>Keys, quotas and per-tenant billing.</span><em>After lesson 7</em></a></li>
  <li><a href="exercises/exercise-08-llm-cost-routing/README.md"><b>Cost-aware routing</b><span>Send easy prompts to cheap models.</span><em>After lesson 7</em></a></li>
  <li><a href="exercises/exercise-09-llm-observability/README.md"><b>LLM observability</b><span>TTFT, tokens and traces on a dashboard.</span><em>After lesson 9</em></a></li>
  <li><a href="exercises/exercise-10-prompt-management/README.md"><b>Prompt management</b><span>Version and roll out prompts like code.</span><em>After lesson 9</em></a></li>
  <li><a href="exercises/exercise-11-llm-guardrails/README.md"><b>Guardrails</b><span>Filter unsafe input and output.</span><em>After lesson 9</em></a></li>
  <li><a href="exercises/exercise-12-llm-evaluation-harness/README.md"><b>Evaluation harness</b><span>Score a model automatically on every change.</span><em>After lesson 10</em></a></li>
</ol>

---

## 4. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions across serving, RAG, fine-tuning and platforms. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
