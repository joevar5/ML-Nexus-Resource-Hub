---
level: Intermediate
read: 3
scenes: infra/mod-08-monitoring-observability.scenes.json
knows:
  - Prometheus and Grafana basics (Phase 1)
  - how a model API handles a request
---

# Observability

**Why this module.** Phase 1 added metrics and alerts. An LLM service needs more: time to first token, tokens per second, GPU memory, a trace across retrieval and generation, and SLOs that say when slow is too slow. This module takes you from simple dashboards to real observability.

**By the end you can:**

- Write PromQL for rates, percentiles and recording rules
- Trace a request across services with OpenTelemetry, Jaeger or Tempo
- Monitor model quality and data drift, not just uptime
- Set SLOs and error budgets, and run a blameless postmortem

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-prometheus-metrics.md"><b>Prometheus metrics</b><span>Architecture, PromQL, instrumenting Python, exporters and recording rules.</span></a></li>
  <li><a href="02-distributed-tracing.md"><b>Distributed tracing</b><span>OpenTelemetry, Jaeger, Tempo and linking traces with logs and metrics.</span></a></li>
  <li><a href="03-ml-model-observability.md"><b>ML model observability</b><span>Model metrics, drift, training pipelines, explainability and fairness.</span></a></li>
  <li><a href="04-best-practices-culture.md"><b>Best practices and culture</b><span>Cost-effective observability, incident response and postmortems.</span></a></li>
</ol>

---

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-prometheus-instrumentation.md"><b>Instrument a Python service</b><span>Expose metrics and query them with PromQL.</span><em>After lesson 1</em></a></li>
  <li><a href="labs/lab-02-distributed-tracing.md"><b>Tracing with OpenTelemetry and Jaeger</b><span>Follow one request through several services.</span><em>After lesson 2</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-promql-deep-dive/README.md"><b>PromQL deep dive</b><span>Answer real questions about a service with PromQL.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-02-distributed-tracing-otel/README.md"><b>Distributed tracing with OTel</b><span>Find the slow span in a multi-service request.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-ml-model-monitoring/README.md"><b>Model monitoring and drift</b><span>Detect drift and alert on it.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-04-slo-and-error-budgets/README.md"><b>SLOs and error budgets</b><span>Define SLIs, SLOs and burn-rate alerts.</span><em>After lesson 4</em></a></li>
</ol>

---

## 4. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on PromQL, tracing, model monitoring and SLOs. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
