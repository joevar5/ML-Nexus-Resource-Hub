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

## 2. Build Lab

One lab, 4 levels, played on a map: **Ask with PromQL → Trace a request → Watch the model → SLOs that page right**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-observability-build-lab.md"><b>Observability Build Lab: From Green Dashboards to the Real Story</b><span>PromQL rates and quantiles, OpenTelemetry tracing and sampling, drift and delayed-label quality, burn-rate alerts.</span><em>4 levels · ~40 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on PromQL, tracing, model monitoring and SLOs. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 1: [**Project 101: LLM Serving Platform**](../../projects/project-101-llm-serving-platform/arena.md), where you serve an open model with vLLM and cut its cost per million tokens.
