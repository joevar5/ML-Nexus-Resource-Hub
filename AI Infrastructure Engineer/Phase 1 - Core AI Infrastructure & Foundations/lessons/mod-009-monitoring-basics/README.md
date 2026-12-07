---
level: Intermediate
read: 2
scenes: infra/mod-009-monitoring-basics.scenes.json
knows:
  - how to run a FastAPI service in Docker (Mission 1)
  - basic Linux: processes, logs, ports
---

# Monitoring and Observability

**Why this module.** A model API that's slow for 40 minutes before a customer complains is a model API nobody trusts. Monitoring tells you *that* something is wrong; observability helps you find *why*. This module gives your service metrics, dashboards, logs and alerts that wake the right person only when users are hurting.

**By the end you can:**

- Instrument a service with the golden signals and set an SLO with an error budget
- Run Prometheus with exporters, the Pushgateway, PromQL and recording rules
- Build Grafana dashboards on-call can read in seconds, provisioned from git
- Ship structured logs to Loki and search one request across services
- Page on SLO burn rate, route with Alertmanager, and catch model drift and stale pipelines

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/lecture-01-observability-fundamentals.md"><b>Observability fundamentals</b><span>Metrics, logs and traces, golden signals, SLIs, SLOs and error budgets.</span></a></li>
  <li><a href="lecture-notes/lecture-02-prometheus-metrics-pipeline.md"><b>Prometheus metrics pipeline</b><span>Pull scraping, exporters, PromQL, recording rules and alert rules.</span></a></li>
  <li><a href="lecture-notes/lecture-03-grafana-dashboards-visualization.md"><b>Grafana dashboards and visualization</b><span>Dashboard layout, panel types, variables, alerting and provisioning.</span></a></li>
  <li><a href="lecture-notes/lecture-04-logging-alerting-ml-monitoring.md"><b>Logging, alerting and ML monitoring</b><span>Structured logs, Loki and ELK, alert routing, incidents and drift.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, five levels, played on a map: **Instrument it → Collect it → See it → Log it → Alert on it**. You make the Mission 1 inference gateway observable, and each level shows what goes dark when you pick the wrong option.

<ol class="step-list">
  <li><a href="build-lab/monitoring-build-lab.md"><b>Monitoring Build Lab: from blind to on-call ready</b><span>Metrics, Prometheus, Grafana, Loki, Alertmanager, drift and Airflow monitoring, one level at a time.</span><em>5 levels · ~40 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-monitoring-observability.md"><b>Module quiz</b><span>Already know monitoring? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

Monitoring is the second of two modules for **Mission 2: Watch it in production**, after [Linux](../mod-002-linux-essentials/README.md). Together they prepare you for [**Project 4 Arena: Monitoring & Alerting**](../../projects/project-04-monitoring-alerting/arena.md).
