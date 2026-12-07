---
sim: infra/project-04-arena.sim.json
level: Intermediate
---

# Project 4 Arena

**What you ship.** A monitoring stack for your Project 1 API: Prometheus and Node Exporter for metrics, Grafana dashboards for SLOs, the model and drift, the ELK stack (Filebeat, Logstash, Elasticsearch, Kibana) for logs, and Alertmanager with runbooks for alerts. Each Arena level is one milestone: play it, then build it for real.

## Build it for real

```bash
cp .env.example .env
docker compose -f docker/docker-compose.yml up -d
open http://localhost:9090/targets     # Prometheus: every target UP
open http://localhost:3000             # Grafana: sli-slo, ml-overview, ml-drift
open http://localhost:5601             # Kibana: model-api-* logs
open http://localhost:9093             # Alertmanager
pytest tests/                          # metrics tests
```

The files are stubs with `TODO` comments: `src/instrumentation.py` and `src/custom_metrics.py` (metrics and drift), `prometheus/prometheus.yml` and `alerts.yml`, `alertmanager/alertmanager.yml`, `elasticsearch/logstash.conf`, the Grafana dashboards and the `runbooks/`. The Arena's file panel shows where each one ends up.

**Targets from the spec:** availability 99.9% (43.2 min/month), p95 < 200 ms, errors < 1%, model accuracy > 90%, drift score < 0.5.

## Grade yourself

Score your work with the [monitoring project rubric](../../assessments/rubrics/project-rubrics.md#project-2-model-deployment-with-monitoring) (numbered Project 2 there): functionality 40, code quality 25, documentation 20, best practices 15. **75% passes.**

**Finished?** Mission 2 is complete. In Mission 3 you run this API on [Kubernetes](../../lessons/mod-006-kubernetes-intro/README.md), with replicas, autoscaling and health checks.
