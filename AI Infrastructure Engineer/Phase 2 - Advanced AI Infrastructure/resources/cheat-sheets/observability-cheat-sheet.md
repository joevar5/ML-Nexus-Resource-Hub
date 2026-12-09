---
deck: infra/p2-observability.deck.json
read: 6
---

# Observability for AI Cheat Sheet

Quick reference for metrics, distributed tracing, ML model monitoring, SLOs and keeping observability affordable. Covers Module 08. Assumes the Phase 1 Prometheus cheat sheet.

## Mental Model

- **Metrics** tell you something is wrong. **Traces** tell you where. **Logs** tell you why.
- **Model metrics** tell you whether the answers got worse, even when the service looks healthy.
- Put the **trace_id** in every log line so the three connect.
- **Alert on what users feel** (errors, latency, quality), not on every resource spike.

## Prometheus for AI Workloads

```promql
# Error rate
sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))

# p95 latency per route
histogram_quantile(0.95, sum by (le, route) (rate(request_duration_seconds_bucket[5m])))

# Predictions per second per model version
sum by (model_version) (rate(predictions_total[5m]))

# GPU
avg by (pod) (DCGM_FI_DEV_GPU_UTIL)
max by (pod) (DCGM_FI_DEV_FB_USED)

# LLM serving (vLLM)
sum(vllm:num_requests_waiting)
histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
sum by (model_name) (rate(vllm:generation_tokens_total[5m]))

# Disk will fill in 24 h
predict_linear(node_filesystem_avail_bytes{mountpoint="/data"}[6h], 24 * 3600) < 0
```

## Distributed Tracing (OpenTelemetry)

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp opentelemetry-instrumentation-fastapi
```

```python
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

provider = TracerProvider(
    resource=Resource.create({"service.name": "rag-api"}),
    sampler=ParentBased(TraceIdRatioBased(0.1)),          # keep 10%
)
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint="otel-collector:4317", insecure=True)))
trace.set_tracer_provider(provider)
FastAPIInstrumentor.instrument_app(app)

tracer = trace.get_tracer(__name__)

@app.post("/ask")
def ask(q: Question):
    with tracer.start_as_current_span("retrieve") as span:
        docs = search(q.text)
        span.set_attribute("retrieval.k", len(docs))
    with tracer.start_as_current_span("llm.generate") as span:
        out = llm(q.text, docs)
        span.set_attribute("gen_ai.request.model", out.model)
        span.set_attribute("gen_ai.usage.input_tokens", out.usage.prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", out.usage.completion_tokens)
    return out
```

```bash
# Jaeger all-in-one for local testing (UI on :16686, OTLP on :4317)
docker run -d -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one:latest
```

| Term | Meaning |
|---|---|
| Trace | One request's full journey |
| Span | One timed step (name, start, end, attributes, parent) |
| Context propagation | `traceparent` header carries the trace between services |
| Collector | Receives, batches, samples and forwards telemetry |
| Head sampling | Decide at the start (cheap) |
| Tail sampling | Decide at the end (keep all errors and slow traces) |

## Structured Logs

```python
import logging, json
from opentelemetry import trace

class JsonFormatter(logging.Formatter):
    def format(self, r):
        ctx = trace.get_current_span().get_span_context()
        return json.dumps({"ts": self.formatTime(r), "level": r.levelname, "msg": r.getMessage(),
                           "trace_id": format(ctx.trace_id, "032x"), "service": "rag-api"})
```

## ML Model Monitoring

| Signal | Needs labels? | Catches |
|---|---|---|
| Input feature drift (PSI, KS, chi-square) | No | Upstream data changes |
| Prediction distribution shift | No | Model or input changes |
| Missing / out-of-range features | No | Broken pipelines |
| Accuracy, F1, AUC, RMSE | Yes (delayed) | Real quality loss |
| Metrics by segment | Yes | Fairness and slice regressions |
| Feature importance drift (SHAP) | No | Behaviour changes |
| LLM: eval score on sampled traffic | Judge / rules | Answer quality |
| LLM: refusals, empty answers, SQL errors | No | Breakages |

```python
PREDICTIONS = Counter("predictions_total", "Predictions", ["model_version", "label"])
SCORE = Histogram("prediction_score", "Model score", ["model_version"], buckets=[i / 10 for i in range(11)])
DRIFT = Gauge("feature_psi", "PSI vs training", ["feature"])
```

Log a **prediction ID** with every prediction so you can join labels later.

## SLOs & Alerts

| Term | Meaning | Example |
|---|---|---|
| SLI | What you measure | % of requests < 1 s and not 5xx |
| SLO | Internal target | 99.5% over 30 days |
| SLA | Contract | 99% or credits |
| Error budget | 1 − SLO | 0.5% ≈ 3.6 h/month |

```yaml
groups:
  - name: rag-api-slo
    rules:
      - alert: ErrorBudgetFastBurn
        expr: |
          (sum(rate(http_requests_total{status=~"5.."}[1h])) / sum(rate(http_requests_total[1h]))) > (14.4 * 0.005)
          and
          (sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))) > (14.4 * 0.005)
        labels: { severity: page }
        annotations:
          summary: "Burning the 30-day error budget 14x too fast"
          runbook_url: "https://runbooks/rag-api/errors"
      - alert: FeatureDrift
        expr: max(feature_psi) > 0.2
        for: 1h
        labels: { severity: ticket }
```

**Page on symptoms** (errors, latency, quality). **Ticket on causes** (disk 80%, drift).

## Keeping It Affordable

| Lever | Practice |
|---|---|
| Cardinality | No `user_id` / `request_id` labels; drop unused labels |
| Find hot metrics | `topk(10, count by (__name__)({__name__=~".+"}))` |
| Log sampling | All errors, a fraction of successes; no debug in prod |
| Trace sampling | 1–10% head, or tail sampling for errors/slow |
| Retention | Raw 15 days; downsampled long-term |
| Recording rules | Pre-compute expensive dashboard queries |
| LLM text | Sample, redact PII, short retention |

## Monitor the Monitors

- Alert if Prometheus targets are **down** (`up == 0`).
- Alert if **no data** arrives (`absent(...)`).
- Run **Alertmanager in HA**; test the pager path.

## Common Gotchas

- **No trace_id in logs:** the pillars don't connect.
- **Averages:** use p95/p99.
- **Alerting on every cause:** alert fatigue.
- **Healthy service, bad answers:** add model and LLM quality signals.
- **High-cardinality labels:** slow, expensive Prometheus.

## See Also

- Lessons: [Prometheus](../../lessons/mod-08-monitoring-observability/01-prometheus-metrics.md) · [Tracing](../../lessons/mod-08-monitoring-observability/02-distributed-tracing.md) · [ML observability](../../lessons/mod-08-monitoring-observability/03-ml-model-observability.md) · [Best practices](../../lessons/mod-08-monitoring-observability/04-best-practices-culture.md)
- OpenTelemetry Python: https://opentelemetry.io/docs/languages/python/
- Google SRE workbook (burn rates): https://sre.google/workbook/alerting-on-slos/
