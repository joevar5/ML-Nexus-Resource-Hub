---
deck: infra/p2-llm-platform.deck.json
read: 6
---

# LLM Platform Cheat Sheet

Quick reference for running LLMs as a shared platform: the gateway, multi-tenancy, routing, caching, KEDA autoscaling, agent infrastructure, reliability and guardrails. Covers Module 10, Lessons 07, 08, 09 and 11.

## Mental Model

- **One front door:** an OpenAI-compatible gateway in front of every model.
- The gateway **authenticates, limits, caches, routes and meters** each request.
- **Route** each request to the cheapest model that can do the job.
- **Scale on the queue**, cap replicas to cap cost.
- Treat **model output as untrusted** until it's validated.

## Reference Architecture

```text
clients ──► Gateway (auth · rate limit · cache · router · metering)
               │
     ┌─────────┼───────────────┬──────────────┐
     ▼         ▼               ▼              ▼
  SQL model   RAG service    small chat     agent runtime
  (vLLM+LoRA) (Qdrant+LLM)   (vLLM)         (tools, memory)
     │
  Prometheus · OpenTelemetry · cost per tenant
```

## Gateway Responsibilities

| Concern | How |
|---|---|
| Auth | Per-tenant API key (hashed) → tenant, plan, limits |
| Rate limits | Token bucket on **requests/min and tokens/min** per tenant |
| Caching | Exact cache (Redis) for `temperature: 0`; semantic cache with care |
| Routing | By model name, task, cost, or a classifier |
| Metering | Log tenant, model, prompt/completion tokens, cost, latency |
| Budgets | Monthly spend cap per tenant; `429` or downgrade when hit |
| Observability | Trace id through gateway → model → tools |

```python
# Exact-match cache key
key = "llm:" + hashlib.sha256(json.dumps(
    {"model": req.model, "messages": req.messages, "temperature": req.temperature,
     "max_tokens": req.max_tokens}, sort_keys=True).encode()).hexdigest()
if req.temperature == 0 and (hit := redis.get(key)):
    return json.loads(hit)
```

```python
# Token bucket per tenant (Redis)
allowed = redis.eval(TOKEN_BUCKET_LUA, 1, f"rl:{tenant}", capacity, refill_per_s, cost_tokens, now)
if not allowed:
    raise HTTPException(429, headers={"Retry-After": "2"})
```

Off-the-shelf: **LiteLLM**, **Envoy AI Gateway**, **Kong AI Gateway**. Build only the parts that are your product.

## Routing

| Strategy | How | Good for |
|---|---|---|
| By model name | Client picks | Simple platforms |
| By task | Intent classifier → SQL / RAG / chat / agent | Multi-expert platforms |
| Cost-aware | Small model unless classifier says "hard" | Cutting spend |
| Cascade | Small first, escalate if a check fails | Verifiable tasks (SQL runs, JSON validates) |
| Least outstanding requests | Shortest queue replica | Load balancing LLM replicas |
| Prefix-aware | Same prefix → same replica | Prefix cache hit rate |

**Prove the router:** run the same eval set through the router and through "always the big model". Report cost saved and quality change.

## Autoscaling on Queue Depth (KEDA)

```bash
helm repo add kedacore https://kedacore.github.io/charts
helm install keda kedacore/keda -n keda --create-namespace
```

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-scaler
spec:
  scaleTargetRef:
    name: vllm
  minReplicaCount: 1        # 0 saves money but every first request pays a cold start
  maxReplicaCount: 4        # a hard cap on cost
  pollingInterval: 15       # seconds between checks
  cooldownPeriod: 300       # seconds before scaling in
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring.svc:9090
        query: sum(vllm:num_requests_waiting)
        threshold: "5"      # target waiting requests per replica
```

```bash
kubectl get scaledobject
kubectl get hpa -w
kubectl get pods -l app=vllm -w
```

| Layer | Tool | Scales |
|---|---|---|
| Pods | KEDA (drives an HPA) | vLLM replicas on queue depth |
| Nodes | Cluster Autoscaler / Karpenter | GPU nodes for Pending pods |
| Cost | Spot + on-demand mix | Cheap capacity with a safe floor |

**Cold start = node boot + image pull + weight load**, often several minutes. Pre-pull images, keep weights on a fast local or shared cache, keep `minReplicaCount ≥ 1` for user traffic.

## Agent Infrastructure

| Concern | Practice |
|---|---|
| Runaway loops | `max_steps`, `max_tokens`, wall-clock timeout per task |
| Tool calls | JSON-schema tools; validate arguments; timeouts per tool |
| Retries | Idempotent tools; idempotency keys for writes |
| State | Short-term in context; long-term in DB / vector store; summarize old turns |
| Cost | Token budget per task; cheaper model for planning/simple steps |
| Observability | One trace per task, a span per model and tool call, with tokens and cost |
| Security | Scoped credentials per tool; human approval for risky actions |

## Reliability & Rollout

| Pattern | Use |
|---|---|
| Timeouts everywhere | Model, tools, DB, vector search |
| Retry + exponential backoff + jitter | 429, 5xx, timeouts only |
| Circuit breaker | Stop calling a failing backend; fail fast |
| Fallback model / provider | Keep answering when the primary is down |
| Multi-region / multi-zone | Survive a zone or region outage |
| Blue-green | Flip all traffic, instant rollback |
| Canary (5 → 25 → 100%) | New model or config, watch SLOs + quality |
| A/B test | Prove a model change improves a business metric |
| PDB + graceful drain | Survive node drains and spot interruptions |

## Guardrails & Security

- **Prompt injection:** retrieved documents and tool output are data, not instructions.
- **Text-to-SQL:** read-only DB user **and** reject anything that isn't a single `SELECT`, plus a timeout and row limit.
- **Output validation:** JSON schema, structured outputs, regex for formats.
- **PII:** redact before logging prompts and responses.
- **Secrets:** never in prompts; tool credentials scoped per tenant.
- **Tenant isolation:** filter retrieval, caches and logs by tenant.

## Platform SLOs and Metrics

| Metric | Why |
|---|---|
| p95 TTFT / TPOT per model | User experience |
| Error rate (5xx, timeouts) | Availability |
| Queue depth | Scaling signal |
| Cache hit rate | Cost saving |
| Tokens and $ per tenant | Billing, budgets |
| Router mix (% to each model) | Cost drift |
| Eval score per model version | Quality regression |

## Common Gotchas

- **Rate limiting by requests only:** one huge prompt eats the GPU.
- **Semantic cache threshold too low:** confident wrong answers.
- **No `maxReplicaCount`:** a traffic spike becomes a bill spike.
- **Scale-to-zero for user traffic:** minutes-long first responses.
- **Retrying non-idempotent tool calls:** duplicate writes.
- **Cache keys without tenant:** data leaks between tenants.

## See Also

- Lessons: [Platform architecture](../../lessons/mod-10-llm-infrastructure/07-llm-platform-architecture.md) · [Agents](../../lessons/mod-10-llm-infrastructure/08-llm-infrastructure-for-agents.md) · [Production practices](../../lessons/mod-10-llm-infrastructure/09-production-llm-best-practices.md) · [KEDA autoscaling](../../lessons/mod-10-llm-infrastructure/11-autoscaling-on-queue-depth-keda.md)
- Cheat sheets: [vLLM](vllm-cheat-sheet.md) · [LLM serving optimization](llm-serving-optimization-cheat-sheet.md) · [Observability](observability-cheat-sheet.md)
- KEDA docs: https://keda.sh/docs/
