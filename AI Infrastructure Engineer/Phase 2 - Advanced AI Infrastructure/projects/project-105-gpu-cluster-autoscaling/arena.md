---
arena: infra/project-105.arena.json
level: Intermediate to Advanced
---

# Project 105 Arena: GPU Cluster and Autoscaling

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a Kubernetes cluster with at least one GPU node. The brief plans for a few dollars of rented GPU time. You can practise the scaling on a [local cluster](../../../Phase%201%20-%20Core%20AI%20Infrastructure%20%26%20Foundations/lessons/mod-006-kubernetes-intro/lecture-notes/00-set-up-a-local-cluster.md) without a GPU, with a small web app in place of vLLM.

1. Read the [brief](brief/README.md).
2. Deploy vLLM with a GPU request and a readiness check on `/health`.
3. Get `vllm:num_requests_waiting` into Prometheus.
4. Scale on that number with KEDA. [Lesson 11](../../lessons/mod-10-llm-infrastructure/11-autoscaling-on-queue-depth-keda.md) has the config.
5. Run a load test, and note the time at which each new pod starts to answer.
6. Delete a node during the test, as a spot interruption would.
7. Set the GPU nodes back to zero, and check your bill the next day.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Measure | Arena example | Yours |
|---|---|---|
| Time until a new replica answers | 2 min 48 s |  |
| Failed requests when a node disappears | 0 |  |
| Cost: always on vs autoscaled | $2,336 → $738 a month |  |
