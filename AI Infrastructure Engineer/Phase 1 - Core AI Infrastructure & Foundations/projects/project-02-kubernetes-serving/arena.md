---
arena: infra/project-02.arena.json
level: Intermediate
---

# Project 2 Arena: Kubernetes Serving

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop with Docker and a local cluster. [Set up Kubernetes on your laptop](../../lessons/mod-006-kubernetes-intro/lecture-notes/00-set-up-a-local-cluster.md) takes about 15 minutes.

1. Read the [brief](brief/2.0-README.md) and follow the [run guide](brief/2.3-how-to-execute-this-solution-and-host-pods.md).
2. Deploy the API with the manifests, or with the Helm chart.
3. Delete a pod while requests are running, and count the failed ones.
4. Run the [load test](loadtest/README.md) and watch the autoscaler add pods.
5. Release a new version during the load test, then roll it back.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| What you measured | Your number |
|---|---|
| Failed requests while a pod was deleted |  |
| Pods before and during the load test |  |
| p95 latency at your highest load |  |
| Failed requests during the rollout |  |
