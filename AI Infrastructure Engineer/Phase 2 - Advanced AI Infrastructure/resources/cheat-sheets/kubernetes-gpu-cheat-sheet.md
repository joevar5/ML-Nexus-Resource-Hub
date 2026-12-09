---
deck: infra/p2-k8s-gpu.deck.json
read: 6
---

# Kubernetes for GPUs Cheat Sheet

Quick reference for Helm, GPU scheduling and debugging ML workloads on Kubernetes. Covers Module 04. Assumes the Phase 1 Kubernetes cheat sheet.

## Mental Model

- **Helm** packages your manifests: chart = templates, values = settings, release = one install.
- **GPU Operator** makes GPUs show up as `nvidia.com/gpu` on each node.
- A pod **requests** GPUs, **tolerates** the GPU taint, and **selects** a GPU model.
- When it doesn't run, **`kubectl describe`** tells you why.

## Helm

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm search repo vllm

helm create model-api                                    # scaffold a chart
helm lint ./model-api
helm template ./model-api -f values-prod.yaml            # render, don't install
helm upgrade --install model-api ./model-api -n ml --create-namespace -f values-prod.yaml
helm upgrade model-api ./model-api --set image.tag=v1.3.0
helm list -n ml
helm history model-api -n ml
helm rollback model-api 3 -n ml
helm uninstall model-api -n ml
```

### Chart layout

```text
model-api/
├── Chart.yaml          # name, version, appVersion
├── values.yaml         # defaults
└── templates/
    ├── deployment.yaml
    ├── service.yaml
    ├── _helpers.tpl    # named templates
    └── NOTES.txt
```

### Template snippets

```yaml
image: "{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}"
resources:
  {{- toYaml .Values.resources | nindent 12 }}
{{- if .Values.gpu.enabled }}
tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
{{- end }}
```

## GPU Operator

```bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia && helm repo update
helm install gpu-operator nvidia/gpu-operator -n gpu-operator --create-namespace
# Managed node images with drivers already installed:
#   --set driver.enabled=false

kubectl get pods -n gpu-operator
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu
kubectl get nodes -L nvidia.com/gpu.product
```

What it installs: **driver**, **container toolkit**, **device plugin**, **GPU Feature Discovery** (labels), **DCGM exporter** (metrics), **MIG manager**.

## Scheduling a GPU Pod

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: vllm, namespace: ml }
spec:
  replicas: 1
  selector: { matchLabels: { app: vllm } }
  template:
    metadata: { labels: { app: vllm } }
    spec:
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-A10G
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          args: ["--model", "Qwen/Qwen2.5-1.5B-Instruct"]
          resources:
            limits:
              nvidia.com/gpu: 1
              memory: 24Gi
          readinessProbe:
            httpGet: { path: /health, port: 8000 }
            initialDelaySeconds: 60
          volumeMounts:
            - { name: shm, mountPath: /dev/shm }
      volumes:
        - name: shm
          emptyDir: { medium: Memory, sizeLimit: 8Gi }
```

| Need | Use |
|---|---|
| One whole GPU | `limits: nvidia.com/gpu: 1` |
| Keep CPU pods off GPU nodes | Taint nodes `nvidia.com/gpu=present:NoSchedule` |
| Run on GPU nodes | Matching `tolerations` |
| Specific GPU model | `nodeSelector: nvidia.com/gpu.product` |
| Prefer but don't require | `preferredDuringScheduling…` node affinity |
| Serving beats training | `PriorityClass` with a higher value |
| Training run | `kind: Job` with `backoffLimit` |
| Shared memory for PyTorch | `emptyDir: { medium: Memory }` at `/dev/shm` |

## Sharing a GPU

| Method | Isolation | GPUs | Request |
|---|---|---|---|
| Whole GPU | Full | Any | `nvidia.com/gpu: 1` |
| MIG | Memory + compute | A100, H100 | `nvidia.com/mig-1g.10gb: 1` |
| Time-slicing | None | Any | `nvidia.com/gpu: 1` (one of N replicas) |

## Debugging

```bash
kubectl get pods -n ml -o wide
kubectl describe pod <pod> -n ml               # Events at the bottom
kubectl logs <pod> -n ml -f
kubectl logs <pod> -n ml --previous            # the crash before the restart
kubectl get events -n ml --sort-by=.lastTimestamp
kubectl exec -it <pod> -n ml -- nvidia-smi
kubectl top pod -n ml
kubectl debug -it <pod> --image=busybox --target=vllm
kubectl rollout status deploy/vllm -n ml
kubectl rollout undo deploy/vllm -n ml
```

| Status / message | Likely cause | Fix |
|---|---|---|
| `Insufficient nvidia.com/gpu` | No free GPU | Scale GPU pool, free a GPU |
| `had untolerated taint` | Missing toleration | Add the GPU toleration |
| `ImagePullBackOff` | Bad tag / no pull secret | Check image and `imagePullSecrets` |
| `CrashLoopBackOff` | App crashes at start | `logs --previous` |
| `OOMKilled` (137) | RAM limit too low | Raise `memory` limit |
| Running but not Ready | Model still loading | Longer `initialDelaySeconds`, add a `startupProbe` |

## Logs & Metrics

```bash
helm install kps prometheus-community/kube-prometheus-stack -n monitoring --create-namespace
helm install loki grafana/loki-stack -n monitoring
```

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata: { name: model-api, namespace: ml, labels: { release: kps } }
spec:
  selector: { matchLabels: { app: model-api } }
  endpoints: [{ port: http, path: /metrics, interval: 15s }]
```

| Watch | Query |
|---|---|
| GPU util per pod | `avg by (pod) (DCGM_FI_DEV_GPU_UTIL)` |
| GPU memory used | `DCGM_FI_DEV_FB_USED` |
| Pod restarts | `increase(kube_pod_container_status_restarts_total[1h])` |
| Errors in logs (Loki) | `{namespace="ml"} \|= "error"` |

## Common Gotchas

- **GPUs can't be fractional** in `requests`. Use MIG or time-slicing.
- **Large models load slowly.** Without a `startupProbe`, the liveness probe kills them mid-load.
- **Default `/dev/shm` is 64 MB.** Mount a memory `emptyDir`.
- **The ServiceMonitor label must match** the Prometheus `release` selector.
- **`helm upgrade` with no `-f`** resets values you set before. Keep values in files.

## See Also

- Module 04 lessons: [Helm](../../lessons/mod-04-kubernetes/01-helm-package-manager.md) · [GPU scheduling](../../lessons/mod-04-kubernetes/02-gpu-scheduling.md) · [Troubleshooting](../../lessons/mod-04-kubernetes/03-monitoring-troubleshooting.md)
- GPU Operator: https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/
- Helm docs: https://helm.sh/docs/
