---
level: Advanced
read: 2
scenes: infra/mod-04-kubernetes.scenes.json
knows:
  - Pods, Deployments and Services (Phase 1)
  - a GPU Docker image (module 03)
---

# Kubernetes for GPUs

**Why this module.** Phase 1 ran CPU pods. A GPU node costs 20x more, so a GPU sitting idle or a pod stuck in Pending is real money. This module covers packaging with Helm, putting the right pods on the right GPUs, and debugging when they don't start.

**By the end you can:**

- Package a model server as a Helm chart with per-environment values
- Schedule pods onto GPU nodes with the GPU Operator, taints and affinity
- Share a GPU with MIG or time-slicing
- Debug Pending, CrashLoopBackOff and OOMKilled pods with kubectl and Prometheus

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-helm-package-manager.md"><b>Helm package manager</b><span>Charts, templates, per-environment values and publishing charts.</span></a></li>
  <li><a href="02-gpu-scheduling.md"><b>GPU scheduling</b><span>The NVIDIA GPU Operator, GPU requests, node affinity, GPU sharing and utilization.</span></a></li>
  <li><a href="03-monitoring-troubleshooting.md"><b>Monitoring and troubleshooting</b><span>kubectl debugging, logging, Prometheus metrics, alerts and tracing.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 3 levels, played on a map: **Package it → Schedule GPUs → Debug it**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-kubernetes-build-lab.md"><b>Kubernetes Build Lab: Chart It, Place It, Fix It</b><span>Helm values and probes, atomic upgrades, GPU requests, taints, affinity, time-slicing, and debugging broken pods.</span><em>3 levels · ~35 min</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
