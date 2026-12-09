---
level: Advanced
read: 2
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

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-helm-chart.md"><b>Package an app with Helm</b><span>Turn raw manifests into a chart you can install with one command.</span><em>After lesson 1</em></a></li>
  <li><a href="labs/lab-02-debugging.md"><b>Debug a broken deployment</b><span>Find and fix a deployment that won't come up.</span><em>After lesson 3</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-helm-chart-authoring/README.md"><b>Production-grade Helm chart</b><span>Probes, resources, secrets and values for three environments.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-02-gpu-scheduling/README.md"><b>GPU scheduling patterns</b><span>Taints, tolerations, affinity and GPU sharing on a real cluster.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-monitoring-troubleshooting/README.md"><b>Monitoring and troubleshooting</b><span>Instrument the cluster and work through broken scenarios.</span><em>After lesson 3</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
