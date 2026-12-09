---
level: Intermediate
read: 2
scenes: infra/mod-03-containerization.scenes.json
knows:
  - how to build and run a Docker image (Phase 1)
  - what a GPU and CUDA are, roughly
---

# GPU Docker

**Why this module.** A normal Docker container can't see the GPU, and a PyTorch image built against the wrong CUDA version fails only when it reaches the GPU node. This module covers the one thing Phase 1 didn't: containers that use NVIDIA GPUs reliably.

**By the end you can:**

- Give a container access to the GPU with the NVIDIA Container Toolkit
- Pick a CUDA base image that matches your driver and framework
- Build a small GPU image for training or serving
- Check GPU memory and utilization from inside a container

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-gpu-docker.md"><b>GPU support in Docker</b><span>NVIDIA Container Toolkit, CUDA base images, building GPU images, GPU allocation and monitoring.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 4 levels, played on a map: **See the GPU → Build the image → Run and watch → Scale and ship**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-containers-build-lab.md"><b>GPU Containers Build Lab: From No GPU to Four</b><span>Container Toolkit, CUDA versions, multi-stage images, shared memory, GPU metrics and multi-GPU training.</span><em>4 levels · ~35 min</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
