---
level: Beginner
read: 2
knows:
  - how to run commands in a terminal
  - basic Python: run a script, install a package with pip
---

# Docker and Containers

**Why this module.** "It works on my machine" is the most common reason a model never reaches users. Docker packages your code, model and libraries into one **image** that runs identically on your laptop, a server or the cloud. Every later mission builds on it.

**By the end you can:**

- Explain what a container is, and how it differs from a virtual machine
- Write a Dockerfile and build a small, fast, secure image
- Run multi-container apps (API + database + cache) with Docker Compose
- Connect containers over networks and keep data in volumes
- Package an ML model for production: health checks, resource limits, multi-stage builds

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-docker-fundamentals.md"><b>Docker fundamentals</b><span>What containers are, containers vs VMs, how Docker is built, your first <code>docker run</code>.</span><em>Watch it</em></a></li>
  <li><a href="lecture-notes/02-dockerfiles-basics.md"><b>Dockerfiles and images</b><span>Dockerfile instructions, image layers, build caching, faster builds.</span></a></li>
  <li><a href="lecture-notes/03-docker-compose.md"><b>Docker Compose</b><span>Describe a whole app in one <code>docker-compose.yml</code>: services, dependencies, env vars.</span></a></li>
  <li><a href="lecture-notes/04-networking-volumes.md"><b>Networking and volumes</b><span>How containers find each other, network drivers, and where data lives.</span></a></li>
  <li><a href="lecture-notes/05-best-practices.md"><b>Best practices for production</b><span>Smaller images, security hardening, health checks, production config.</span></a></li>
  <li><a href="lecture-notes/06-advanced-docker-topics.md"><b>Docker for ML infrastructure</b><span>Multi-stage builds for ML images, CI/CD, performance, where orchestration starts.</span></a></li>
</ol>

---

## 2. Exercises

Hands-on, in your own terminal. Start with 1–3; the rest go deeper.

<ol class="step-list">
  <li><a href="exercises/exercise-01-container-operations.md"><b>Container operations</b><span>Run, stop, inspect and debug containers.</span><em>Beginner · 2–3 h</em></a></li>
  <li><a href="exercises/exercise-02-building-custom-images.md"><b>Build custom images</b><span>Write Dockerfiles for Python and ML apps, then optimise them.</span><em>Beginner · 3–4 h</em></a></li>
  <li><a href="exercises/exercise-03-docker-compose.md"><b>Docker Compose apps</b><span>An API, a database, a cache and an inference service together.</span><em>Intermediate · 3–4 h</em></a></li>
  <li><a href="exercises/exercise-04-networking-scenarios.md"><b>Networking scenarios</b><span>Network drivers, service discovery, DNS and isolation.</span><em>Intermediate · 3–4 h</em></a></li>
  <li><a href="exercises/exercise-05-volume-management.md"><b>Volume management</b><span>Persistent storage, shared data and backups.</span><em>Intermediate · 3–4 h</em></a></li>
  <li><a href="exercises/exercise-06-production-deployment.md"><b>Production deployment</b><span>Security, resource limits, logging and high availability.</span><em>Advanced · 4–5 h</em></a></li>
  <li><a href="exercises/exercise-07-ml-containerization.md"><b>Containerise an ML app</b><span>Training, serving and monitoring, end to end.</span><em>Advanced · 5–6 h</em></a></li>
  <li><a href="exercises/exercise-08-production-ml-deployment.md"><b>Production-ready ML image</b><span>Multi-stage builds, readiness probes, CPU and GPU limits.</span><em>Advanced</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-005-quiz.md"><b>Module quiz</b><span>50 questions on everything above. Pass mark 80%. Already know Docker? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Docker cheat sheet](../../resources/cheat-sheets/docker-cheat-sheet.md): every command from this module on one page.

## What this module unlocks

Docker is the last of four modules for **Mission 1**, after [Python](../mod-001-python-fundamentals/README.md), [ML basics](../mod-004-ml-basics/README.md) and [APIs](../mod-007-apis-web-services/README.md). Together they prepare you for the mission project: [**Simple Model API**](../../projects/project-01-simple-model-api/1.0-README.md), where you serve a real model from a container.
