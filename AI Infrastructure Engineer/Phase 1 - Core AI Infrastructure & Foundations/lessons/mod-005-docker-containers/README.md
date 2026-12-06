---
level: Beginner
read: 2
scenes: infra/mod-005-docker-containers.scenes.json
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

## 2. Build Lab

One lab, six levels, played on a map: **Run it → Build it → Connect it → Persist it → Compose it → Ship it**. Each level asks you to make the decisions a real deployment needs, and shows what breaks when you get one wrong.

<ol class="step-list">
  <li><a href="build-lab/docker-build-lab.md"><b>Docker Build Lab: from laptop to production</b><span>Run, build, network, persist, compose and ship an ML API, one level at a time.</span><em>6 levels · ~35 min</em></a></li>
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
