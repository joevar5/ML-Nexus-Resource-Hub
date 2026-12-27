---
level: Beginner
read: 2
scenes: infra/mod-006-kubernetes-intro.scenes.json
knows:
  - how to build and run a Docker container
  - how to run commands in a terminal
---

# Kubernetes Introduction

**Why this module.** One container on one machine is easy. Ten copies of your model API across five servers, restarting when they crash and scaling when traffic spikes, is not. Kubernetes runs your containers for you: you describe what you want, and it keeps the cluster that way.

**By the end you can:**

- Explain how a cluster is built: the control plane, worker nodes and the objects you ask it to run
- Deploy an app with Pods, Deployments and Services, and update it without downtime
- Configure apps with ConfigMaps and Secrets, and keep data with persistent storage
- Package and install apps with Helm charts
- Debug a broken workload with `kubectl`: logs, events, `exec` and resource checks

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/00-set-up-a-local-cluster.md"><b>Set up a cluster on your laptop</b><span>Free, needs only Docker, and one command deletes it.</span><em>Set up · 15 min</em></a></li>
  <li><a href="lecture-notes/01-k8s-architecture.md"><b>Kubernetes architecture</b><span>What Kubernetes is, control plane and worker nodes, objects and the API, cluster networking.</span><em>Watch it</em></a></li>
  <li><a href="lecture-notes/02-deploying-apps.md"><b>Deploying applications</b><span>Pods, ReplicaSets, Deployments, Services, ConfigMaps and Secrets.</span></a></li>
  <li><a href="lecture-notes/03-helm.md"><b>Helm package management</b><span>Why Helm, how it works, using charts, and writing your own templates.</span></a></li>
  <li><a href="lecture-notes/04-k8s-operations.md"><b>Kubernetes operations</b><span><code>kubectl</code> essentials, debugging Pods, logs and events, resource monitoring, common failures.</span></a></li>
</ol>

---

## 2. Practice

Hands-on exercises on your [local cluster](lecture-notes/00-set-up-a-local-cluster.md). Do them after the lesson they build on.

<ol class="step-list">
  <li><a href="exercises/exercise-01-first-deployment.md"><b>First deployment</b><span>Deploy, expose and scale your first app.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-05-configmaps-secrets.md"><b>ConfigMaps and Secrets</b><span>Move config and credentials out of the image.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-04-statefulsets-storage.md"><b>StatefulSets and storage</b><span>Run stateful apps and keep data across restarts.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-06-ingress-load-balancing.md"><b>Ingress and load balancing</b><span>Route outside traffic to your services.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-02-helm-chart.md"><b>Create a Helm chart</b><span>Package an app so it installs with one command.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-03-debugging.md"><b>Debugging Kubernetes</b><span>Find and fix broken Pods and Deployments.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-07-ml-workloads.md"><b>ML workloads on Kubernetes</b><span>Put it together: serve a model on the cluster.</span><em>Capstone</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-006-quiz.md"><b>Module quiz</b><span>25 questions on everything above. Pass mark 80%. Already know Kubernetes? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Kubernetes cheat sheet](../../resources/cheat-sheets/kubernetes-cheat-sheet.md): the `kubectl` commands from this module on one page.
- [Recommended reading](resources/recommended-reading.md): docs and articles to go deeper.

## What this module unlocks

Kubernetes builds on [Docker](../mod-005-docker-containers/README.md) and prepares you for the next project: [**Kubernetes Model Serving**](../../projects/project-02-kubernetes-serving/arena.md), where you deploy, scale and monitor a model API on a cluster.
