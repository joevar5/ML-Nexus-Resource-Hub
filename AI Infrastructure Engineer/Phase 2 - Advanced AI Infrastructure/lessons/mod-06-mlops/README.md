---
level: Intermediate
read: 3
scenes: infra/mod-06-mlops.scenes.json
knows:
  - how to train a model in Python
  - Git and CI basics (Phase 1)
---

# MLOps

**Why this module.** You'll run dozens of fine-tuning jobs in Project 102. Without tracking, you won't know which run was best, which data it used, or how to roll back a bad model. This module covers tracking every run, versioning models in a registry and shipping them through CI/CD.

**By the end you can:**

- Log parameters, metrics and artifacts for every run in MLflow
- Version models and promote them through staging to production
- Gate deploys on model tests in a CI/CD pipeline
- Roll out a new model with canary, blue-green or shadow deployments

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-mlflow-experiment-tracking.md"><b>MLflow experiment tracking</b><span>MLflow architecture, logging and organizing runs, comparing them in the UI.</span></a></li>
  <li><a href="02-model-registry-versioning.md"><b>Model registry and versioning</b><span>Registering models, versions, approval workflows and lineage.</span></a></li>
  <li><a href="03-cicd-ml-models.md"><b>CI/CD for ML models</b><span>Automated model tests, pipelines, rollbacks and monitoring.</span></a></li>
  <li><a href="04-model-deployment-strategies.md"><b>Deployment strategies</b><span>Real-time, batch and multi-model serving, and how to scale them.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 4 levels, played on a map: **Track experiments → Register and promote → Automate with CI/CD → Roll it out**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-mlops-build-lab.md"><b>MLOps Build Lab: From Lost Notebook to Safe Rollout</b><span>MLflow tracking, the model registry, aliases and approval, CI gates against the champion, canary and shadow rollouts.</span><em>4 levels · ~40 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on tracking, registry, CI/CD and deployment. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 2: [**Project 102: Text-to-SQL Fine-Tuning**](../../projects/project-102-text-to-sql-finetuning/README.md), where you fine-tune a model to write safe SQL and prove it beats the base model.
