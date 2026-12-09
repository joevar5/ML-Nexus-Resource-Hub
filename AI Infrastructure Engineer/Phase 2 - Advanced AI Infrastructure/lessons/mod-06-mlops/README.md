---
level: Intermediate
read: 3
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

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-mlflow-tracking.md"><b>MLflow tracking server end to end</b><span>Run a server, log runs and compare them.</span><em>After lesson 1</em></a></li>
  <li><a href="labs/lab-02-model-registry.md"><b>Model registry and promotion</b><span>Register a model and promote it by stage.</span><em>After lesson 2</em></a></li>
  <li><a href="labs/lab-03-cicd-models.md"><b>CI/CD for models with GitHub Actions</b><span>Test and ship a model on every push.</span><em>After lesson 3</em></a></li>
  <li><a href="labs/lab-04-canary-deployment.md"><b>Canary deployment with Argo Rollouts</b><span>Shift traffic to a new model step by step.</span><em>After lesson 4</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-mlflow-tracking-deep-dive/README.md"><b>MLflow tracking deep dive</b><span>Nested runs, autologging and custom metrics.</span><em>After lesson 1</em></a></li>
  <li><a href="exercises/exercise-03-experiment-tracking-mlflow/README.md"><b>Experiment tracking and registry</b><span>Tracking plus registry on one project.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-02-model-registry-promotion/README.md"><b>Registry and promotion workflow</b><span>Approval gates between staging and production.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-04-ci-cd-ml-pipelines/README.md"><b>CI/CD for ML pipelines</b><span>A pipeline that blocks a worse model.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-05-deployment-strategies/README.md"><b>Deployment strategies</b><span>Canary, blue-green and shadow on the same model.</span><em>After lesson 4</em></a></li>
</ol>

---

## 4. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on tracking, registry, CI/CD and deployment. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 2: [**Project 102: Text-to-SQL Fine-Tuning**](../../projects/project-102-text-to-sql-finetuning/README.md), where you fine-tune a model to write safe SQL and prove it beats the base model.
