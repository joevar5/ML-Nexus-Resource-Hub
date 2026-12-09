---
level: Intermediate
read: 3
scenes: infra/mod-09-infrastructure-as-code.scenes.json
knows:
  - the cloud basics from module 02
  - Git and pull requests
---

# Infrastructure as Code

**Why this module.** A GPU cluster built by clicking in a console can't be reviewed, copied or rebuilt in a hurry. Terraform turns it into code: every change is a pull request, every environment is the same, and a lost cluster comes back with one command.

**By the end you can:**

- Write Terraform with providers, variables, outputs and modules
- Keep state remote, locked and encrypted
- Provision a VPC, an EKS cluster with GPU nodes, S3 and IAM from code
- Run plan and apply from CI with policy checks and drift detection

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-terraform-fundamentals.md"><b>Terraform fundamentals</b><span>HCL, providers, data sources, variables and outputs.</span></a></li>
  <li><a href="02-terraform-state-management.md"><b>State management</b><span>Remote state on S3 + DynamoDB, locking, state commands and workspaces.</span></a></li>
  <li><a href="03-building-ai-infrastructure-terraform.md"><b>Building AI infrastructure</b><span>GPU instances, EKS, S3, VPC, security groups and IAM, end to end.</span></a></li>
  <li><a href="04-gitops-iac-cicd.md"><b>GitOps and IaC CI/CD</b><span>PR workflows, IaC tests, Atlantis, policy as code and drift detection.</span></a></li>
  <li><a href="05-security-best-practices.md"><b>Security best practices</b><span>Secrets, state encryption, scanning and least-privilege IAM.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 5 levels, played on a map: **First apply → Share the state → Build the ML platform → Git drives it → Secrets and guardrails**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-iac-build-lab.md"><b>IaC Build Lab: From Console Clicks to Guarded GitOps</b><span>Terraform plans, remote state and locking, VPC, EKS GPU pools, IRSA, CI plans, Argo CD, drift, secrets and OPA policies.</span><em>5 levels · ~50 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on Terraform, state, GitOps and security. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
