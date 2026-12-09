---
level: Intermediate
read: 3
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

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-terraform-aws-vpc.md"><b>Terraform an AWS VPC</b><span>Your first plan and apply.</span><em>After lesson 1</em></a></li>
  <li><a href="labs/lab-03-terraform-state-backend.md"><b>Remote state backend</b><span>S3 + DynamoDB with locking.</span><em>After lesson 2</em></a></li>
  <li><a href="labs/lab-02-terraform-eks.md"><b>Terraform an EKS cluster</b><span>A cluster with a GPU node group.</span><em>After lesson 3</em></a></li>
  <li><a href="labs/lab-04-iac-cicd.md"><b>IaC in CI/CD</b><span>Plan on every pull request.</span><em>After lesson 4</em></a></li>
  <li><a href="labs/lab-06-policy-as-code.md"><b>Policy as code with Conftest</b><span>Block risky changes before apply.</span><em>After lesson 4</em></a></li>
  <li><a href="labs/lab-05-secret-management.md"><b>Secrets with Vault and Terraform</b><span>Keep secrets out of code and state.</span><em>After lesson 5</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-terraform-ml-infrastructure/README.md"><b>Production ML infrastructure</b><span>A full ML stack in Terraform.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-02-state-management-at-scale/README.md"><b>State at scale</b><span>Split and manage state across teams.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-gitops-argocd/README.md"><b>GitOps with Argo CD</b><span>Let Git drive what runs in the cluster.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-05-policy-as-code/README.md"><b>Policy as code</b><span>OPA and Sentinel guardrails.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-04-secret-management/README.md"><b>Secret management</b><span>Secrets from IaC through to runtime.</span><em>After lesson 5</em></a></li>
  <li><a href="exercises/exercise-06-iac-for-ml-workloads/README.md"><b>IaC for ML workloads</b><span>GPU pools, storage and serving as code.</span><em>Capstone</em></a></li>
</ol>

---

## 4. Check yourself



<ol class="step-list">
  <li><a href="quizzes/module-quiz.md"><b>Module quiz</b><span>Questions on Terraform, state, GitOps and security. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
