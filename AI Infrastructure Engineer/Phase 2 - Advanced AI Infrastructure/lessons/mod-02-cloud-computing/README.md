---
level: Intermediate
read: 3
scenes: infra/mod-02-cloud-computing.scenes.json
knows:
  - the Phase 1 cloud module (one AWS deploy)
  - Docker and Kubernetes basics
---

# Cloud Computing for ML

**Why this module.** Your laptop can't hold a 70B model and your boss won't buy a rack of GPUs. The cloud rents you both by the hour, but the same GPU can cost 3x more on the wrong instance type, in the wrong region, with the wrong storage next to it. This module teaches you to pick the right building blocks on AWS, GCP and Azure, and to keep the bill under control.

**By the end you can:**

- Design a cloud layout that keeps training and inference apart
- Pick GPU instances, storage and networking on AWS, GCP or Azure
- Choose between a managed ML service and running it yourself
- Cut GPU spend with spot instances, right-sizing and cost alerts

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-cloud-architecture.md"><b>Cloud architecture for ML</b><span>Training vs inference layouts, the key architecture decisions and common deployment patterns.</span></a></li>
  <li><a href="02-aws-ml-infrastructure.md"><b>AWS for ML</b><span>IAM, EC2 GPU instances, S3, EKS, SageMaker and VPC networking.</span></a></li>
  <li><a href="03-gcp-ml-infrastructure.md"><b>Google Cloud for ML</b><span>Compute Engine, Cloud Storage, TPUs, GKE and Vertex AI.</span></a></li>
  <li><a href="04-azure-ml-infrastructure.md"><b>Azure for ML</b><span>VMs, Blob Storage, AKS, Azure ML and Azure OpenAI.</span></a></li>
  <li><a href="05-cloud-storage.md"><b>Cloud storage</b><span>Object, block and file storage, data lakes, caching and data versioning.</span></a></li>
  <li><a href="06-cloud-networking.md"><b>Cloud networking</b><span>VPCs, load balancers, CDNs, network security and service meshes.</span></a></li>
  <li><a href="07-managed-ml-services.md"><b>Managed ML services</b><span>SageMaker vs Vertex AI vs Azure ML: features, cost and when to build instead.</span></a></li>
  <li><a href="08-multi-cloud-cost-optimization.md"><b>Multi-cloud and cost</b><span>Spot instances, cost tracking and FinOps for ML teams.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, 5 levels, played on a map: **Pick the compute → Store the data → Network it → Build or buy → Secure, recover, govern**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-cloud-build-lab.md"><b>Cloud Build Lab: Compute, Data, Network and the Bill</b><span>Pricing across clouds, spot training, Lustre and lifecycle storage, private networking, managed vs own, accounts, DR and FinOps.</span><em>5 levels · ~50 min</em></a></li>
</ol>

---

## 3. Check yourself



<ol class="step-list">
  <li><a href="quizzes/final-quiz.md"><b>Module quiz</b><span>50 questions across all eight lessons. Already know this? Take it first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 3: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
