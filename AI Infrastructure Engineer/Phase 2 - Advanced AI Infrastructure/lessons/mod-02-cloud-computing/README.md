---
level: Intermediate
read: 3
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

## 2. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-multi-cloud-cost-analyzer/README.md"><b>Multi-cloud cost analyzer</b><span>Price the same GPU workload on three clouds.</span><em>After lesson 8</em></a></li>
  <li><a href="exercises/exercise-02-cloud-ml-infrastructure/README.md"><b>Cloud ML infrastructure</b><span>Deploy a training and serving setup end to end.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-05-cloud-networking-for-ml/README.md"><b>Networking for ML</b><span>Private subnets, endpoints and load balancing for a model API.</span><em>After lesson 6</em></a></li>
  <li><a href="exercises/exercise-06-managed-ml-services-comparison/README.md"><b>Managed services comparison</b><span>Run one model on a managed service and compare it with your own.</span><em>After lesson 7</em></a></li>
  <li><a href="exercises/exercise-04-cross-region-replication/README.md"><b>Cross-region replication</b><span>Copy model artifacts to a second region.</span><em>After lesson 5</em></a></li>
  <li><a href="exercises/exercise-03-disaster-recovery/README.md"><b>Disaster recovery</b><span>Bring the service back after a region goes down.</span><em>After lesson 6</em></a></li>
  <li><a href="exercises/exercise-07-multi-account-security/README.md"><b>Multi-account security</b><span>Separate dev, staging and prod accounts with least-privilege IAM.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-08-finops-automation/README.md"><b>FinOps automation</b><span>Budget alerts and auto-shutdown for idle GPUs.</span><em>Capstone</em></a></li>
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

This module feeds Mission 5: [**Project 105: GPU Cluster and Autoscaling**](../../projects/project-105-gpu-cluster-autoscaling/README.md), where you run LLM serving on Kubernetes GPUs that scale with the queue.
