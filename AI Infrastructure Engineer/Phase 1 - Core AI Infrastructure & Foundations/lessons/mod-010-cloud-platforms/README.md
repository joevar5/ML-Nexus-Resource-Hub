---
level: Beginner
read: 2
scenes: infra/mod-010-cloud-platforms.scenes.json
knows:
  - how to build and run a Docker container
  - how to run commands in a terminal
---

# Cloud Platforms

**Why this module.** A GPU server costs thousands up front and sits idle most of the night. The cloud rents you one by the hour, in any region, and takes it back when you're done. This module teaches you to run ML workloads on AWS securely, define them as code, and keep the bill under control.

**By the end you can:**

- Explain IaaS, PaaS, SaaS and serverless, and what you manage in each
- Run a model on EC2, store artifacts in S3, keep metadata in RDS, and lock access down with IAM roles
- Build a VPC with public and private subnets, gateways and security groups
- Deploy with Terraform onto ECS, Lambda or SageMaker, and pick the right one for the workload
- Cut costs with Reserved and Spot instances, and plan for disaster recovery and multi-cloud

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/lecture-01-cloud-fundamentals.md"><b>Cloud computing fundamentals</b><span>Service and deployment models, regions and zones, the main providers, cloud economics.</span></a></li>
  <li><a href="lecture-notes/lecture-02-aws-core-services.md"><b>AWS core services</b><span>EC2 instance types, S3 storage, RDS databases and IAM, put together into one inference setup.</span></a></li>
  <li><a href="lecture-notes/lecture-03-networking-security.md"><b>AWS networking and security</b><span>VPCs, subnets, internet and NAT gateways, security groups, network ACLs.</span></a></li>
  <li><a href="lecture-notes/lecture-04-deployment-ml-workloads.md"><b>Deployment patterns and ML workloads</b><span>Terraform, ECS and EKS, Lambda inference, SageMaker, production architecture.</span></a></li>
  <li><a href="lecture-notes/lecture-05-multicloud-cost-optimization.md"><b>Multi-cloud and cost optimization</b><span>Multi-cloud design, cost levers for ML, FinOps, disaster recovery.</span></a></li>
</ol>

---

## 2. Practice

Hands-on exercises on a real AWS account. Watch the bill: tear down what you create when you finish.

<ol class="step-list">
  <li><a href="exercises/exercise-01-aws-account-iam.md"><b>AWS account and IAM</b><span>Secure a new account: MFA, users, roles and least privilege.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-02-compute-storage.md"><b>Compute and storage</b><span>Launch EC2, store models in S3, connect them.</span><em>After lesson 2</em></a></li>
  <li><a href="exercises/exercise-03-networking-security.md"><b>Production VPC</b><span>Build a multi-tier network with tight security groups.</span><em>After lesson 3</em></a></li>
  <li><a href="exercises/exercise-07-terraform-basics.md"><b>Terraform basics</b><span>Define infrastructure as code: plan, apply, destroy.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-04-containerized-deployment.md"><b>Containerized inference service</b><span>Deploy your model container behind a load balancer.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-06-ml-infrastructure-aws.md"><b>Complete ML infrastructure</b><span>Put network, compute, storage and deployment together.</span><em>After lesson 4</em></a></li>
  <li><a href="exercises/exercise-05-sagemaker-cost-optimization.md"><b>SageMaker and cost optimization</b><span>Train and serve on SageMaker, then cut the cost.</span><em>After lesson 5</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-cloud-platforms.md"><b>Module quiz</b><span>50 questions on everything above. Already know AWS? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

Cloud builds on [Docker](../mod-005-docker-containers/README.md) and [Kubernetes](../mod-006-kubernetes-intro/README.md), and prepares you for the [**Production ML Capstone**](../../projects/project-05-production-ml-capstone/5.0-README.md), where your system runs on a managed Kubernetes cluster in the cloud.
