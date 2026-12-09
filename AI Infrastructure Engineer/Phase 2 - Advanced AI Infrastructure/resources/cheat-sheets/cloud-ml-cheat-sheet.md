---
deck: infra/p2-cloud.deck.json
read: 6
---

# Cloud for ML Cheat Sheet

Quick reference for running ML workloads on AWS, GCP and Azure. Covers Module 02.

## Mental Model

- **Compute** is rented by the second. GPUs are the expensive part, so pick them by memory first, then price.
- **Storage** is object storage (S3 / GCS / Blob) for almost everything. Disks are scratch space.
- **Identity** decides who can touch what. Machines get roles, never keys.
- **Network** keeps GPUs private and puts a load balancer in front of anything public.
- **Cost** grows quietly. Tag, alert and shut down from day one.

## Same Service, Three Clouds

| Need | AWS | GCP | Azure |
|---|---|---|---|
| VMs | EC2 | Compute Engine | Virtual Machines |
| Object storage | S3 | Cloud Storage | Blob Storage |
| Shared file system | EFS / FSx for Lustre | Filestore | Azure Files / NetApp |
| Kubernetes | EKS | GKE | AKS |
| Managed ML | SageMaker | Vertex AI | Azure ML |
| Identity for workloads | IAM role / IRSA | Service account / Workload Identity | Managed identity |
| Cheap interruptible VMs | Spot | Spot VMs | Spot VMs |
| Billing alerts | Budgets / CloudWatch | Budgets & alerts | Cost Management |

## Picking a GPU

| GPU | Memory | Typical use | AWS | GCP |
|---|---|---|---|---|
| T4 | 16 GB | Small models, cheap inference | g4dn | n1 + T4 |
| A10G / L4 | 24 GB | 7B inference, LoRA fine-tuning | g5 / g6 | g2 (L4) |
| A100 | 40/80 GB | Training, 13–70B serving | p4d / p4de | a2 |
| H100 | 80 GB | Large training, fast serving | p5 | a3 |

Rule of thumb: model weights in fp16 take **2 bytes × parameters**. A 7B model needs ~14 GB before KV cache.

## Compute Commands

```bash
# AWS: what GPU types exist and what do they have?
aws ec2 describe-instance-types --filters Name=instance-type,Values=g5.* \
  --query 'InstanceTypes[].[InstanceType,GpuInfo.Gpus[0].Name,GpuInfo.TotalGpuMemoryInMiB]'

# AWS: launch a spot GPU instance
aws ec2 run-instances --image-id ami-xxxx --instance-type g5.xlarge \
  --instance-market-options MarketType=spot --key-name my-key

# GCP: which GPUs are in this zone?
gcloud compute accelerator-types list --filter="zone:us-central1-a"

# GCP: spot VM with one L4
gcloud compute instances create trainer-1 --zone us-central1-a \
  --machine-type g2-standard-8 --provisioning-model=SPOT \
  --image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release

# Azure: GPU VM
az vm create -g ml-rg -n trainer-1 --size Standard_NC6s_v3 \
  --image microsoft-dsvm:ubuntu-hpc:2204:latest --priority Spot
```

## Storage Commands

```bash
aws s3 sync ./data s3://ml-bucket/data/            # upload only what changed
aws s3 cp s3://ml-bucket/models/model.pt ./         # one file
gsutil -m cp -r gs://ml-bucket/models ./            # -m = parallel
az storage blob upload-batch -d models -s ./out     # Azure folder upload

# Turn on versioning so overwrites keep the old copy
aws s3api put-bucket-versioning --bucket ml-bucket \
  --versioning-configuration Status=Enabled
```

| Storage class | When |
|---|---|
| Standard | Data you read this week |
| Infrequent Access / Nearline | Read about once a month |
| Glacier / Archive | Old checkpoints you keep for audit |

Use a **lifecycle rule** to move old checkpoints down the list automatically.

## Identity & Access

```bash
aws sts get-caller-identity          # who am I right now?
gcloud auth list                     # active GCP account
az account show                      # active Azure subscription
```

Least-privilege S3 policy for a serving job:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:GetObject"],
    "Resource": "arn:aws:s3:::ml-models/prod/*"
  }]
}
```

- **EC2:** attach an IAM role via an instance profile.
- **EKS pods:** IRSA (service account → IAM role). **GKE:** Workload Identity. **AKS:** workload identity.
- Turn on **MFA** for humans and **audit logs** (CloudTrail / Cloud Audit Logs) for everything.

## Networking

| Piece | Why |
|---|---|
| Private subnet + NAT | GPU nodes reach the internet, nothing reaches them |
| VPC endpoint (S3/GCS) | Pull big datasets without NAT data charges |
| ALB / HTTP(S) LB | Route requests to model servers, weighted canaries |
| Security groups / firewall rules | Only the load balancer can reach port 8000 |
| Same AZ for training | Cross-AZ traffic is billed |

## Managed ML Services

| Task | SageMaker | Vertex AI | Azure ML |
|---|---|---|---|
| Training job | `Estimator.fit()` | `CustomJob` | `az ml job create` |
| Real-time endpoint | Endpoint + autoscaling | Endpoint, traffic split | Managed online endpoint |
| Pipelines | SageMaker Pipelines | Vertex Pipelines (KFP) | Azure ML pipelines |
| Feature store | SageMaker Feature Store | Vertex Feature Store | Managed feature store |

Managed costs more per hour but removes ops work. Move to self-managed when the bill or the limits hurt.

## Cost Control

- **Tag** every resource: `team`, `project`, `env`, `owner`.
- **Billing alarm** before the first GPU starts.
- **Spot** for training (with checkpoints), **on-demand or reserved** for serving.
- **Savings Plans / Committed Use** for the steady baseline only.
- **Auto-shutdown** dev boxes at night. **Right-size** anything under ~30% GPU util.
- **Showback:** monthly cost per team from tags.

## Common Gotchas

- **GPU quota is 0 by default** on new accounts. Request it days before you need it.
- **GPUs live in zones.** The region may have H100s, your zone may not.
- **Local NVMe is wiped** when the instance stops.
- **Egress costs money.** Moving TBs between regions or clouds adds up fast.
- **Spot capacity varies.** Allow several instance types and zones.
- **Access keys in code** get committed and leaked. Use roles.

## See Also

- Module 02 lessons: [Cloud architecture](../../lessons/mod-02-cloud-computing/01-cloud-architecture.md) · [Cost optimization](../../lessons/mod-02-cloud-computing/08-multi-cloud-cost-optimization.md)
- AWS GPU instances: https://aws.amazon.com/ec2/instance-types/#Accelerated_Computing
- GCP GPUs: https://cloud.google.com/compute/docs/gpus
