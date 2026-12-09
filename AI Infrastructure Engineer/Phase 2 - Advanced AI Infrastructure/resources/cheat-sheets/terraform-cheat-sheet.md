---
deck: infra/p2-terraform.deck.json
read: 6
---

# Terraform Cheat Sheet

Quick reference for Terraform: commands, HCL, state, GPU infrastructure on AWS, GitOps and security. Covers Module 09.

## Mental Model

- You write **what should exist** in `.tf` files (HCL).
- **`plan`** compares that with the **state file** and the real cloud, and shows the difference.
- **`apply`** makes the changes and updates state.
- State is the source of truth for Terraform: **remote, locked, encrypted, never hand-edited**.

## Core Commands

```bash
terraform init                         # providers + backend
terraform init -upgrade                # newer allowed provider versions
terraform fmt -recursive               # format
terraform validate                     # syntax + references
terraform plan -out=tfplan             # preview and save
terraform plan -var-file=prod.tfvars
terraform apply tfplan                 # apply exactly what you reviewed
terraform destroy                      # remove everything in this state
terraform output -json
terraform console                      # try expressions
terraform graph | dot -Tpng > graph.png
```

| Plan symbol | Meaning |
|---|---|
| `+` | Create |
| `~` | Update in place |
| `-` | Destroy |
| `-/+` | Replace (destroy then create: **data loss risk**) |
| `<=` | Read data source |

## HCL Building Blocks

```hcl
terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
  backend "s3" {
    bucket       = "acme-tf-state"
    key          = "ml-platform/prod.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true          # S3 native locking (older setups: dynamodb_table)
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = local.tags }
}

variable "env" {
  type = string
  validation {
    condition     = contains(["dev", "staging", "prod"], var.env)
    error_message = "env must be dev, staging or prod."
  }
}

locals {
  tags = { team = "ml-platform", env = var.env, managed_by = "terraform" }
}

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "models" {
  bucket = "acme-ml-models-${var.env}"
}

output "models_bucket" {
  value = aws_s3_bucket.models.bucket
}
```

| Expression | Example |
|---|---|
| Reference | `aws_s3_bucket.models.arn` |
| Interpolation | `"ml-${var.env}"` |
| Conditional | `var.env == "prod" ? 3 : 1` |
| `count` | `count = var.enabled ? 1 : 0` → `aws_x.y[0]` |
| `for_each` | `for_each = toset(var.buckets)` → `each.key` |
| `for` | `[for s in var.subnets : s.id]` |
| Functions | `merge()`, `lookup()`, `cidrsubnet()`, `jsonencode()`, `file()` |

## State

```bash
terraform state list
terraform state show aws_instance.gpu
terraform import aws_s3_bucket.models acme-ml-models-prod
terraform plan -refresh-only           # detect drift
terraform force-unlock <LOCK_ID>       # only after a crashed run
```

```hcl
import {                               # declarative import
  to = aws_s3_bucket.models
  id = "acme-ml-models-prod"
}

moved {                                # rename without destroy
  from = aws_instance.trainer
  to   = aws_instance.gpu_trainer
}
```

| Rule | Why |
|---|---|
| Remote backend (S3/GCS/Terraform Cloud) | Shared and backed up |
| Locking | Two applies at once corrupt state |
| Versioned, encrypted bucket | Recover from mistakes; state holds secrets |
| One state per environment | A dev mistake can't touch prod |
| Never edit state by hand | Use `state mv`, `moved`, `import`, `state rm` |

## GPU Infrastructure on AWS

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"
  name    = "ml-${var.env}"
  cidr    = "10.0.0.0/16"
  azs             = ["us-east-1a", "us-east-1b"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24"]
  enable_nat_gateway = true
  single_nat_gateway = var.env != "prod"
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"
  cluster_name    = "ml-${var.env}"
  cluster_version = "1.30"
  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets
  enable_irsa = true

  eks_managed_node_groups = {
    cpu = {
      instance_types = ["m6i.large"]
      min_size = 1, max_size = 3, desired_size = 2
    }
    gpu = {
      instance_types = ["g5.xlarge", "g5.2xlarge"]
      ami_type       = "AL2_x86_64_GPU"
      capacity_type  = "SPOT"
      min_size = 0, max_size = 4, desired_size = 0
      labels = { "nvidia.com/gpu.present" = "true" }
      taints = [{ key = "nvidia.com/gpu", value = "present", effect = "NO_SCHEDULE" }]
    }
  }
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_lifecycle_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    id     = "expire-old-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration { noncurrent_days = 30 }
  }
}
```

Module input names change between major versions; check the module docs for yours.

## GitOps & CI

| Step | Tool |
|---|---|
| Format | `terraform fmt -check -recursive` |
| Validate | `terraform validate` |
| Lint | `tflint` |
| Security | `trivy config .` / `tfsec` / `checkov -d .` |
| Cost | `infracost diff` |
| Test | `terraform test` (`*.tftest.hcl`) |
| Plan | Posted as a PR comment |
| Apply | On merge to main, from the saved plan |

```yaml
# .github/workflows/terraform.yml (core steps)
permissions: { id-token: write, contents: read, pull-requests: write }
steps:
  - uses: actions/checkout@v4
  - uses: aws-actions/configure-aws-credentials@v4
    with: { role-to-assume: arn:aws:iam::123456789012:role/gh-terraform, aws-region: us-east-1 }
  - uses: hashicorp/setup-terraform@v3
  - run: terraform fmt -check -recursive
  - run: terraform init -input=false
  - run: terraform validate
  - run: terraform plan -input=false -out=tfplan
  - if: github.ref == 'refs/heads/main' && github.event_name == 'push'
    run: terraform apply -input=false tfplan
```

## Security

- **No secrets in `.tf` files or tfvars in git.** Read them from Secrets Manager / Vault.
- **Secrets end up in state anyway.** Encrypt the backend and restrict who can read it.
- `sensitive = true` hides values in CLI output only.
- **OIDC** from CI to the cloud: no long-lived access keys.
- **Scan every PR** (trivy/tfsec, checkov) and fail on high findings.
- **Least-privilege** IAM for the Terraform role per environment.
- Add `.terraform/`, `*.tfstate*`, `*.tfvars` (with secrets) to `.gitignore`; **commit** `.terraform.lock.hcl`.

## Common Gotchas

- **`-/+` in a plan** on a database or bucket = data loss. Look for it every time.
- **`count` with a list:** removing one item shifts and recreates the rest. Use `for_each`.
- **Unpinned providers/modules** break on the next major release.
- **Console changes** cause drift. Run `plan -refresh-only`.
- **GPU quota** limits are outside Terraform. Apply fails with capacity errors if you haven't requested quota.
- **`terraform destroy` on the wrong workspace.** Check `terraform workspace show` first.

## See Also

- Lessons: [Fundamentals](../../lessons/mod-09-infrastructure-as-code/01-terraform-fundamentals.md) · [State](../../lessons/mod-09-infrastructure-as-code/02-terraform-state-management.md) · [AI infrastructure](../../lessons/mod-09-infrastructure-as-code/03-building-ai-infrastructure-terraform.md) · [GitOps](../../lessons/mod-09-infrastructure-as-code/04-gitops-iac-cicd.md) · [Security](../../lessons/mod-09-infrastructure-as-code/05-security-best-practices.md)
- Terraform docs: https://developer.hashicorp.com/terraform/docs
- AWS EKS module: https://registry.terraform.io/modules/terraform-aws-modules/eks/aws
