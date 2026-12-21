---
{
  "id": "cloud-iac-terraform",
  "title": "Infrastructure as Code: Terraform state, locking, modules, drift and CloudFormation",
  "domain": "cloud-computing",
  "subdomain": "Infrastructure as Code",
  "tags": [
    "terraform",
    "iac",
    "remote-state",
    "state-locking",
    "infrastructure-drift",
    "cloudformation"
  ],
  "aliases": [
    "Terraform state management",
    "declarative infrastructure",
    "plan vs apply",
    "Terraform modules"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cloud-fundamentals-networking"
  ],
  "related_entries": [
    "cloud-fundamentals-networking",
    "cloud-containers-kubernetes",
    "cloud-security-finops"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "State — Terraform | HashiCorp Developer",
      "url": "https://developer.hashicorp.com/terraform/language/state",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Terraform state mapping real-world resources, remote encrypted backends, state locking preventing concurrent corruption, and sensitive-data protection."
      ],
      "reuse": "Original summary and static HCL configuration validator; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; static Terraform HCL configuration & drift-diff validator (Terraform binary not installed; never executes apply)."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative static Terraform HCL validator (remote backend, version pinning, no hardcoded secrets) and declarative plan-diff check executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Infrastructure as Code: Terraform state, locking, modules, drift and CloudFormation

## Summary

Manage reproducible cloud infrastructure declaratively using Terraform (multi-cloud) or CloudFormation/Bicep (provider-native), storing state in encrypted remote backends with state locking, pinning provider versions, isolating environments, and reviewing `plan` diffs before any approved `apply`.

## Definition and mechanism

- **Declarative IaC:** You declare the desired target state (`providers`, `resources`, `variables`, `outputs`, reusable `modules`); the engine computes the dependency graph and minimal create/update/destroy diff.
- **State files, Remote State & Locking:** Terraform records real-world resource mappings in `terraform.tfstate`. **Never commit `terraform.tfstate` to Git** — it frequently contains plaintext secrets/connection strings! Store state in an encrypted **remote backend** (S3 + native S3/DynamoDB locking, GCS, or Azure Blob) so concurrent CI runs acquire a lock and never corrupt state.
- **Plan vs Apply & Drift:** `terraform plan` computes and prints proposed changes read-only (including destructive replacements `-/+`); `terraform apply` mutates real infrastructure (must require explicit human approval in CI/CD!). **Infrastructure drift** occurs when someone edits resources manually in the web console; detect via scheduled read-only `plan` checks.
- **Environment separation:** Isolate `dev`, `staging`, and `prod` using separate state files/directories (preferred over sharing one state file) to minimize blast radius.
- **Terraform vs CloudFormation:** CloudFormation is AWS-native with managed state and automatic rollback; Terraform supports AWS, GCP, Azure, Snowflake, Databricks, and Kubernetes through one unified HCL workflow.

## Implementation

Executable CPU **static configuration validator** (Terraform binary not installed; never executes `apply`) checking a Terraform configuration for pinned provider versions, encrypted remote backend, and absence of hardcoded secrets, plus a minimal declarative plan-diff engine:

```python
import re

tf_config = """
terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
  backend "s3" {
    bucket  = "org-tf-state"
    key     = "data-platform/prod/terraform.tfstate"
    region  = "ap-southeast-1"
    encrypt = true
  }
}
"""
assert 'required_version' in tf_config
assert 'backend "s3"' in tf_config and 'encrypt = true' in tf_config
assert not re.search(r'(AKIA[0-9A-Z]{16}|secret_key\s*=\s*"[^"]+")', tf_config)

# Minimal declarative drift / plan diff (desired vs live state)
desired = {"s3_bucket": {"versioning": True, "public": False}, "db": {"multi_az": True}}
live = {"s3_bucket": {"versioning": True, "public": True}, "old_vm": {"size": "small"}}
plan = {
    "create": sorted(set(desired) - set(live)),
    "destroy": sorted(set(live) - set(desired)),
    "update": sorted(k for k in set(desired) & set(live) if desired[k] != live[k]),
}
assert plan == {"create": ["db"], "destroy": ["old_vm"], "update": ["s3_bucket"]}
```

## Best practices, common mistakes and troubleshooting

- **Committing `.tfstate` or `terraform.tfvars` with secrets to Git:** Exposes credentials permanently in Git history; add `*.tfstate*` to `.gitignore` and use remote encrypted backends + Secrets Manager.
- **Auto-approving `terraform apply -auto-approve` blindly:** A small immutable attribute change (e.g., renaming a DB subnet group) can trigger a destructive `destroy + recreate` of a production database! Always inspect `plan` diffs and set `lifecycle { prevent_destroy = true }` on stateful data stores.

## Validation

Run `terraform fmt -check`, `terraform validate`, static policy checks (tflint/checkov), and read-only `plan` review in CI.

## References

- [State — Terraform | HashiCorp Developer](https://developer.hashicorp.com/terraform/language/state) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-fundamentals-networking`
- `cloud-containers-kubernetes`
- `cloud-security-finops`
