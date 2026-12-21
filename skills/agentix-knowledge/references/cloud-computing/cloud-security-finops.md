---
{
  "id": "cloud-security-finops",
  "title": "Data platform security, IAM least privilege, encryption and FinOps cost optimization",
  "domain": "cloud-computing",
  "subdomain": "Security and cost optimization",
  "tags": [
    "iam",
    "least-privilege",
    "encryption",
    "finops",
    "cost-optimization",
    "audit-logging"
  ],
  "aliases": [
    "cloud cost optimization",
    "data platform security",
    "IAM least privilege policy",
    "egress query billing FinOps"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cloud-fundamentals-networking",
    "cloud-architecture-review"
  ],
  "related_entries": [
    "cloud-architecture-review",
    "cloud-fundamentals-networking",
    "de-quality-governance",
    "db-operations-security"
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
      "title": "AWS Well-Architected Framework — Security and Cost Optimization Pillars",
      "url": "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Least-privilege IAM, short-lived workload identity, KMS encryption at rest, TLS in transit, audit logging, tagging, lifecycle policies and FinOps cost visibility."
      ],
      "reuse": "Original summary and local IAM/FinOps checker; no documentation mirrored."
    },
    {
      "title": "Azure Well-Architected Framework — Security and Cost Optimization",
      "url": "https://learn.microsoft.com/en-us/azure/architecture/framework/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Zero-trust identity, managed identities, secrets vaults, budget alerts and right-sizing trade-offs."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; static IAM least-privilege linter and clearly labeled hypothetical FinOps cost model."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative static IAM wildcard policy linter and hypothetical cost-comparison calculator (explicitly hypothetical rates, not live pricing) executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Data platform security, IAM least privilege, encryption and FinOps cost optimization

## Summary

Secure data platforms with least-privilege IAM, short-lived workload identities (no long-lived static keys), KMS encryption at rest, TLS in transit, and immutable audit logs; control spend with FinOps tagging, budget alerts, Parquet/partitioning query hygiene, storage lifecycle tiers, and right-sized compute.

## Security and governance mechanisms

- **IAM & Workload Identity:** Grant the minimum required actions on exact resource ARNs/IDs (`s3:GetObject` on `arn:aws:s3:::bucket/silver/*`, never `Action: "*"` on `Resource: "*"`). Use **Workload Identity / OIDC / IAM Roles** (short-lived tokens) instead of static API access keys.
- **Secrets & Encryption:** Store credentials in Secrets Manager / Key Vault / Secret Manager with automatic rotation; enforce encryption at rest (KMS / CMEK for regulated data), TLS 1.2+ in transit, data residency (regional buckets), and immutable audit logging (CloudTrail / Cloud Audit Logs / Entra Audit).
- **Supply chain security:** Pin container digests and Python dependencies, scan images for CVEs, and restrict outbound network egress from build/compute workers.

## FinOps cost optimization drivers

- **Primary cost axes:** (1) **Compute** (idle always-on clusters vs autoscaling/serverless/spot instances for fault-tolerant batch Spark, reserved/committed capacity for steady baselines), (2) **Storage** (lifecycle transitions to cold/archive tiers + snapshot expiration), (3) **Query-based billing** (Athena/BigQuery scan volume — Parquet + partitioning + clustering can cut scan cost 10–100×), (4) **Requests** (millions of tiny S3 PUT/LIST calls from small files), and (5) **Data transfer / egress** (cross-region and internet egress are often surprise bill drivers; co-locate compute and storage in the same region!).
- **Governance:** Enforce mandatory cost-allocation tags (`env`, `team`, `pipeline`), automated budget alerts, and per-query byte caps.

## Implementation

Executable CPU **static IAM least-privilege policy reviewer** and **hypothetical** FinOps cost model (explicitly labeled hypothetical rates; verify current provider pricing before budgeting):

```python
# 1. Static IAM least-privilege linter
def lint_iam_policy(policy):
    violations = []
    for i, stmt in enumerate(policy.get("Statement", [])):
        if stmt.get("Effect") != "Allow":
            continue
        actions = stmt.get("Action", [])
        resources = stmt.get("Resource", [])
        actions = [actions] if isinstance(actions, str) else actions
        resources = [resources] if isinstance(resources, str) else resources
        if "*" in actions or any(a.endswith(":*") for a in actions):
            violations.append((i, "wildcard_action"))
        if "*" in resources:
            violations.append((i, "wildcard_resource"))
    return violations

bad_policy = {"Statement": [{"Effect": "Allow", "Action": "s3:*", "Resource": "*"}]}
good_policy = {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": ["arn:aws:s3:::lake/silver/*"]}]}
assert lint_iam_policy(bad_policy) == [(0, "wildcard_action"), (0, "wildcard_resource")]
assert lint_iam_policy(good_policy) == []

# 2. Hypothetical cost comparison (ILLUSTRATIVE RATES ONLY — not live cloud pricing)
# Scenario: 100 daily queries over 1 TB raw CSV vs 0.15 TB partitioned Parquet (1/30th partition scanned)
HYPOTHETICAL_USD_PER_TB_SCANNED = 5.00
monthly_queries = 100 * 30
cost_raw_csv = monthly_queries * 1.0 * HYPOTHETICAL_USD_PER_TB_SCANNED
cost_part_parquet = monthly_queries * (0.15 / 30.0) * HYPOTHETICAL_USD_PER_TB_SCANNED
assert cost_raw_csv == 15000.0
assert cost_part_parquet == 75.0
assert cost_part_parquet < 0.01 * cost_raw_csv
```

## Best practices, common mistakes and troubleshooting

- **Cross-region compute reading remote object storage:** Incurs high inter-region egress fees and latency; always keep compute in the same region as its data lake.
- **Leaving dev/staging clusters running 24/7:** Enforce auto-termination and scheduled off-hours shutdowns.

## Validation

Run automated IAM wildcard lints in CI, verify encryption and audit-logging flags in IaC, and track cost per pipeline via FinOps tags.

## References

- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — latest accessed 2026-12-21.
- [Azure Well-Architected Framework — Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/framework/) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-architecture-review`
- `cloud-fundamentals-networking`
- `de-quality-governance`
- `db-operations-security`
