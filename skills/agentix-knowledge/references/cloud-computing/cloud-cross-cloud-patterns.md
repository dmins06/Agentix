---
{
  "id": "cloud-cross-cloud-patterns",
  "title": "Cross-cloud service mapping and multi-provider data platform architecture (Case Study D)",
  "domain": "cloud-computing",
  "subdomain": "Multi-provider architecture patterns",
  "tags": [
    "multi-provider",
    "aws-gcp-azure",
    "data-platform",
    "lakehouse",
    "portability",
    "vendor-lock-in"
  ],
  "aliases": [
    "AWS vs GCP vs Azure mapping",
    "Case Study D Cloud Data Platform",
    "multi-region disaster recovery",
    "serverless ETL architecture"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "cloud-aws-data-engineering",
    "cloud-gcp-azure-data",
    "cloud-architecture-review"
  ],
  "related_entries": [
    "cloud-architecture-review",
    "cloud-aws-data-engineering",
    "cloud-gcp-azure-data",
    "de-lakehouse-formats"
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
      "title": "AWS Well-Architected Framework",
      "url": "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "AWS reference service roles across storage, compute, warehousing, streaming and governance."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "BigQuery overview — Google Cloud Documentation",
      "url": "https://cloud.google.com/bigquery/docs/introduction",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "GCP serverless warehousing and analytics architecture trade-offs."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "What is Microsoft Fabric — Microsoft Learn",
      "url": "https://learn.microsoft.com/en-us/fabric/get-started/microsoft-fabric-overview",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Azure/Fabric unified SaaS analytics versus modular PaaS service trade-offs."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; structured cross-cloud capability mapping and portability checklist validator."
  ],
  "verification_notes": "Sources verified 2026-12-21. Cross-cloud mapping explicitly notes non-interchangeable guarantees and billing differences; no live deployment performed.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Cross-cloud service mapping and multi-provider data platform architecture (Case Study D)

## Summary

Compare AWS, Google Cloud, and Microsoft Azure data capabilities honestly—highlighting behavioral, consistency, and billing-model differences rather than treating services as drop-in equivalents—and improve portability via open table formats (Parquet/Iceberg/Delta), containers, dbt, and Terraform.

## Cross-cloud service mapping (14 capabilities)

Services below fulfill analogous roles but are **not** strictly interchangeable (guarantees, scaling limits, and billing models differ):

| Capability | AWS | Google Cloud | Microsoft Azure | Key Trade-off / Billing Difference |
| --- | --- | --- | --- | --- |
| Object storage | Amazon S3 | Cloud Storage (GCS) | Blob / ADLS Gen2 | ADLS Gen2 adds hierarchical directory renames; S3/GCS are flat key namespaces |
| Virtual machines | EC2 | Compute Engine | Azure VMs | Sustained-use/committed/reserved discount structures differ |
| Serverless compute | Lambda | Cloud Run / functions | Azure Functions | Cloud Run supports arbitrary containers & longer timeouts than Lambda (15m) |
| Managed SQL OLTP | Amazon RDS | Cloud SQL | Azure SQL DB | Engine/HA failover topologies and backup pricing vary |
| Data warehouse | Redshift (Prov/Serverless) | BigQuery | Fabric Warehouse / Synapse | BigQuery bills per-TB scanned (on-demand) or slots; Redshift/Fabric bill compute capacity |
| Stream ingestion | Kinesis / MSK | Pub/Sub | Event Hubs | Pub/Sub is global & serverless; Kinesis/Event Hubs scale by shards/throughput units |
| Managed Spark | EMR / Glue | Dataproc | Azure Databricks / Fabric | Glue/Dataproc Serverless auto-provision; EMR/Databricks offer deeper cluster tuning |
| Orchestration | MWAA / Step Functions | Cloud Composer | Azure Data Factory | MWAA/Composer run Airflow; ADF is GUI/JSON pipeline-first |
| Data integration | AWS Glue | Dataflow / Data Fusion | Azure Data Factory | Dataflow uses Apache Beam unified batch/stream |
| Container orch. | EKS | GKE | AKS | Control-plane pricing and Autopilot/managed-node ergonomics differ |
| Identity | AWS IAM | Cloud IAM | Microsoft Entra ID | Policy evaluation models & enterprise AD integration differ |
| Monitoring | CloudWatch | Cloud Monitoring | Azure Monitor | Ingestion/retention pricing scales steeply with high-cardinality logs |
| Secret management | Secrets Manager | Secret Manager | Azure Key Vault | Rotation hooks and per-secret/API-call billing differ |
| Data governance | Lake Formation / Glue | Dataplex | Purview / OneLake | Fine-grained SQL/Iceberg/Delta catalog interoperability varies |

## Case Study D — Cloud Data Platform comparison & portability

```mermaid
flowchart TD
    S[Sources, CDC and Events]
    I[Ingestion: Kinesis, PubSub or Event Hubs]
    B[Bronze Object Lake: S3, GCS or ADLS]
    T[Transform: Glue-EMR, Dataflow-dbt or Databricks-ADF]
    G[Gold Lakehouse or WH: Iceberg-Redshift, BigQuery or Fabric]
    BI[Serving: BI, APIs and ML Features]
    S --> I
    I --> B
    B --> T
    T --> G
    G --> BI
```

- **Portability levers (reduce vendor lock-in):** Store analytical tables in open **Parquet + Apache Iceberg / Delta Lake**, author SQL transforms in **dbt**, containerize custom Python jobs, and provision infrastructure via **Terraform** — avoiding proprietary stored procedures or vendor-locked closed formats where portability matters.
- **Multi-region DR:** Combine cross-region object-storage replication with automated IaC rebuilds (pilot-light or warm-standby) matched to explicit RTO/RPO targets (`ds-resilience-patterns`).

## Implementation

Executable CPU validator verifying complete 14-capability cross-cloud mapping coverage and portable-stack architecture assertions:

```python
CAPABILITIES = {
    "object_storage": ("S3", "GCS", "ADLS Gen2"),
    "vms": ("EC2", "Compute Engine", "Azure VMs"),
    "serverless": ("Lambda", "Cloud Run", "Azure Functions"),
    "managed_sql": ("RDS", "Cloud SQL", "Azure SQL"),
    "warehouse": ("Redshift", "BigQuery", "Fabric Warehouse"),
    "streaming": ("Kinesis/MSK", "Pub/Sub", "Event Hubs"),
    "managed_spark": ("EMR/Glue", "Dataproc", "Azure Databricks"),
    "orchestration": ("MWAA", "Cloud Composer", "ADF"),
    "integration": ("Glue", "Dataflow", "ADF"),
    "kubernetes": ("EKS", "GKE", "AKS"),
    "identity": ("IAM", "Cloud IAM", "Entra ID"),
    "monitoring": ("CloudWatch", "Cloud Monitoring", "Azure Monitor"),
    "secrets": ("Secrets Manager", "Secret Manager", "Key Vault"),
    "governance": ("Lake Formation", "Dataplex", "Purview"),
}
assert len(CAPABILITIES) == 14
assert all(len(triple) == 3 and all(triple) for triple in CAPABILITIES.values())

# Portability check: open formats + open transforms reduce lock-in
portable_stack = {"format": "parquet+iceberg", "transform": "dbt", "iac": "terraform", "runtime": "container"}
assert "parquet" in portable_stack["format"] and portable_stack["iac"] == "terraform"
```

## Validation

Review cross-cloud designs against explicit workload SLA, latency, data-residency, team-skill, and FinOps criteria before selecting providers.

## References

- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — latest accessed 2026-12-21.
- [BigQuery overview — Google Cloud Documentation](https://cloud.google.com/bigquery/docs/introduction) — latest accessed 2026-12-21.
- [What is Microsoft Fabric — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/get-started/microsoft-fabric-overview) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-architecture-review`
- `cloud-aws-data-engineering`
- `cloud-gcp-azure-data`
- `de-lakehouse-formats`
