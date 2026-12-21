---
{
  "id": "cloud-gcp-azure-data",
  "title": "Google Cloud and Microsoft Azure data engineering ecosystems",
  "domain": "cloud-computing",
  "subdomain": "GCP and Azure data engineering",
  "tags": [
    "google-cloud",
    "bigquery",
    "azure",
    "azure-data-factory",
    "microsoft-fabric",
    "dataflow"
  ],
  "aliases": [
    "BigQuery analytics",
    "Azure Data Factory",
    "Pub/Sub Dataflow Dataproc Composer",
    "Microsoft Fabric vs Synapse"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cloud-fundamentals-networking",
    "de-lakehouse-formats"
  ],
  "related_entries": [
    "cloud-aws-data-engineering",
    "cloud-cross-cloud-patterns",
    "cloud-architecture-review"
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
      "title": "BigQuery overview — Google Cloud Documentation",
      "url": "https://cloud.google.com/bigquery/docs/introduction",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Serverless columnar data warehouse separating storage and compute, partitioned/clustered tables and on-demand vs capacity billing."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Introduction to Azure Data Factory — Microsoft Learn",
      "url": "https://learn.microsoft.com/en-us/azure/data-factory/introduction",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Managed serverless data integration and pipeline orchestration across hybrid and Azure data stores."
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
        "Unified SaaS analytics platform (OneLake + Delta Parquet) unifying data engineering, warehousing, real-time intelligence and BI alongside existing Azure Synapse offerings."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Azure Well-Architected Framework — Microsoft Learn",
      "url": "https://learn.microsoft.com/en-us/azure/architecture/framework/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Five-pillar Azure architecture review (Reliability, Security, Cost Optimization, Operational Excellence, Performance Efficiency)."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; static BigQuery partition-filter guardrail validator (no cloud API calls)."
  ],
  "verification_notes": "Sources verified 2026-12-21 (current product names verified: Cloud Run functions, Dataplex, Microsoft Fabric & Azure Synapse relationship). Static BigQuery query-cost guardrail executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Google Cloud and Microsoft Azure data engineering ecosystems

## Summary

Design Google Cloud data platforms around **Cloud Storage**, **BigQuery**, **Pub/Sub**, **Dataflow**, **Dataproc**, **Cloud Composer**, and **Dataplex**, and Microsoft Azure platforms around **ADLS Gen2**, **Azure Data Factory**, **Event Hubs**, **Azure Databricks**, **Entra ID**, and **Microsoft Fabric** (understanding its relationship with Azure Synapse Analytics).

## Google Cloud Data Engineering

- **Storage & Databases:** **Cloud Storage (GCS)** (object storage), **Cloud SQL** (managed PostgreSQL/MySQL/SQL Server), **BigQuery** (serverless columnar warehouse separating storage and compute; always partition by date/timestamp with `require_partition_filter=true` and cluster by high-cardinality filter keys!).
- **Compute & Containers:** **Compute Engine** (VMs), **Cloud Run** (serverless containers, now unified with **Cloud Run functions** — the current evolution of Cloud Functions 2nd gen), **Google Kubernetes Engine (GKE)**.
- **Streaming, Batch & Governance:** **Pub/Sub** (global managed messaging), **Dataflow** (serverless Apache Beam unified batch/stream), **Dataproc** (managed Spark/Hadoop), **Datastream** (serverless CDC from MySQL/PostgreSQL/Oracle into BigQuery/GCS), **Cloud Composer** (managed Airflow), **Cloud IAM**, **Cloud Logging & Monitoring**, **Dataplex** (unified data mesh/catalog/governance).

## Microsoft Azure Data Engineering

- **Storage & Databases:** **Azure Blob Storage** & **Azure Data Lake Storage Gen2 (ADLS Gen2)** (hierarchical namespace for analytics), **Azure SQL Database**, **Azure Cosmos DB** (globally distributed multi-model NoSQL).
- **Compute & Orchestration:** **Azure Virtual Machines**, **Azure Functions** (serverless), **Azure Kubernetes Service (AKS)**, **Azure Data Factory (ADF)** (hybrid/cloud ELT/ETL orchestration & copy pipelines).
- **Streaming & Analytics:** **Azure Event Hubs** (high-throughput streaming with Kafka protocol endpoint), **Azure Stream Analytics**, **Azure Databricks** (first-party managed Spark + Delta Lakehouse), **Azure Monitor**, **Microsoft Entra ID** (identity & RBAC).
- **Microsoft Fabric vs Azure Synapse Analytics:** **Microsoft Fabric** is Microsoft's unified SaaS analytics platform built on **OneLake** (Delta/Parquet) combining Data Factory, Spark Data Engineering, Data Warehouse, Real-Time Intelligence, and Power BI under capacity billing. **Azure Synapse Analytics** remains supported as a PaaS workspace for existing deployments, while new greenfield Microsoft SaaS analytics workloads increasingly target Fabric (or ADLS Gen2 + Azure Databricks for open PaaS control).

## Implementation

Executable CPU **static query-guardrail check** (no cloud calls) enforcing BigQuery cost hygiene: rejecting `SELECT *` and requiring a partition filter on partitioned tables:

```python
import re

def check_bq_query_hygiene(sql, partition_col="event_date"):
    issues = []
    if re.search(r"\bSELECT\s+\*", sql, re.I):
        issues.append("avoid_select_star_on_columnar_table")
    if not re.search(rf"\bWHERE\b.*\b{partition_col}\b", sql, re.I | re.S):
        issues.append("missing_partition_filter")
    return issues

bad_sql = "SELECT * FROM `proj.ds.events` WHERE country = 'VN'"
good_sql = "SELECT user_id, revenue FROM `proj.ds.events` WHERE event_date >= '2026-12-01' AND country = 'VN'"
assert check_bq_query_hygiene(bad_sql) == ["avoid_select_star_on_columnar_table", "missing_partition_filter"]
assert check_bq_query_hygiene(good_sql) == []
```

## Best practices, common mistakes and troubleshooting

- **Running `SELECT *` on wide BigQuery tables under on-demand pricing:** Bills for every single column scanned; select only needed columns and run dry-run byte estimates first.
- **Treating Synapse and Fabric as identical licensing models:** Fabric uses unified SaaS capacity SKUs (F-SKUs) over OneLake, whereas Synapse mixes dedicated SQL pools, serverless SQL, and Spark pools.

## Validation

Enforce dry-run query-byte limits on BigQuery and pipeline parameterization checks on ADF/Composer before production schedules.

## References

- [BigQuery overview — Google Cloud Documentation](https://cloud.google.com/bigquery/docs/introduction) — latest accessed 2026-12-21.
- [Introduction to Azure Data Factory — Microsoft Learn](https://learn.microsoft.com/en-us/azure/data-factory/introduction) — latest accessed 2026-12-21.
- [What is Microsoft Fabric — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/get-started/microsoft-fabric-overview) — latest accessed 2026-12-21.
- [Azure Well-Architected Framework — Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/framework/) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-aws-data-engineering`
- `cloud-cross-cloud-patterns`
- `cloud-architecture-review`
