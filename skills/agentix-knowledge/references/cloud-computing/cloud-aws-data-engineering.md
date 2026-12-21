---
{
  "id": "cloud-aws-data-engineering",
  "title": "AWS data engineering services: S3, Glue, Athena, Redshift, EMR, Kinesis and IAM",
  "domain": "cloud-computing",
  "subdomain": "AWS data engineering",
  "tags": [
    "aws",
    "amazon-s3",
    "aws-glue",
    "amazon-athena",
    "amazon-redshift",
    "aws-iam"
  ],
  "aliases": [
    "AWS data pipeline architecture",
    "S3 Glue Athena Redshift",
    "EMR Kinesis MSK MWAA",
    "AWS Lake Formation Step Functions"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cloud-fundamentals-networking",
    "de-lakehouse-formats"
  ],
  "related_entries": [
    "cloud-gcp-azure-data",
    "cloud-cross-cloud-patterns",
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
      "title": "What is Amazon S3? — Amazon Simple Storage Service",
      "url": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Object storage durability, strong read-after-write consistency, lifecycle tiers and encryption."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "AWS Well-Architected Framework",
      "url": "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Six-pillar architectural review, least-privilege IAM, observability (CloudWatch) and cost optimization."
      ],
      "reuse": "Original summary and local S3-partition simulator; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local S3 key-prefix & lifecycle-tier simulator (no AWS account or billable resources)."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative local object-storage prefix/lifecycle tier simulation executed on CPU; no live AWS API calls made.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# AWS data engineering services: S3, Glue, Athena, Redshift, EMR, Kinesis and IAM

## Summary

Assemble modular AWS data platforms around **Amazon S3** as the durable lakehouse backbone, pairing serverless SQL (**Athena**), managed Spark/ETL (**Glue** / **EMR**), warehousing (**Redshift**), streaming (**Kinesis** / **MSK**), queuing (**SQS** / **SNS**), orchestration (**Step Functions** / **MWAA**), and governance (**IAM**, **Lake Formation**, **CloudWatch**).

## Service architecture and selection

- **Storage & Governance:** **Amazon S3** (11-nines durability, strong read-after-write consistency, lifecycle rules to Infrequent Access / Glacier) + **AWS Glue Data Catalog** + **AWS Lake Formation** (fine-grained table/column/row access control).
- **Compute & Databases:** **EC2** (IaaS VMs), **AWS Lambda** (serverless event handlers, max 15-min runtime), **Amazon RDS** (managed PostgreSQL/MySQL OLTP), **Amazon DynamoDB** (single-digit-ms serverless NoSQL KV/document store).
- **Analytics & Big Data:** **Amazon Athena** (serverless Trino SQL directly over S3 Parquet/Iceberg, billed per TB scanned → partitioning + Parquet cuts cost dramatically), **Amazon Redshift** (provisioned or serverless columnar warehouse), **AWS Glue** (serverless Spark ETL), **Amazon EMR** (managed Spark/Flink/Trino clusters on EC2/EKS/Serverless for heavy custom jobs).
- **Messaging & Orchestration:** **Amazon Kinesis Data Streams / Firehose** (AWS-native streaming), **Amazon MSK** (managed Apache Kafka), **SQS** (point-to-point queue) & **SNS** (pub-sub fan-out), **AWS Step Functions** (serverless state-machine orchestration), **Amazon MWAA** (Managed Workflows for Apache Airflow).
- **Security & Observability:** **AWS IAM** (least-privilege roles, no static access keys on compute), **Amazon CloudWatch** (logs, metrics, alarms).

## Implementation

Executable CPU **local object-storage simulation** (no AWS credentials or billable resources) verifying Hive-style S3 partition key generation and lifecycle storage-class transitions by object age:

```python
# Local S3 key-layout and lifecycle tier simulation (conceptual; no AWS calls)
def s3_key(layer, table, dt, filename):
    return f"s3://analytics-lake/{layer}/{table}/dt={dt}/{filename}"

def lifecycle_class(age_days):
    if age_days < 30:
        return "STANDARD"
    if age_days < 90:
        return "STANDARD_IA"
    return "GLACIER_INSTANT_RETRIEVAL"

key = s3_key("silver", "orders", "2026-12-21", "part-0001.parquet")
assert key == "s3://analytics-lake/silver/orders/dt=2026-12-21/part-0001.parquet"
assert lifecycle_class(10) == "STANDARD"
assert lifecycle_class(45) == "STANDARD_IA"
assert lifecycle_class(180) == "GLACIER_INSTANT_RETRIEVAL"
```

## Best practices, common mistakes and troubleshooting

- **Querying unpartitioned raw JSON/CSV with Athena:** Scans every byte of the bucket and multiplies query bills; always compact to partitioned Parquet/Iceberg.
- **Using Lambda for long-running >15 min heavy ETL:** Hits timeout/memory ceilings; delegate heavy transforms to Glue, EMR Serverless, or ECS/EKS Jobs.

## Validation

Verify IAM least privilege, S3 lifecycle policies, and Athena partition pruning on synthetic test prefixes before any production deployment.

## References

- [What is Amazon S3? — AWS Documentation](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) — latest accessed 2026-12-21.
- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-gcp-azure-data`
- `cloud-cross-cloud-patterns`
- `de-lakehouse-formats`
