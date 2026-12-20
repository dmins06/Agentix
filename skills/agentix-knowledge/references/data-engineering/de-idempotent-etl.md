---
{
  "id": "de-idempotent-etl",
  "title": "Retry-safe ETL tasks with Airflow",
  "domain": "data-engineering",
  "subdomain": "Batch pipeline reliability",
  "tags": [
    "etl",
    "airflow",
    "idempotency",
    "batch-processing"
  ],
  "aliases": [
    "ETL pipeline",
    "retry-safe pipeline"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Batch processing",
    "Database transactions"
  ],
  "related_entries": [
    "cloud-architecture-review"
  ],
  "technology_versions": {
    "apache-airflow": [
      "2.10.5"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "Apache Airflow Best Practices",
      "url": "https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html",
      "version": "2.10.5",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Retries should preserve outcomes; fixed partitions and UPSERT avoid rerun inconsistency."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    }
  ],
  "environment": [
    "Airflow 2.10.5 task-design guidance; storage transaction semantics must be checked separately"
  ],
  "verification_notes": "Substantive guidance checked against the cited accessible sources on 2026-12-20. Examples and suggested evaluation procedures have not been executed; no performance or task-correctness claim.",
  "promotion_approval": "The user explicitly requested verified representative seed entries in Phase 2 current execution scope."
}
---

# Retry-safe ETL tasks with Airflow

## Summary

Design ETL tasks so rerunning a fixed input partition produces the same intended result. Treat retries as part of normal execution rather than an exceptional path.

## Mechanism

Airflow can retry failed tasks. Avoid partially published outputs, duplicate-producing inserts and changing inputs such as a moving latest partition. Use a stable partition identifier; UPSERT may suit keyed database writes when its actual semantics match the task.

## Implementation

Design sketch: read the scheduled partition, transform it, validate it, then publish the result with storage-appropriate transaction or replacement behavior. This is a proposal, not a runnable DAG or a claim of universal atomicity.

## Troubleshooting

If a retry duplicates rows or changes totals, inspect input partition selection, write behavior and use of wall-clock time in computations.

## Evaluation and validation

Suggested check: rerun the same partition and compare intended outputs; simulate failure before publication. No Airflow service, storage transaction or pipeline was run.

## References

[Airflow task best practices](https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html).
