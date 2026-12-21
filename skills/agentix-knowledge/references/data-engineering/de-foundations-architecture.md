---
{
  "id": "de-foundations-architecture",
  "title": "Data engineering lifecycle, OLTP vs OLAP, ETL vs ELT and data contracts",
  "domain": "data-engineering",
  "subdomain": "Data engineering foundations",
  "tags": [
    "oltp-olap",
    "elt",
    "batch-vs-stream",
    "data-contracts",
    "data-governance",
    "pipeline-architecture"
  ],
  "aliases": [
    "ETL vs ELT",
    "OLTP vs OLAP",
    "data engineering lifecycle",
    "data ownership and contracts"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "de-idempotent-etl"
  ],
  "related_entries": [
    "de-idempotent-etl",
    "de-ingestion-reliability",
    "de-lakehouse-formats",
    "de-quality-governance"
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
      "title": "Dags — Airflow 3.4.1 Documentation",
      "url": "https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html",
      "version": "3.4.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Directed workflow stages separating ingestion, transformation and serving dependencies."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "Add data tests to your DAG — dbt Developer Hub",
      "url": "https://docs.getdbt.com/docs/build/data-tests",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "ELT transformation-layer testing and schema contract enforcement inside analytical warehouses."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; synthetic local data-contract validator."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative schema/SLA data-contract enforcement check executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Data engineering lifecycle, OLTP vs OLAP, ETL vs ELT and data contracts

## Summary

Structure data platforms across generation, ingestion, storage, transformation, and serving while separating transactional OLTP workloads from analytical OLAP systems, choosing ETL vs ELT by compute/privacy constraints, and enforcing explicit producer-consumer data contracts.

## Definition and architecture

The **Data Engineering lifecycle** moves data from operational source systems (APIs, SaaS, relational databases, IoT sensors) through **ingestion → raw storage → transformation → analytical storage → serving** (BI dashboards, ML feature stores, reverse ETL), underpinned by security, data governance, orchestration, and observability.

- **Structured, semi-structured, unstructured:** Tabular SQL rows (strict schema) vs JSON/Avro/XML (self-describing nested fields) vs images/audio/PDFs (object storage + metadata index).
- **OLTP vs OLAP:** OLTP (PostgreSQL, MySQL) optimizes high-concurrency, low-latency, row-oriented point reads/writes with ACID transactions. OLAP (BigQuery, Redshift, ClickHouse, DuckDB/Parquet) optimizes high-throughput columnar scans and aggregations over millions/billions of rows.
- **Batch vs stream processing:** Batch processes bounded datasets on schedules (simpler, lower operational overhead); streaming processes unbounded event sequences continuously for seconds-to-minutes freshness.
- **ETL vs ELT:** **ETL** transforms data before loading into the target (essential when PII must be masked before landing or target storage/compute is limited). **ELT** loads raw data directly into scalable cloud warehouses/lakehouses and transforms in-place using SQL/dbt/Spark, preserving raw replayability.

## Guarantees, assumptions and trade-offs

- **Data contracts & ownership:** A data contract binds a producer team and downstream consumers to explicit schema types, semantic definitions, nullability, freshness SLAs, and backward-compatible evolution rules. Without ownership, upstream column renames silently break downstream analytics and ML models.
- **When to use:** Use ELT + batch as the default starting point for analytics; add streaming only when business decisions genuinely require sub-minute latency; use ETL pre-filtering when compliance forbids landing raw sensitive data.
- **When not to use:** Never run heavy analytical `GROUP BY` scans directly against a primary production OLTP database (use read replicas or CDC into OLAP).

## Implementation

Executable CPU example validating an explicit producer-consumer data contract (required columns, types, allowed enum values, and freshness SLA) before allowing downstream consumption:

```python
from datetime import datetime, timedelta, timezone

CONTRACT = {
    "owner": "billing-team",
    "required_types": {"order_id": str, "amount_usd": (int, float), "status": str, "event_ts": str},
    "allowed_status": {"paid", "refunded", "pending"},
    "max_freshness_minutes": 60,
}

def validate_contract(records, now_utc):
    errors = []
    for i, rec in enumerate(records):
        for col, typ in CONTRACT["required_types"].items():
            if col not in rec or not isinstance(rec[col], typ):
                errors.append((i, f"type_or_missing:{col}"))
        if rec.get("status") not in CONTRACT["allowed_status"]:
            errors.append((i, "invalid_status"))
        if isinstance(rec.get("amount_usd"), (int, float)) and rec["amount_usd"] < 0:
            errors.append((i, "negative_amount"))
        if isinstance(rec.get("event_ts"), str):
            ts = datetime.fromisoformat(rec["event_ts"])
            if now_utc - ts > timedelta(minutes=CONTRACT["max_freshness_minutes"]):
                errors.append((i, "stale_sla"))
    return errors

now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
good = [{"order_id": "o1", "amount_usd": 42.5, "status": "paid", "event_ts": "2026-12-21T09:30:00+00:00"}]
bad = [{"order_id": "o2", "amount_usd": -5.0, "status": "unknown", "event_ts": "2026-12-21T07:00:00+00:00"}]
assert validate_contract(good, now) == []
bad_errs = [msg for _, msg in validate_contract(bad, now)]
assert {"invalid_status", "negative_amount", "stale_sla"}.issubset(set(bad_errs))
```

## Best practices, common mistakes and troubleshooting

- **Querying OLTP for BI:** Causes lock contention and production latency spikes; isolate analytical reads via CDC or scheduled incremental extraction.
- **Unowned "dumping ground" lakes:** Raw storage without data contracts, catalogs, or retention policies becomes an unqueryable data swamp.
- **Premature streaming:** Building Kafka+Flink for a daily executive report multiplies operational cost without business value.

## Validation

Enforce data contract checks in CI and at pipeline ingestion boundaries; verify OLTP isolation and raw-layer replayability.

## References

- [Dags — Airflow 3.4.1 Documentation](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html) — 3.4.1 documentation; accessed 2026-12-21.
- [Add data tests to your DAG — dbt Developer Hub](https://docs.getdbt.com/docs/build/data-tests) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-idempotent-etl`
- `de-ingestion-reliability`
- `de-lakehouse-formats`
- `de-quality-governance`
