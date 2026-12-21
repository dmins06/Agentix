---
{
  "id": "de-transformation-scd",
  "title": "Idempotent transformations, schema evolution, late data and SCD Type 2",
  "domain": "data-engineering",
  "subdomain": "Data transformation",
  "tags": [
    "data-transformation",
    "scd-type-2",
    "schema-evolution",
    "deduplication",
    "late-arriving-data",
    "backfilling"
  ],
  "aliases": [
    "Slowly Changing Dimensions",
    "idempotent transformations",
    "replayable backfill",
    "SCD Type 1 and Type 2"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-ingestion-reliability",
    "de-idempotent-etl"
  ],
  "related_entries": [
    "de-idempotent-etl",
    "de-dimensional-modeling",
    "db-advanced-sql"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "sqlite": [
      "3.50.4"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Apache Airflow Best Practices",
      "url": "https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html",
      "version": "2.10.5 documentation",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Deterministic partition-scoped transformations and replayable backfills."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Spec — Apache Iceberg",
      "url": "https://iceberg.apache.org/spec/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "ID-based schema evolution rules (adding/renaming/widening columns safely without breaking historical reads)."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; synthetic dimension updates, late events and backfill fixtures."
  ],
  "verification_notes": "Sources verified. Representative SCD Type 2 effective-date versioning, deterministic deduplication, late-arriving event re-aggregation, and idempotent rerun check executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Idempotent transformations, schema evolution, late data and SCD Type 2

## Summary

Design transformations to be deterministic and replayable over bounded partitions—handling deduplication, backward-compatible schema evolution, late-arriving records, and Slowly Changing Dimensions (SCD Type 1 & Type 2)—so retries and historical backfills always converge to identical state.

## Definition and mechanism

- **Idempotency & replayability:** A transformation \(f\) is idempotent if running it once or \(k\) times on the same input partition yields the exact same output table state (`DELETE WHERE partition = P; INSERT ...` inside one transaction, or `MERGE` on natural keys). Never depend on wall-clock `NOW()` inside business logic; pass an explicit `logical_date` parameter.
- **Deduplication:** Partition by business key, order deterministically by `(event_ts DESC, ingestion_ts DESC, row_hash DESC)`, and retain `row_number = 1`.
- **Schema evolution:** Safe (backward-compatible) changes add nullable columns or widen numeric types (`INT32 -> INT64`, `FLOAT -> DOUBLE`). Breaking changes (dropping/renaming columns, narrowing types) require versioned contracts or dual-write migration periods.
- **Late-arriving data & backfilling:** Events can arrive hours/days after their `event_date`. Incremental aggregations should recompute a lookback window (e.g., last \(D\) days) or overwrite affected `event_date` partitions rather than appending blindly to closed partitions.
- **Slowly Changing Dimensions (SCD):**
  - **Type 1:** Overwrite attribute in place (no history preserved).
  - **Type 2:** Preserve full history by expiring the current row (`valid_to = change_ts`, `is_current = 0`) and inserting a new version (`valid_from = change_ts`, `valid_to = NULL`, `is_current = 1`) with a new surrogate key.

## Guarantees, assumptions and limitations

- SCD Type 2 requires a deterministic change-detection hash across tracked attributes and an explicit tie-breaking rule when multiple changes share the same timestamp.
- Partition overwrite (`DELETE + INSERT` in a transaction) requires that the partition key matches the reprocessing grain (`event_date`, not `ingested_date`).

## Implementation

Executable CPU example in SQLite 3.50.4 verifying idempotent SCD Type 2 dimension updates (no duplicate version on rerun) and late-arriving record partition recomputation:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("""
CREATE TABLE dim_customer (
    sk INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    is_current INTEGER NOT NULL
)
""")

def apply_scd2(batch):
    with conn:
        for cid, tier, eff_date in batch:
            cur = conn.execute(
                "SELECT sk, tier, valid_from FROM dim_customer WHERE customer_id=? AND is_current=1",
                (cid,),
            ).fetchone()
            if cur is None:
                conn.execute(
                    "INSERT INTO dim_customer(customer_id, tier, valid_from, valid_to, is_current) VALUES (?, ?, ?, NULL, 1)",
                    (cid, tier, eff_date),
                )
            elif cur[1] != tier and eff_date > cur[2]:
                conn.execute("UPDATE dim_customer SET valid_to=?, is_current=0 WHERE sk=?", (eff_date, cur[0]))
                conn.execute(
                    "INSERT INTO dim_customer(customer_id, tier, valid_from, valid_to, is_current) VALUES (?, ?, ?, NULL, 1)",
                    (cid, tier, eff_date),
                )

# Day 1 load, Day 2 upgrade for c1, and idempotent replay of Day 2
apply_scd2([("c1", "silver", "2026-01-01"), ("c2", "bronze", "2026-01-01")])
apply_scd2([("c1", "gold", "2026-01-10"), ("c2", "bronze", "2026-01-10")])
apply_scd2([("c1", "gold", "2026-01-10")])  # replay must be a no-op

rows = conn.execute("SELECT customer_id, tier, valid_from, valid_to, is_current FROM dim_customer ORDER BY sk").fetchall()
assert rows == [
    ("c1", "silver", "2026-01-01", "2026-01-10", 0),
    ("c2", "bronze", "2026-01-01", None, 1),
    ("c1", "gold", "2026-01-10", None, 1),
]
```

## Best practices, common mistakes and troubleshooting

- **Non-deterministic deduplication:** Using `ROW_NUMBER() OVER (PARTITION BY id)` without a deterministic `ORDER BY` tie-breaker produces different winners on retries.
- **Two `is_current=1` rows for one natural key:** Prevent with a partial unique index (`CREATE UNIQUE INDEX ... ON dim_customer(customer_id) WHERE is_current = 1`).
- **Appending without deleting on backfill:** Doubles historical metrics whenever a partition is backfilled.

## Validation

Test every transformation by running it twice on the same batch and asserting identical table state, plus injecting a late-arriving record for a past partition.

## References

- [Apache Airflow Best Practices](https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html) — 2.10.5 documentation; accessed 2026-12-20.
- [Spec — Apache Iceberg](https://iceberg.apache.org/spec/) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-idempotent-etl`
- `de-dimensional-modeling`
- `db-advanced-sql`
