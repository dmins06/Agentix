---
{
  "id": "de-dimensional-modeling",
  "title": "Dimensional modeling: star schema, fact grain, surrogate keys and Data Vault",
  "domain": "data-engineering",
  "subdomain": "Data modeling",
  "tags": [
    "dimensional-modeling",
    "star-schema",
    "snowflake-schema",
    "fact-table",
    "surrogate-keys",
    "data-vault"
  ],
  "aliases": [
    "fact and dimension tables",
    "fact table grain",
    "snapshot tables",
    "conceptual logical physical model"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "db-relational-foundations",
    "de-transformation-scd"
  ],
  "related_entries": [
    "db-relational-foundations",
    "de-transformation-scd",
    "de-case-studies-pipelines"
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
      "title": "Add data tests to your DAG — dbt Developer Hub",
      "url": "https://docs.getdbt.com/docs/build/data-tests",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Referential integrity (relationships), uniqueness and not-null assertions on analytical fact and dimension models."
      ],
      "reuse": "Original summary and local star-schema fixture; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; synthetic star-schema fact/dimension model with FK enforcement."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative star schema with enforced foreign keys, point-in-time SCD2 surrogate-key join, and non-fanout revenue verification executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Dimensional modeling: star schema, fact grain, surrogate keys and Data Vault

## Summary

Model analytical warehouses around explicit fact table grain, denormalized star-schema dimensions, immutable integer/hash surrogate keys decoupled from source systems, periodic snapshots for state-over-time, and Data Vault hubs/links/satellites when multi-source auditability is paramount.

## Definition and architecture

- **Modeling layers:** **Conceptual** (business entities & relationships) → **Logical** (keys, attributes, grain, cardinality) → **Physical** (partitions, clustering, compression, data types).
- **Fact tables & grain:** Every fact table must declare one atomic **grain** (e.g., *one row per order line item*). Never mix grains (such as order-header shipping cost repeated on every line item) without explicit allocation; mixing grains causes silent double-counting in `SUM()`.
- **Dimension tables:** Descriptive context (`dim_date`, `dim_customer`, `dim_product`) joined via **surrogate keys** (`sk`) rather than mutable source **natural keys** so SCD Type 2 history and multi-source merges work cleanly.
- **Star vs Snowflake schema:** **Star schema** keeps dimensions denormalized for simple, fast 1-hop joins in BI tools. **Snowflake schema** normalizes dimension hierarchies into sub-tables (saves minor storage at the cost of extra joins).
- **Snapshot tables:** Periodic snapshot facts record state at regular intervals (e.g., daily inventory balance); accumulating snapshots track milestone timestamps across a workflow lifecycle.
- **Data Vault fundamentals:** Separates immutable business keys (**Hubs**), many-to-many associations (**Links**), and time-tracked descriptive attributes (**Satellites**) for auditable, parallel-loadable enterprise raw vaults feeding downstream star marts.

## Guarantees, assumptions and trade-offs

- **When to use Star Schema:** Default serving layer for BI dashboards, ad-hoc SQL analytics, and semantic layers.
- **When to use Data Vault:** Large regulated enterprises integrating many disparate source systems requiring full historical auditability before presenting star marts.
- **When not to use:** Avoid Data Vault for small teams/projects where Medallion + Star Schema delivers value with far fewer joins and tables.

## Implementation

Executable CPU example in SQLite 3.50.4 building a star schema (`dim_date`, `dim_customer`, `fact_sales`) with `PRAGMA foreign_keys = ON`, verifying point-in-time surrogate-key attribution and zero join fan-out:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("PRAGMA foreign_keys = ON")
conn.executescript("""
CREATE TABLE dim_date (date_sk INTEGER PRIMARY KEY, full_date TEXT UNIQUE NOT NULL, month TEXT NOT NULL);
CREATE TABLE dim_customer (cust_sk INTEGER PRIMARY KEY, cust_id TEXT NOT NULL, region TEXT NOT NULL, is_current INTEGER NOT NULL);
CREATE TABLE fact_sales (
    order_line_id TEXT PRIMARY KEY,
    date_sk INTEGER NOT NULL REFERENCES dim_date(date_sk),
    cust_sk INTEGER NOT NULL REFERENCES dim_customer(cust_sk),
    qty INTEGER NOT NULL CHECK(qty > 0),
    net_amount REAL NOT NULL
);
INSERT INTO dim_date VALUES (20260101, '2026-01-01', '2026-01'), (20260115, '2026-01-15', '2026-01');
INSERT INTO dim_customer VALUES (1, 'C1', 'North', 0), (2, 'C1', 'South', 1);
-- Order 1 attributed to historical sk=1 (North); Order 2 to new sk=2 (South)
INSERT INTO fact_sales VALUES ('OL1', 20260101, 1, 2, 100.0), ('OL2', 20260115, 2, 1, 50.0);
""")

# Verify total revenue matches fact grain with zero fan-out and preserves historical region
by_region = dict(conn.execute("""
SELECT c.region, SUM(f.net_amount)
FROM fact_sales f
JOIN dim_customer c ON f.cust_sk = c.cust_sk
GROUP BY c.region
""").fetchall())
assert by_region == {"North": 100.0, "South": 50.0}

# Referential integrity blocks orphan dimension key
try:
    conn.execute("INSERT INTO fact_sales VALUES ('OL3', 20260101, 999, 1, 10.0)")
    raise AssertionError("Expected foreign key violation")
except sqlite3.IntegrityError:
    pass
```

## Best practices, common mistakes and troubleshooting

- **Joining fact to SCD2 dimension on natural key (`cust_id`) instead of surrogate key (`cust_sk`):** Multiplies every fact row by the number of historical customer versions (fan-out bug!), inflating revenue silently.
- **Unstated fact grain:** Always document the exact grain and enforce uniqueness on its composite/primary key.

## Validation

Assert uniqueness of fact grain keys, referential integrity (`fact.dim_sk` exists in `dim.dim_sk`), and that `SUM(metric)` before and after dimension joins is identical.

## References

- [Add data tests to your DAG — dbt Developer Hub](https://docs.getdbt.com/docs/build/data-tests) — latest accessed 2026-12-21.

## Related knowledge entries

- `db-relational-foundations`
- `de-transformation-scd`
- `de-case-studies-pipelines`
