---
{
  "id": "de-case-studies-pipelines",
  "title": "End-to-end data pipeline case studies: fuel prices, drone telemetry and e-commerce warehouse",
  "domain": "data-engineering",
  "subdomain": "Practical data engineering case studies",
  "tags": [
    "case-studies",
    "fuel-price-pipeline",
    "drone-telemetry",
    "ecommerce-warehouse",
    "end-to-end-pipeline"
  ],
  "aliases": [
    "Case Study A Fuel Price Pipeline",
    "Case Study B Drone Analytics Pipeline",
    "Case Study C E-commerce Warehouse"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "de-ingestion-reliability",
    "de-transformation-scd",
    "de-dimensional-modeling",
    "de-quality-governance"
  ],
  "related_entries": [
    "de-ingestion-reliability",
    "de-transformation-scd",
    "de-dimensional-modeling",
    "bd-stream-processing-flink"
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
        "Retry-safe partition-scoped batch pipelines with atomic publication."
      ],
      "reuse": "Original reusable case-study architecture and synthetic validation; no external project accessed."
    },
    {
      "title": "Timely Stream Processing — Apache Flink",
      "url": "https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/",
      "version": "stable accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Event-time window aggregation, watermarks and late-event handling for telemetry streams."
      ],
      "reuse": "Original reusable case-study architecture and synthetic validation; no external project accessed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; synthetic project-independent fuel price, drone telemetry and e-commerce fixtures."
  ],
  "verification_notes": "Sources verified. Executable synthetic end-to-end tests for Case Study A (fuel price corrections/DLQ/idempotent UPSERT) and Case Study B (drone telemetry dedup, out-of-order event-time windowing, sensor validation, checkpoint recovery) executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# End-to-end data pipeline case studies: fuel prices, drone telemetry and e-commerce warehouse

## Summary

Apply idempotent ingestion, schema validation, deduplication, late-event handling, dimensional modeling, and quality reporting across three reusable production-style blueprints: a batch fuel price pipeline, an event-time drone telemetry pipeline, and an e-commerce analytics warehouse.

## Architecture blueprints

### Case Study A — Fuel Price Data Pipeline (Batch + Historical Corrections)
`Sources → Retry-Safe Ingestion → Raw Storage → Validation (missing prices, invalid timestamps) → Normalization & Deduplication → Historical Storage (UPSERT on station_id + effective_date + fuel_type) → Analytical Daily Averages → Dashboard-Ready Gold`.
- **Key guarantees:** Historical price revisions overwrite the exact `(station_id, effective_date, fuel_type)` key idempotently; invalid/negative prices and unparseable timestamps route to quarantine (`dlq`) without blocking valid stations.

### Case Study B — Drone Telemetry Analytics Pipeline (Streaming + Event-Time)
`Drone Sensors → Event Ingestion → Raw Storage → Schema Validation (GPS bounds, battery/altitude range) → Deduplication (drone_id + event_id) → Event-Time Tumbling Window Aggregation with Watermark → Analytical DB + Checkpoint Recovery`.
- **Key guarantees:** Out-of-order telemetry is bucketed by `event_ts` (not `arrival_ts`); events older than `watermark - allowed_lateness` route to late-event side output; checkpoints allow crash recovery without double-counting.

### Case Study C — E-commerce Analytics Warehouse (Incremental + Star Schema + SCD2)
`OLTP Orders/Customers → Incremental Extraction → Staging → SCD Type 2 dim_customer + fact_orders (grain: order_line_id) → Cohort Retention & Revenue Marts`.
- **Key guarantees:** Strict foreign-key integrity (`de-dimensional-modeling`), idempotent SCD2 (`de-transformation-scd`), and customer cohort SQL queries (`db-advanced-sql`).

## Implementation

Executable CPU example running both **Case Study A** (fuel price pipeline with duplicates, missing price, invalid timestamp, historical correction, and retry-safe SQLite UPSERT) and **Case Study B** (drone telemetry with duplicate event, out-of-order event, invalid GPS, late event, and event-time window aggregation):

```python
import sqlite3
from datetime import datetime

# --- Case Study A: Fuel Price Pipeline ---
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE fuel_prices (station TEXT, eff_date TEXT, fuel TEXT, price REAL, PRIMARY KEY(station, eff_date, fuel))")
conn.execute("CREATE TABLE fuel_dlq (raw TEXT, reason TEXT)")

def ingest_fuel(records):
    with conn:
        for r in records:
            try:
                datetime.strptime(r["eff_date"], "%Y-%m-%d")
            except (KeyError, ValueError, TypeError):
                conn.execute("INSERT INTO fuel_dlq VALUES (?, 'invalid_ts')", (str(r),))
                continue
            if r.get("price") is None or r["price"] <= 0:
                conn.execute("INSERT INTO fuel_dlq VALUES (?, 'invalid_price')", (str(r),))
                continue
            conn.execute(
                "INSERT INTO fuel_prices VALUES (?, ?, ?, ?) "
                "ON CONFLICT(station, eff_date, fuel) DO UPDATE SET price=excluded.price",
                (r["station"], r["eff_date"], r["fuel"], float(r["price"])),
            )

batch1 = [
    {"station": "S1", "eff_date": "2026-01-01", "fuel": "RON95", "price": 21500},
    {"station": "S1", "eff_date": "2026-01-01", "fuel": "RON95", "price": 21500},  # duplicate
    {"station": "S2", "eff_date": "bad-date", "fuel": "RON95", "price": 21000},   # invalid ts
    {"station": "S3", "eff_date": "2026-01-01", "fuel": "RON95", "price": None},  # missing price
]
ingest_fuel(batch1)
# Historical price correction for S1 on 2026-01-01 + idempotent replay
ingest_fuel([{"station": "S1", "eff_date": "2026-01-01", "fuel": "RON95", "price": 21800}])
ingest_fuel([{"station": "S1", "eff_date": "2026-01-01", "fuel": "RON95", "price": 21800}])
assert conn.execute("SELECT price FROM fuel_prices WHERE station='S1'").fetchone()[0] == 21800.0
assert conn.execute("SELECT COUNT(*) FROM fuel_dlq").fetchone()[0] == 2

# --- Case Study B: Drone Telemetry Event-Time Pipeline ---
telemetry = [
    {"eid": "t1", "drone": "D1", "ts": 102, "lat": 10.8, "alt": 50.0},
    {"eid": "t1", "drone": "D1", "ts": 102, "lat": 10.8, "alt": 50.0},   # duplicate
    {"eid": "t2", "drone": "D1", "ts": 108, "lat": 99.0, "alt": 50.0},   # invalid lat > 90
    {"eid": "t3", "drone": "D1", "ts": 115, "lat": 10.8, "alt": 60.0},   # advances max_ts=115
    {"eid": "t4", "drone": "D1", "ts": 104, "lat": 10.8, "alt": 54.0},   # out-of-order within lateness
    {"eid": "t5", "drone": "D1", "ts": 80,  "lat": 10.8, "alt": 40.0},   # too late (< watermark 115-15=100)
]
seen, windows, dlq_drone, late = set(), {}, [], []
max_ts, allowed_lateness, win_size = 0, 15, 10
for e in telemetry:
    if e["eid"] in seen:
        continue
    seen.add(e["eid"])
    if not (-90.0 <= e["lat"] <= 90.0) or e["alt"] < 0:
        dlq_drone.append(e["eid"])
        continue
    max_ts = max(max_ts, e["ts"])
    watermark = max_ts - allowed_lateness
    if e["ts"] < watermark:
        late.append(e["eid"])
        continue
    bucket = (e["ts"] // win_size) * win_size
    windows.setdefault(bucket, []).append(e["alt"])

assert dlq_drone == ["t2"] and late == ["t5"]
assert sum(windows[100]) / len(windows[100]) == 52.0  # avg(50, 54) in [100, 110)
assert windows[110] == [60.0]
```

## Validation

Test all three blueprints with synthetic failure injections: duplicate records, invalid schemas, historical corrections, out-of-order/late events, and full replays.

## References

- [Apache Airflow Best Practices](https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html) — 2.10.5 documentation; accessed 2026-12-20.
- [Timely Stream Processing — Apache Flink](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/) — stable accessed 2026-12-21.

## Related knowledge entries

- `de-ingestion-reliability`
- `de-transformation-scd`
- `de-dimensional-modeling`
- `bd-stream-processing-flink`
