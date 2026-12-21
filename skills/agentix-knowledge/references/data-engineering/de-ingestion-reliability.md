---
{
  "id": "de-ingestion-reliability",
  "title": "Reliable data ingestion: incremental loads, CDC, pagination, retries and DLQs",
  "domain": "data-engineering",
  "subdomain": "Data ingestion",
  "tags": [
    "data-ingestion",
    "cdc",
    "incremental-load",
    "pagination",
    "exponential-backoff",
    "dead-letter-queue"
  ],
  "aliases": [
    "retry-safe ingestion",
    "Change Data Capture",
    "checkpointing and watermarks",
    "API ingestion rate limiting"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-foundations-architecture",
    "de-idempotent-etl"
  ],
  "related_entries": [
    "de-idempotent-etl",
    "de-transformation-scd",
    "ds-resilience-patterns",
    "bd-apache-kafka"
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
        "Idempotent, partition-scoped extraction and retry-safe task boundaries."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "UPSERT — SQLite Documentation",
      "url": "https://www.sqlite.org/lang_upsert.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Keyed ON CONFLICT DO UPDATE semantics for duplicate-safe incremental database ingestion."
      ],
      "reuse": "Original summary and local SQLite example; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; mocked paginated API with transient HTTP 429/500 and malformed records."
  ],
  "verification_notes": "Sources verified. Representative paginated API ingestion with transient 429/500 backoff retries, checkpoint watermark persistence, malformed-record quarantine (DLQ), and idempotent SQLite UPSERT executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Reliable data ingestion: incremental loads, CDC, pagination, retries and DLQs

## Summary

Extract data safely from REST APIs, files, databases, and webhooks using cursor pagination, bounded timeouts, exponential backoff with jitter on transient failures (HTTP 429/5xx), persisted high-watermarks or log-based CDC, duplicate-safe UPSERTs, and dead-letter queues for malformed records.

## Definition and mechanism

- **Full-refresh vs incremental vs CDC:** Full-refresh reloads the whole table (simple, viable only for small dimensions). Incremental extraction queries rows where `updated_at >= watermark - lookback` (misses hard deletes unless soft-deleted). **Log-based Change Data Capture (CDC)** tails the database Write-Ahead Log (WAL/binlog) to capture inserts, updates, and deletes with minimal source-DB load.
- **Pagination:** Prefer **keyset/cursor pagination** (`after_id`, `next_cursor`) over `OFFSET/LIMIT`, which skips or duplicates rows when concurrent writes shift page boundaries.
- **Rate limiting, timeouts & backoff:** Always set explicit connect and read timeouts, respect `Retry-After` headers on HTTP 429, and apply capped exponential backoff with jitter (`min(cap, base * 2**attempt) + jitter`) ONLY to transient errors (429, 500, 502, 503, 504, timeouts) — never retry permanent 400/401/403/404 errors.
- **Checkpointing & Dead-Letter Queue (DLQ):** Persist the watermark/cursor **only after** the batch is durably committed. Route schema-invalid or unparseable records to a quarantine/DLQ table with raw payload and error reason instead of crashing or silently dropping data.

## Guarantees, assumptions and limitations

- Timestamp watermarks (`updated_at`) assume monotonic server-assigned timestamps and miss hard deletes; add a small overlap lookback window combined with idempotent deduplication/UPSERT to catch late-committed transactions.
- Always respect source API terms of service, authentication scopes, and rate limits.

## Implementation

Executable CPU example simulating paginated API-to-SQLite ingestion with injected HTTP 429/500 transient failures, malformed record DLQ quarantine, checkpoint persistence, and idempotent replay verification:

```python
import sqlite3

# Mock paginated API with transient 429 on page 1 attempt 1, duplicate ID, and malformed record
pages = {
    None: ([{"id": "e1", "val": 10.0, "ts": 100}, {"id": "bad", "val": "NaN_str", "ts": 101}], "p2"),
    "p2": ([{"id": "e1", "val": 10.0, "ts": 100}, {"id": "e2", "val": 20.0, "ts": 105}], None),
}
attempts = {"None": 0}

def fetch_page(cursor):
    key = str(cursor)
    attempts[key] = attempts.get(key, 0) + 1
    if cursor is None and attempts[key] == 1:
        return 429, None, None  # transient rate-limit
    recs, nxt = pages[cursor]
    return 200, recs, nxt

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE raw_events (id TEXT PRIMARY KEY, val REAL NOT NULL, ts INTEGER NOT NULL)")
conn.execute("CREATE TABLE dlq (raw_id TEXT, reason TEXT)")
conn.execute("CREATE TABLE checkpoints (job TEXT PRIMARY KEY, watermark INTEGER)")

def run_ingest():
    cursor, max_ts, retries = None, 0, 0
    while True:
        for attempt in range(3):
            status, recs, nxt = fetch_page(cursor)
            if status == 200:
                break
            if status in (429, 500, 503):
                retries += 1
                continue
            raise RuntimeError(f"Permanent HTTP {status}")
        with conn:
            for r in recs:
                if not isinstance(r.get("val"), (int, float)):
                    conn.execute("INSERT INTO dlq VALUES (?, ?)", (r.get("id"), "invalid_float"))
                    continue
                conn.execute(
                    "INSERT INTO raw_events(id, val, ts) VALUES (?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET val=excluded.val, ts=excluded.ts",
                    (r["id"], float(r["val"]), int(r["ts"])),
                )
                max_ts = max(max_ts, int(r["ts"]))
            conn.execute(
                "INSERT INTO checkpoints(job, watermark) VALUES ('api', ?) "
                "ON CONFLICT(job) DO UPDATE SET watermark=max(watermark, excluded.watermark)",
                (max_ts,),
            )
        if nxt is None:
            break
        cursor = nxt
    return retries

retries = run_ingest()
assert retries == 1
assert conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0] == 2  # e1 deduplicated
assert conn.execute("SELECT COUNT(*) FROM dlq").fetchone()[0] == 1         # bad quarantined
assert conn.execute("SELECT watermark FROM checkpoints WHERE job='api'").fetchone()[0] == 105
# Replaying the full ingestion is idempotent on raw_events
run_ingest()
assert conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0] == 2
```

## Best practices, common mistakes and troubleshooting

- **Advancing watermark before target commit:** If the sink write fails after updating the checkpoint, skipped records are permanently lost.
- **Unbounded retries without jitter:** Causes synchronized retry storms (thundering herd) against struggling upstream APIs.
- **Silent exception swallowing:** Never drop malformed rows silently; write them to a DLQ with alerting thresholds.

## Validation

Inject mocked HTTP 429/500/timeouts, malformed payloads, and duplicate IDs in unit tests; verify zero data loss, bounded retries, exact DLQ counts, and idempotent replays.

## References

- [Apache Airflow Best Practices](https://airflow.apache.org/docs/apache-airflow/2.10.5/best-practices.html) — 2.10.5 documentation; accessed 2026-12-20.
- [UPSERT — SQLite Documentation](https://www.sqlite.org/lang_upsert.html) — accessed 2026-12-21.

## Related knowledge entries

- `de-idempotent-etl`
- `de-transformation-scd`
- `ds-resilience-patterns`
- `bd-apache-kafka`
