---
{
  "id": "bd-apache-spark",
  "title": "Apache Spark: execution model, Catalyst, AQE, shuffles, partitioning and Structured Streaming",
  "domain": "big-data",
  "subdomain": "Apache Spark",
  "tags": [
    "apache-spark",
    "spark-sql",
    "shuffle",
    "broadcast-join",
    "partitioning",
    "structured-streaming"
  ],
  "aliases": [
    "Spark partitioning",
    "Spark shuffle optimization",
    "repartition vs coalesce",
    "Adaptive Query Execution"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "bd-foundations-hadoop",
    "de-lakehouse-formats"
  ],
  "related_entries": [
    "bd-foundations-hadoop",
    "de-lakehouse-formats",
    "bd-stream-processing-flink"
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
      "title": "Performance Tuning — Spark 4.3.0 Documentation",
      "url": "https://spark.apache.org/docs/latest/sql-performance-tuning.html",
      "version": "4.3.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Catalyst optimization, Adaptive Query Execution (AQE) coalescing post-shuffle partitions, broadcast hash joins, skew join handling and caching."
      ],
      "reuse": "Original summary and local simulation; no documentation mirrored."
    },
    {
      "title": "Structured Streaming Programming Guide — Spark 4.3.0 Documentation",
      "url": "https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html",
      "version": "4.3.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Event-time watermarks, stateful streaming checkpoints and micro-batch execution semantics."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local hash-partitioned join & key-salting skew mitigation simulation (PySpark/Java not installed)."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative local hash-partitioning and salted-key skew mitigation simulation executed on CPU; PySpark runtime not installed locally (clearly labeled simulation).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Apache Spark: execution model, Catalyst, AQE, shuffles, partitioning and Structured Streaming

## Summary

Optimize Apache Spark jobs by minimizing wide-dependency network shuffles, using DataFrames/Spark SQL (Catalyst + AQE) over raw RDDs, applying broadcast joins for small dimensions, choosing `coalesce` vs `repartition` deliberately, pushing filters to Parquet, and managing checkpoints/watermarks in Structured Streaming.

## Definition and architecture

- **Execution hierarchy:** **Driver** plans the DAG and coordinates **Executors** via a Cluster Manager (Kubernetes/YARN/Standalone). Each **Action** (`count`, `write`) triggers a **Job**, split at **wide dependencies** (shuffles like `groupBy`, `join`, `repartition`) into **Stages**, each running parallel **Tasks** (one task per partition). **Transformations** (`filter`, `select`, `map`) are **lazily evaluated** until an action runs.
- **RDD vs DataFrame/Spark SQL:** Prefer DataFrames/Spark SQL — **Catalyst** optimizes logical/physical plans (predicate pushdown into Parquet, column pruning, constant folding) and **Tungsten** operates on off-heap binary memory. Python UDFs serialize rows through Python workers (slow); use built-in SQL expressions or Pandas/Arrow UDFs.
- **Shuffle & join optimization:**
  - **Broadcast Hash Join:** Broadcasts a small table (< `autoBroadcastJoinThreshold`, e.g., 10 MB) to every executor, eliminating the shuffle of the large table!
  - **Adaptive Query Execution (AQE):** Dynamically coalesces tiny post-shuffle partitions, converts sort-merge joins to broadcast joins at runtime, and splits skewed partitions automatically.
  - **Key salting:** Manually appends a random salt `0..S-1` to hot skewed keys (and replicates the small side `S` times) when AQE cannot resolve extreme skew.
- **`repartition(n)` vs `coalesce(n)`:** `repartition` triggers a **full network shuffle** to increase or evenly rebalance partitions. `coalesce` reduces partition count **without a full shuffle** by merging local partitions (fast before writing output files, but can worsen skew if uneven).
- **Caching & Structured Streaming:** `cache()`/`persist()` only when a DataFrame is reused multiple times (and `unpersist()` afterward). Structured Streaming tracks state and offsets in durable **checkpoint** directories and bounds stateful window memory via **event-time watermarks**.

## Implementation

Executable CPU **simulation** (PySpark/Java not installed locally; conceptual validation only) showing how **key salting** distributes a skewed hot key across `S=4` partitions while preserving exact aggregated totals:

```python
from collections import defaultdict

# Skewed dataset: key 'HOT' has 800 rows, keys 'k1'..'k4' have 20 rows each
rows = [("HOT", 1)] * 800 + [(f"k{i}", 1) for i in range(1, 5) for _ in range(20)]

# Unsalted hash partitioning concentrates 800 rows on one worker
unsalted = defaultdict(int)
for k, v in rows:
    unsalted[k] += v
max_unsalted_load = max(unsalted.values())

# Salted two-stage aggregation (salt factor S=4) splits HOT across 4 sub-keys
S = 4
stage1 = defaultdict(int)
for idx, (k, v) in enumerate(rows):
    salted_key = (k, idx % S) if k == "HOT" else (k, 0)
    stage1[salted_key] += v
max_salted_load = max(stage1.values())

# Stage 2 merges salted sub-aggregates back to exact original key totals
stage2 = defaultdict(int)
for (k, _), partial in stage1.items():
    stage2[k] += partial

assert max_unsalted_load == 800 and max_salted_load == 200
assert dict(stage2) == dict(unsalted)
```

## Best practices, common mistakes and troubleshooting

- **Calling `.collect()` on a huge DataFrame:** Pulls all partitions into Driver RAM and causes `OutOfMemoryError`; use `.take(n)` or write to storage.
- **Unbounded `spark.sql.shuffle.partitions = 200`:** Too large for tiny datasets (200 tiny files) and too small for multi-TB shuffles; enable AQE (`spark.sql.adaptive.enabled=true`).
- **Missing watermark in Structured Streaming aggregations:** State store grows unboundedly until executors OOM.

## Validation

Inspect `df.explain(True)` for predicate pushdown, `BroadcastHashJoin`, and unexpected shuffles; monitor Spark UI stage task duration percentiles (p50 vs max) for skew.

## References

- [Performance Tuning — Spark 4.3.0 Documentation](https://spark.apache.org/docs/latest/sql-performance-tuning.html) — 4.3.0 documentation; accessed 2026-12-21.
- [Structured Streaming Programming Guide — Spark 4.3.0 Documentation](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html) — 4.3.0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `bd-foundations-hadoop`
- `de-lakehouse-formats`
- `bd-stream-processing-flink`
