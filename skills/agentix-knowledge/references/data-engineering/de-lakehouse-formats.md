---
{
  "id": "de-lakehouse-formats",
  "title": "Data warehouse, data lake, lakehouse, Medallion architecture and Parquet",
  "domain": "data-engineering",
  "subdomain": "Modern data platforms",
  "tags": [
    "lakehouse",
    "medallion-architecture",
    "parquet",
    "apache-iceberg",
    "delta-lake",
    "partitioning"
  ],
  "aliases": [
    "data warehouse vs data lake",
    "Bronze Silver Gold",
    "Parquet Avro ORC",
    "small-file compaction"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-foundations-architecture"
  ],
  "related_entries": [
    "de-foundations-architecture",
    "bd-apache-spark",
    "cloud-aws-data-engineering"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pyarrow": [
      "26.0.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Overview — Apache Parquet",
      "url": "https://parquet.apache.org/docs/overview/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Columnar storage layout, row-group statistics for predicate pushdown, column projection and compression efficiency."
      ],
      "reuse": "Original summary and local PyArrow example; no documentation mirrored."
    },
    {
      "title": "Spec — Apache Iceberg",
      "url": "https://iceberg.apache.org/spec/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Open table format snapshot isolation, hidden partitioning, schema evolution and time-travel metadata."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Welcome to the Delta Lake documentation",
      "url": "https://docs.delta.io/latest/delta-intro.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "ACID transaction log over Parquet files enabling lakehouse reliability, compaction and time travel."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, PyArrow 26.0.1; local temporary partitioned Parquet Bronze->Silver->Gold workflow."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative PyArrow 26.0.1 partitioned Parquet write/read, column projection, predicate pushdown, and Bronze->Silver->Gold transformation executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Data warehouse, data lake, lakehouse, Medallion architecture and Parquet

## Summary

Choose between data warehouses (managed SQL analytics), data lakes (raw object storage), and lakehouses (open table formats like Iceberg/Delta/Hudi over Parquet) by workload; structure pipelines in Medallion Bronze/Silver/Gold layers and prevent small-file degradation via partitioning, clustering, and compaction.

## Definition and architecture

- **Data Warehouse vs Data Lake vs Lakehouse:**
  - **Data Warehouse** (BigQuery, Redshift, Snowflake): Managed SQL storage + compute, strong schema-on-write, fast BI, higher storage/egress lock-in.
  - **Data Lake** (S3/GCS/ADLS raw files): Cheap object storage for structured/unstructured files, schema-on-read, lacks native ACID transactions or row-level updates.
  - **Data Lakehouse** (Apache Iceberg, Delta Lake, Apache Hudi over Parquet): Adds an ACID metadata transaction log, snapshot isolation, schema evolution, time travel, and hidden partitioning directly on open object storage.
- **Medallion Architecture:**
  - **Bronze (Raw):** Immutable append-only landing zone preserving exact source payloads for replayability.
  - **Silver (Cleaned/Conformed):** Deduplicated, schema-enforced, typed, enriched tables (often Parquet/Iceberg).
  - **Gold (Curated/Serving):** Business-level star-schema aggregates, data marts, and ML feature tables.
- **File formats:**
  - **Parquet / ORC (columnar):** Optimal for analytical scans (read only needed columns, skip row groups via min/max stats, high dictionary/RLE + Zstd/Snappy compression).
  - **Avro (row-oriented + embedded schema):** Optimal for streaming/write-heavy ingestion and Kafka Schema Registry.
  - **CSV / JSON:** Human-readable interchange only — lack native types, columnar projection, and compression efficiency; convert to Parquet/Iceberg after Bronze.

## Operational considerations and failure modes

- **Small-file problem:** Streaming micro-batches writing thousands of tiny (<1 MB) Parquet files saturate object-store listing/metadata APIs and crush query planning. Target 128 MB–1 GB Parquet files via periodic **compaction** (`OPTIMIZE` / `rewrite_data_files`).
- **Over-partitioning:** Partitioning by high-cardinality keys (e.g., `user_id` or `second`) creates millions of tiny files; partition by low-cardinality coarse keys (`event_date`) and use **clustering / Z-ordering** for high-cardinality filter columns.

## Implementation

Executable CPU example using **PyArrow 26.0.1** demonstrating Bronze (raw JSON rows) → Silver (typed, deduplicated, Snappy-compressed Hive-partitioned Parquet) → Gold (column-pruned, partition-filtered aggregate):

```python
import tempfile
from pathlib import Path
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# Bronze: raw records with duplicate and dirty string amount
bronze = [
    {"id": "1", "dt": "2026-01-01", "region": "N", "amount": "10.5"},
    {"id": "1", "dt": "2026-01-01", "region": "N", "amount": "10.5"},  # duplicate
    {"id": "2", "dt": "2026-01-02", "region": "S", "amount": "25.0"},
]

# Silver: deduplicated & strongly typed Arrow Table
seen, silver_rows = set(), []
for r in bronze:
    if r["id"] not in seen:
        seen.add(r["id"])
        silver_rows.append({"id": r["id"], "dt": r["dt"], "region": r["region"], "amount": float(r["amount"])})

table = pa.Table.from_pylist(silver_rows)
with tempfile.TemporaryDirectory() as tmp:
    silver_dir = Path(tmp) / "silver"
    pq.write_to_dataset(table, root_path=silver_dir, partition_cols=["dt"], compression="snappy")

    # Gold: partition-pruned + column-projected read (only dt='2026-01-02', only 'amount')
    dataset = ds.dataset(silver_dir, format="parquet", partitioning="hive")
    filtered = dataset.to_table(columns=["amount"], filter=ds.field("dt") == "2026-01-02")
    assert filtered.column_names == ["amount"]
    assert filtered.num_rows == 1
    assert filtered["amount"][0].as_py() == 25.0
```

## Best practices, common mistakes and troubleshooting

- **Storing analytics tables as gzipped CSV:** Forces full-file sequential decompression and string parsing on every query; convert to Zstd/Snappy Parquet.
- **Skipping table maintenance:** Schedule regular compaction and old-snapshot expiration (`VACUUM` / `expire_snapshots`) on Delta/Iceberg tables to control metadata and storage cost.

## Validation

Inspect Parquet footer metadata (`pq.read_metadata`), verify row-group sizes, and test partition pruning and column projection on local datasets before scaling to cloud object storage.

## References

- [Overview — Apache Parquet](https://parquet.apache.org/docs/overview/) — latest accessed 2026-12-21.
- [Spec — Apache Iceberg](https://iceberg.apache.org/spec/) — latest accessed 2026-12-21.
- [Welcome to the Delta Lake documentation](https://docs.delta.io/latest/delta-intro.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-foundations-architecture`
- `bd-apache-spark`
- `cloud-aws-data-engineering`
