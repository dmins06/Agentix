---
{
  "id": "bd-foundations-hadoop",
  "title": "Big data foundations, data skew and Hadoop ecosystem architecture",
  "domain": "big-data",
  "subdomain": "Big data and Hadoop",
  "tags": [
    "big-data",
    "hadoop",
    "hdfs",
    "mapreduce",
    "data-skew",
    "yarn"
  ],
  "aliases": [
    "HDFS NameNode DataNode",
    "MapReduce shuffle sort",
    "horizontal vs vertical scaling",
    "Hive YARN"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "de-lakehouse-formats"
  ],
  "related_entries": [
    "bd-apache-spark",
    "de-lakehouse-formats",
    "ds-foundations-consistency"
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
      "title": "Apache Hadoop 3.3.5 — HDFS Architecture",
      "url": "https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/HdfsDesign.html",
      "version": "3.3.5 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "HDFS NameNode metadata management, DataNode block storage, rack-aware replication and data locality principles."
      ],
      "reuse": "Original summary and local MapReduce simulation; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local deterministic MapReduce and skew-detection simulation (not a real Hadoop cluster)."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative local MapReduce word-count and partition skew-ratio detection simulation executed on CPU; clearly labeled as simulation, not cluster execution.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Big data foundations, data skew and Hadoop ecosystem architecture

## Summary

Understand distributed storage and processing fundamentals—horizontal vs vertical scaling, partitioning, replication, data locality, serialization, compression, and data skew—and distinguish classical Hadoop (HDFS, MapReduce, YARN, Hive) from modern cloud-native object-storage lakehouses.

## Definition and architecture

- **Volume, velocity, variety & scaling:** Vertical scaling (bigger single machine) is simplest and often sufficient up to terabytes on modern NVMe/RAM hardware (e.g., DuckDB/PostgreSQL); horizontal scaling distributes data and compute across nodes via **partitioning** (sharding) and **replication** (fault tolerance), introducing network shuffle, serialization, and coordination overhead.
- **Hadoop ecosystem (historical vs modern):**
  - **HDFS:** Single logical **NameNode** manages namespace/block metadata in RAM; **DataNodes** store large immutable blocks (128 MB default) replicated across racks (3× default). Designed for streaming high-throughput reads and **data locality** (moving compute to storage).
  - **MapReduce:** Batch model (`Map → Shuffle & Sort by key → Reduce`) writing intermediate results to disk between every stage — durable but slow for iterative analytics and largely superseded by in-memory DAG engines like Apache Spark.
  - **YARN & Hive:** YARN schedules cluster resources; Hive introduced SQL over HDFS and the Hive Metastore (still widely used in modern lakehouses alongside Iceberg/Delta).
  - **Modern shift:** Cloud deployments decouple compute from storage (S3/GCS/ADLS object storage + elastic Spark/Trino/Kubernetes compute) rather than running self-managed HDFS clusters.
- **Data skew:** When one partition key (e.g., `null` or a celebrity user ID) holds orders of magnitude more records than others, one straggler worker bottlenecks the entire distributed job.

## Implementation

Executable CPU **simulation** (not a real Hadoop cluster) demonstrating MapReduce word counting (`map → shuffle → reduce`) and automated partition skew detection:

```python
from collections import defaultdict

# Deterministic local MapReduce simulation (conceptual; not a cluster test)
docs = ["spark kafka flink", "spark spark skew", "kafka spark"]
mapped = [(w, 1) for doc in docs for w in doc.split()]
shuffled = defaultdict(list)
for k, v in mapped:
    shuffled[k].append(v)
reduced = {k: sum(vs) for k, vs in shuffled.items()}
assert reduced == {"spark": 4, "kafka": 2, "flink": 1, "skew": 1}

# Partition skew detection: max_partition / mean_partition > 2.5 flags severe skew
partition_counts = {"p0": 100, "p1": 105, "p2": 95, "p3": 900}
mean_cnt = sum(partition_counts.values()) / len(partition_counts)
skew_ratio = max(partition_counts.values()) / mean_cnt
assert skew_ratio == 3.0 and skew_ratio > 2.5
```

## Best practices, common mistakes and troubleshooting

- **Small files in HDFS:** Every file/block consumes NameNode RAM; millions of 1 KB files exhaust NameNode memory long before disk fills.
- **Ignoring single-node scaling first:** Do not spin up a distributed cluster for a 10 GB dataset that DuckDB or PyArrow processes in seconds on one node.

## Validation

Measure partition key histograms before distributed joins/aggregations to catch skew early, and compare local single-node baselines before committing to distributed infrastructure.

## References

- [Apache Hadoop 3.3.5 — HDFS Architecture](https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/HdfsDesign.html) — 3.3.5 documentation; accessed 2026-12-21.

## Related knowledge entries

- `bd-apache-spark`
- `de-lakehouse-formats`
- `ds-foundations-consistency`
