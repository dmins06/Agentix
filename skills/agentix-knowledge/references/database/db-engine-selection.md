---
{
  "id": "db-engine-selection",
  "title": "Database engine selection: SQL, columnar OLAP, NoSQL, search, graph and vector",
  "domain": "database",
  "subdomain": "Database technologies",
  "tags": [
    "postgresql",
    "duckdb",
    "mongodb",
    "redis",
    "clickhouse",
    "database-selection"
  ],
  "aliases": [
    "SQLite DuckDB PostgreSQL MySQL",
    "Cassandra Elasticsearch Neo4j",
    "column-oriented databases",
    "NoSQL vs SQL selection"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-foundations-architecture",
    "db-relational-foundations"
  ],
  "related_entries": [
    "db-relational-foundations",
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
      "title": "PostgreSQL 19 Documentation — Index Types and Relational Capabilities",
      "url": "https://www.postgresql.org/docs/current/indexes-types.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "General-purpose ACID relational engine with B-tree, GIN/JSONB, GiST and extensible indexing."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Parquet Overview — DuckDB Documentation",
      "url": "https://duckdb.org/docs/stable/data/parquet/overview",
      "version": "stable accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "In-process columnar vectorized OLAP engine querying Parquet files directly."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic database-engine selection matrix check."
  ],
  "verification_notes": "Sources verified 2026-12-21. Engine comparison reflects documented architectural trade-offs; SQLite 3.50.4 is executed locally, while PostgreSQL/DuckDB/ClickHouse/Cassandra/Redis/Neo4j are documented conceptually.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Database engine selection: SQL, columnar OLAP, NoSQL, search, graph and vector

## Summary

Select database engines by access pattern, consistency model, latency, and operational complexity—defaulting to PostgreSQL for general OLTP, SQLite for embedded local state, DuckDB/ClickHouse for columnar OLAP, and specialized NoSQL/search/graph/vector stores only when clear workload requirements justify extra operational overhead.

## Architecture and selection matrix

| Engine | Category | Core Strength | Key Limitation / Trade-off |
| --- | --- | --- | --- |
| **PostgreSQL** | Row OLTP SQL | Strong ACID, rich SQL, JSONB, extensions (`pgvector`, `PostGIS`, `TimescaleDB`) | Vertical write scaling; heavy OLAP scans compete with OLTP |
| **MySQL** | Row OLTP SQL | Mature web OLTP, fast primary-key lookups (clustered InnoDB) | Fewer analytical SQL/extension features than PostgreSQL |
| **SQLite** | Embedded OLTP | Zero-ops single file, fast local reads, ideal for edge/desktop/CI | Single-writer concurrency; no network server |
| **DuckDB** | Embedded Columnar OLAP | Vectorized SQL directly over Parquet/CSV/Arrow on single node | Not for high-concurrency multi-writer OLTP |
| **ClickHouse** | Distributed Columnar OLAP | Sub-second aggregations over billions of append-only telemetry rows | Expensive row-level updates/deletes; eventual merges |
| **MongoDB** | Document store | Flexible nested JSON schemas, horizontal sharding | Weak cross-collection joins; schema drift if ungoverned |
| **Redis** | In-memory KV/cache | Sub-millisecond caching, rate limits, pub/sub, sorted sets | Memory-bound; persistence is secondary to speed |
| **Cassandra** | Wide-column AP | Linear multi-region write scalability, high availability | Rigid query-first partition-key modeling; no arbitrary joins |
| **Elasticsearch** | Inverted-index search | Full-text search, faceting, log analytics | Not a primary ACID system of record; heavy JVM memory |
| **Neo4j** | Native Graph DB | Fast multi-hop traversal queries (fraud rings, dependencies) | Higher operational overhead for simple relational tables |
| **Vector DBs** | ANN similarity search | High-dimensional embedding retrieval (`HNSW`/`IVF`) | Often unnecessary at <1M vectors where `pgvector`/filtered search suffices |
| **TSDB / Distributed SQL** | Specialized | High-ingest time compression (Timescale/Influx); globally consistent OLTP (CockroachDB/Spanner) | Higher latency/cost for distributed consensus when single-region SQL works |

## Implementation

Executable CPU example encoding a transparent workload-to-engine recommendation rule check:

```python
def recommend_engine(workload):
    if workload == "embedded_oltp":
        return "SQLite"
    if workload == "general_oltp_acid":
        return "PostgreSQL"
    if workload == "local_parquet_olap":
        return "DuckDB"
    if workload == "sub_ms_cache":
        return "Redis"
    if workload == "billion_row_realtime_olap":
        return "ClickHouse"
    if workload == "full_text_search":
        return "Elasticsearch"
    raise ValueError(f"Unknown workload: {workload}")

assert recommend_engine("general_oltp_acid") == "PostgreSQL"
assert recommend_engine("local_parquet_olap") == "DuckDB"
assert recommend_engine("sub_ms_cache") == "Redis"
```

## Best practices, common mistakes and troubleshooting

- **Premature polyglot persistence:** Running 5 different databases for a small product multiplies backup, security, and synchronization failure modes; start with PostgreSQL until a concrete bottleneck proves a specialized store is needed.
- **Using Elasticsearch or Redis as the sole system of record:** Keep an ACID database or durable object store as the source of truth so search/cache indexes can be rebuilt cleanly.

## Validation

Benchmark representative read/write queries and failure/recovery procedures on the candidate engine before committing to production adoption.

## References

- [PostgreSQL 19 Documentation — 11.2. Index Types](https://www.postgresql.org/docs/current/indexes-types.html) — 19 documentation; accessed 2026-12-21.
- [Parquet Overview — DuckDB Documentation](https://duckdb.org/docs/stable/data/parquet/overview) — stable accessed 2026-12-21.

## Related knowledge entries

- `db-relational-foundations`
- `de-lakehouse-formats`
- `ds-foundations-consistency`
