---
{
  "id": "db-query-optimization",
  "title": "SQL query optimization: EXPLAIN plans, join algorithms, indexes and N+1",
  "domain": "database",
  "subdomain": "Query optimization",
  "tags": [
    "query-optimization",
    "explain-plan",
    "b-tree-index",
    "covering-index",
    "cardinality",
    "n-plus-one"
  ],
  "aliases": [
    "SQL query optimization",
    "PostgreSQL indexing",
    "EXPLAIN ANALYZE",
    "composite and partial indexes"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "db-relational-foundations",
    "db-advanced-sql"
  ],
  "related_entries": [
    "db-advanced-sql",
    "db-engine-selection",
    "db-operations-security"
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
      "title": "PostgreSQL 19 Documentation — 14.1. Using EXPLAIN",
      "url": "https://www.postgresql.org/docs/current/using-explain.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Query planner cost estimation, EXPLAIN vs EXPLAIN ANALYZE execution semantics (ANALYZE executes the query), scan and join strategies."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "PostgreSQL 19 Documentation — 11.2. Index Types",
      "url": "https://www.postgresql.org/docs/current/indexes-types.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "B-tree, Hash, GiST, GIN and BRIN index structures, leftmost composite prefix and partial/covering indexes."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; EXPLAIN QUERY PLAN comparison before/after covering composite index."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative SQLite 3.50.4 EXPLAIN QUERY PLAN transition from full SCAN to SEARCH USING COVERING INDEX and result equivalence verified on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# SQL query optimization: EXPLAIN plans, join algorithms, indexes and N+1

## Summary

Diagnose slow queries using execution plans (`EXPLAIN` / `EXPLAIN ANALYZE` safely), match B-tree, composite, partial, and covering indexes to predicate selectivity, understand nested-loop vs hash vs merge joins, keep planner statistics fresh, and eliminate application-level N+1 queries.

## Definition and mechanism

- **Query lifecycle:** `SQL → Parser → Rewriter → Cost-Based Optimizer (uses table statistics & cardinality/selectivity estimates) → Physical Plan → Executor`.
- **`EXPLAIN` vs `EXPLAIN ANALYZE`:** `EXPLAIN` shows estimated costs without running the statement. **`EXPLAIN ANALYZE` actually executes the statement** to measure real row counts and timings — wrap `INSERT`/`UPDATE`/`DELETE` inside `BEGIN; EXPLAIN ANALYZE ...; ROLLBACK;` and never run destructive queries carelessly in production!
- **Access & join operators:**
  - **Sequential Scan** (optimal when reading >15–20% of a table), **Index Scan** (selective lookups), **Bitmap Index Scan** (PostgreSQL combining multiple indexes or medium selectivity), **Index-Only / Covering Scan** (all queried columns live in the index).
  - **Nested Loop Join** (small outer set + indexed inner lookup), **Hash Join** (equi-joins on large unsorted inputs), **Merge Join** (pre-sorted/indexed inputs).
- **Index types & trade-offs:**
  - **B-tree** (default: equality, ranges `<, >, BETWEEN`, `ORDER BY`, prefix `LIKE 'abc%'`). **Composite index `(a, b)`** obeys the leftmost prefix rule (helps `a` and `(a, b)`, not `b` alone) — put equality columns first, range columns last.
  - **Partial index** (`WHERE status = 'open'`): tiny index covering only hot subset.
  - **Covering index** (`INCLUDE (col)` in PostgreSQL or extra trailing columns): avoids heap table fetches.
  - **Write overhead:** Every index slows `INSERT`/`UPDATE`/`DELETE` and consumes storage/WAL; drop unused indexes.
- **N+1 query problem:** Fetching \(N\) parent rows in 1 query and then issuing \(N\) separate `SELECT`s in a loop; fix via `JOIN`, `WHERE id IN (...)`, or batched eager loading.

## Implementation

Executable **SQLite 3.50.4** example verifying `EXPLAIN QUERY PLAN` transition from full table `SCAN` to `SEARCH ... USING COVERING INDEX` with identical query results:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, cust_id INTEGER, status TEXT, amount REAL)")
conn.executemany(
    "INSERT INTO orders VALUES (?, ?, ?, ?)",
    [(i, i % 50, "open" if i % 7 == 0 else "closed", float(i % 100)) for i in range(1, 2001)],
)
query = "SELECT amount FROM orders WHERE cust_id = 7 AND status = 'open'"

plan_before = " ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + query).fetchall())
res_before = conn.execute(query).fetchall()
assert "SCAN orders" in plan_before

# Covering composite index (cust_id, status, amount)
conn.execute("CREATE INDEX idx_orders_cov ON orders(cust_id, status, amount)")
conn.execute("ANALYZE")

plan_after = " ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + query).fetchall())
res_after = conn.execute(query).fetchall()
assert "COVERING INDEX idx_orders_cov" in plan_after
assert sorted(res_before) == sorted(res_after) and len(res_after) > 0
```

## Best practices, common mistakes and troubleshooting

- **Non-sargable predicates:** Writing `WHERE LOWER(email) = '...'` or `WHERE YEAR(created_at) = 2026` disables standard B-tree index usage; use range predicates (`created_at >= '2026-01-01' AND created_at < '2027-01-01'`) or expression/functional indexes.
- **Stale planner statistics:** After bulk loads, run `ANALYZE` so cardinality estimates reflect actual data distribution and avoid bad nested-loop plans.
- **Over-indexing write-heavy tables:** Measure write amplification before adding redundant indexes.

## Validation

Always verify result equivalence before/after query rewrites or index changes, and inspect `EXPLAIN` plans on realistic row counts (tiny 10-row tables often choose sequential scan regardless of indexes).

## References

- [PostgreSQL 19 Documentation — 14.1. Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html) — 19 documentation; accessed 2026-12-21.
- [PostgreSQL 19 Documentation — 11.2. Index Types](https://www.postgresql.org/docs/current/indexes-types.html) — 19 documentation; accessed 2026-12-21.

## Related knowledge entries

- `db-advanced-sql`
- `db-engine-selection`
- `db-operations-security`
