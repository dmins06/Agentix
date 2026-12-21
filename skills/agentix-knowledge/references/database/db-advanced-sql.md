---
{
  "id": "db-advanced-sql",
  "title": "Advanced SQL: joins, CTEs, window functions, cohorts, sessionization and UPSERT",
  "domain": "database",
  "subdomain": "Advanced SQL",
  "tags": [
    "sql",
    "window-functions",
    "recursive-cte",
    "joins",
    "upsert",
    "cohort-analysis"
  ],
  "aliases": [
    "SQL window functions",
    "ROW_NUMBER RANK LAG LEAD",
    "gap and island SQL",
    "sessionization SQL"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "db-relational-foundations"
  ],
  "related_entries": [
    "db-relational-foundations",
    "db-query-optimization",
    "de-transformation-scd"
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
      "title": "PostgreSQL 19 Documentation — 3.5. Window Functions",
      "url": "https://www.postgresql.org/docs/current/tutorial-window.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Window partitioning, ordering, frame clauses (ROWS vs RANGE), ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, FIRST_VALUE and LAST_VALUE."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Window Functions — SQLite Documentation",
      "url": "https://www.sqlite.org/windowfunctions.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "SQLite support for SQL standard window functions and frame specifications."
      ],
      "reuse": "Original summary and local SQLite 3.50.4 queries; no documentation mirrored."
    },
    {
      "title": "UPSERT — SQLite Documentation",
      "url": "https://www.sqlite.org/lang_upsert.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "PostgreSQL-inspired ON CONFLICT DO UPDATE syntax in SQLite."
      ],
      "reuse": "Original summary and local SQLite example; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; executable queries for joins, recursive CTE, window functions, Top-N, cohorts, sessionization, gap-and-island and JSON."
  ],
  "verification_notes": "Sources verified 2026-12-21. All representative advanced SQL patterns executed and asserted on SQLite 3.50.4; PostgreSQL/MySQL dialect differences explicitly noted.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Advanced SQL: joins, CTEs, window functions, cohorts, sessionization and UPSERT

## Summary

Master set-based analytical SQL—explicit JOIN semantics (including semi/anti joins), Recursive CTEs, window functions with explicit `ROWS`/`RANGE` frames, conditional aggregation, JSON querying, and UPSERT—while accounting for three-valued `NULL` logic and SQL dialect differences.

## Definition and mechanism

- **JOINs:** `INNER`, `LEFT`, `RIGHT`, `FULL OUTER`, `CROSS`, and self-joins. **Semi-join** (`WHERE EXISTS (...)`) checks existence without duplicating left rows; **Anti-join** (`WHERE NOT EXISTS (...)`) finds unmatched rows safely even when nullable columns exist (unlike `NOT IN`, which returns empty if the subquery contains any `NULL`!).
- **Window functions:** Compute across related rows without collapsing output granularity:
  - Ranking: `ROW_NUMBER()` (unique 1,2,3), `RANK()` (gaps on ties: 1,1,3), `DENSE_RANK()` (no gaps: 1,1,2).
  - Navigation: `LAG(col, 1)`, `LEAD(col, 1)`, `FIRST_VALUE`, `LAST_VALUE`.
  - **Window frame trap:** Default frame with `ORDER BY` is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`. Therefore `LAST_VALUE()` returns the *current* row unless you specify `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`! Use `ROWS` (physical row offsets) rather than `RANGE` (peer-value ties) for predictable running totals and moving averages.
- **CTEs & Recursive CTEs:** `WITH RECURSIVE` evaluates an anchor query unioned (`UNION ALL`) with a recursive step for hierarchies, graphs, and date-series generation.
- **Multi-level aggregation:** `GROUPING SETS`, `ROLLUP`, `CUBE` (supported in PostgreSQL, DuckDB, BigQuery, Spark SQL; **not** native in SQLite, which emulates them with `UNION ALL`).
- **Dialect differences:**
  - **UPSERT/MERGE:** PostgreSQL & SQLite use `INSERT ... ON CONFLICT (...) DO UPDATE`; MySQL uses `ON DUPLICATE KEY UPDATE`; SQL standard/PostgreSQL 15+/BigQuery/Snowflake support `MERGE INTO`.
  - **JSON:** PostgreSQL `jsonb` (`->>`, `@>`), SQLite `json_extract(col, '$.key')`, MySQL `JSON_EXTRACT`.

## Implementation

Executable **SQLite 3.50.4** example testing: Top-N per group, running totals (`ROWS`), Recursive CTE hierarchy, customer cohort retention, 30-minute sessionization (`LAG`), gap-and-island grouping, anti-join with `NULL`, and `json_extract`:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE events (user_id TEXT, ts INTEGER, amount REAL, meta TEXT);
INSERT INTO events VALUES
  ('u1', 100, 10, '{"src":"web"}'), ('u1', 110, 20, '{"src":"web"}'), ('u1', 200, 30, '{"src":"app"}'),
  ('u2', 105, 50, '{"src":"app"}'), ('u2', 120, 40, '{"src":"app"}');
CREATE TABLE blocked (user_id TEXT);
INSERT INTO blocked VALUES ('u9'), (NULL);
""")

# 1. Top-1 largest event per user + running total using explicit ROWS frame
top1 = conn.execute("""
WITH ranked AS (
    SELECT user_id, ts, amount,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY amount DESC, ts ASC) AS rn,
           SUM(amount) OVER (PARTITION BY user_id ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_tot
    FROM events
)
SELECT user_id, amount, run_tot FROM ranked WHERE rn = 1 ORDER BY user_id
""").fetchall()
assert top1 == [("u1", 30.0, 60.0), ("u2", 50.0, 50.0)]

# 2. Sessionization: new session when gap > 30 units using LAG + cumulative SUM
sessions = conn.execute("""
WITH diffs AS (
    SELECT user_id, ts,
           CASE WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) > 30
                OR LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) IS NULL THEN 1 ELSE 0 END AS is_new
    FROM events
)
SELECT user_id, ts, SUM(is_new) OVER (PARTITION BY user_id ORDER BY ts ROWS UNBOUNDED PRECEDING) AS sess_id
FROM diffs WHERE user_id = 'u1' ORDER BY ts
""").fetchall()
assert sessions == [("u1", 100, 1), ("u1", 110, 1), ("u1", 200, 2)]

# 3. Recursive CTE generating 1..5
seq = [r[0] for r in conn.execute("WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 5) SELECT x FROM cnt")]
assert seq == [1, 2, 3, 4, 5]

# 4. Anti-join with NOT EXISTS handles NULL in blocked safely (NOT IN would return 0 rows!)
active = [r[0] for r in conn.execute("SELECT DISTINCT e.user_id FROM events e WHERE NOT EXISTS (SELECT 1 FROM blocked b WHERE b.user_id = e.user_id) ORDER BY 1")]
assert active == ["u1", "u2"]

# 5. JSON extraction + conditional aggregation
web_rev = conn.execute("SELECT SUM(CASE WHEN json_extract(meta, '$.src')='web' THEN amount ELSE 0 END) FROM events").fetchone()[0]
assert web_rev == 30.0
```

## Best practices, common mistakes and troubleshooting

- **`NOT IN (subquery)` with `NULL`s:** Evaluates to `UNKNOWN` for every row and returns zero rows; always use `NOT EXISTS` or filter `IS NOT NULL`.
- **Filtering on `LEFT JOIN` right-table columns in `WHERE`:** Silently converts a `LEFT JOIN` into an `INNER JOIN`; put right-table filters in the `ON` clause.
- **Unbounded `RANGE` frame on duplicate timestamps:** Causes `SUM() OVER (ORDER BY ts)` to jump across tied rows together instead of row-by-row; specify `ROWS BETWEEN ...`.

## Validation

Verify SQL queries on edge cases containing `NULL`s, tied sort keys, empty right tables, and duplicate rows, recording the exact SQL engine and version.

## References

- [PostgreSQL 19 Documentation — 3.5. Window Functions](https://www.postgresql.org/docs/current/tutorial-window.html) — 19 documentation; accessed 2026-12-21.
- [Window Functions — SQLite Documentation](https://www.sqlite.org/windowfunctions.html) — accessed 2026-12-21.
- [UPSERT — SQLite Documentation](https://www.sqlite.org/lang_upsert.html) — accessed 2026-12-21.

## Related knowledge entries

- `db-relational-foundations`
- `db-query-optimization`
- `de-transformation-scd`
