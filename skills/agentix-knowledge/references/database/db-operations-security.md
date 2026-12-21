---
{
  "id": "db-operations-security",
  "title": "Database operations and security: migrations, pooling, PITR, sharding and SQLi defense",
  "domain": "database",
  "subdomain": "Database operations",
  "tags": [
    "database-migrations",
    "connection-pooling",
    "backup-pitr",
    "sharding",
    "sql-injection",
    "least-privilege"
  ],
  "aliases": [
    "parameterized queries SQL injection",
    "point-in-time recovery",
    "read replicas and sharding",
    "expand-contract migration"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "db-relational-foundations",
    "db-transactions-concurrency"
  ],
  "related_entries": [
    "db-transactions-concurrency",
    "db-query-optimization",
    "cloud-security-finops"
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
      "title": "Write-Ahead Logging — SQLite Documentation",
      "url": "https://www.sqlite.org/wal.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "WAL durability and checkpointing fundamentals for backup consistency."
      ],
      "reuse": "Original summary and local parameterized-query check; no documentation mirrored."
    },
    {
      "title": "PostgreSQL 19 Documentation — 11.2. Index Types",
      "url": "https://www.postgresql.org/docs/current/indexes-types.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Operational indexing and maintenance considerations on live tables."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; executable parameterized-query SQL injection defense and versioned migration check."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative SQLite 3.50.4 parameterized query blocking SQL injection payload and idempotent versioned schema migration runner executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Database operations and security: migrations, pooling, PITR, sharding and SQLi defense

## Summary

Operate databases safely with expand-contract schema migrations, bounded connection pooling, tested Point-in-Time Recovery (PITR), read replicas before sharding, least-privilege roles, and strict parameterized queries to prevent SQL injection.

## Architecture and operational mechanisms

- **Schema migrations (expand-contract):** Version every DDL change in source control. For zero-downtime column renames/splits: (1) expand by adding the new nullable column, (2) dual-write & backfill, (3) switch reads, (4) contract by dropping the old column. Avoid long `ACCESS EXCLUSIVE` table locks (use `CREATE INDEX CONCURRENTLY` in PostgreSQL).
- **Connection pooling:** Each database connection consumes server RAM and process/thread slots (especially PostgreSQL). Place a pooler (PgBouncer / RDS Proxy) between serverless/microservices workers and the database.
- **Backup & Point-in-Time Recovery (PITR):** Combine periodic base backups with continuous WAL/binlog archiving to recover to any exact second before an accidental `DROP`/`DELETE`. **Untested backups are not backups** — run automated restore drills regularly.
- **Scaling ladder:** Query optimization & indexing → vertical scaling → **read replicas** (mind replication lag for read-your-writes!) → **table partitioning** (time/range within one server) → **sharding** (last resort: splits data across nodes by shard key, complicating cross-shard joins and transactions).
- **Security & SQLi defense:** Enforce least-privilege DB roles (separate migration admin, app read/write, analytics read-only), TLS in transit, and **always** bind user inputs with parameterized queries (`?` or `%s`) — never concatenate strings into SQL!

## Implementation

Executable **SQLite 3.50.4** example verifying parameterized query protection against a classic `' OR '1'='1` SQL injection payload and an idempotent versioned migration table:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE users (username TEXT PRIMARY KEY, role TEXT)")
conn.execute("INSERT INTO users VALUES ('alice', 'user'), ('admin', 'admin')")

# Parameterized query treats injection string purely as literal data -> returns 0 rows
malicious = "nobody' OR '1'='1"
safe_rows = conn.execute("SELECT username FROM users WHERE username = ?", (malicious,)).fetchall()
assert safe_rows == []
valid_rows = conn.execute("SELECT username FROM users WHERE username = ?", ("alice",)).fetchall()
assert valid_rows == [("alice",)]

# Idempotent versioned schema migration runner
conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)")
MIGRATIONS = [
    (1, "CREATE TABLE orders (id INTEGER PRIMARY KEY, total REAL)"),
    (2, "ALTER TABLE orders ADD COLUMN currency TEXT DEFAULT 'USD'"),
]
def apply_migrations():
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    with conn:
        for ver, ddl in MIGRATIONS:
            if ver not in applied:
                conn.execute(ddl)
                conn.execute("INSERT INTO schema_migrations VALUES (?)", (ver,))

apply_migrations()
apply_migrations()  # second run is an idempotent no-op
cols = [r[1] for r in conn.execute("PRAGMA table_info(orders)")]
assert cols == ["id", "total", "currency"]
```

## Best practices, common mistakes and troubleshooting

- **String interpolation (`f"SELECT ... WHERE id = {user_id}"`):** Opens critical SQL injection vulnerabilities; use parameterized queries for values and strict allowlists for dynamic table/column identifiers.
- **Sharding prematurely:** Introduces cross-shard joins, distributed transactions, and resharding pain; exhaust indexing, partitioning, and read replicas first.

## Validation

Test migrations forward and idempotently in CI, run periodic backup-restore drills, and enforce static checks banning string-formatted SQL.

## References

- [Write-Ahead Logging — SQLite Documentation](https://www.sqlite.org/wal.html) — accessed 2026-12-21.
- [PostgreSQL 19 Documentation — 11.2. Index Types](https://www.postgresql.org/docs/current/indexes-types.html) — 19 documentation; accessed 2026-12-21.

## Related knowledge entries

- `db-transactions-concurrency`
- `db-query-optimization`
- `cloud-security-finops`
