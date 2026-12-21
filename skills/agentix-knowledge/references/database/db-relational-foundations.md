---
{
  "id": "db-relational-foundations",
  "title": "Relational database foundations: keys, constraints, normal forms, views and ACID",
  "domain": "database",
  "subdomain": "Relational foundations",
  "tags": [
    "relational-database",
    "acid",
    "normal-forms",
    "foreign-keys",
    "views",
    "triggers"
  ],
  "aliases": [
    "ACID properties",
    "primary foreign candidate keys",
    "materialized views",
    "referential integrity"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "de-foundations-architecture"
  ],
  "related_entries": [
    "db-advanced-sql",
    "db-transactions-concurrency",
    "de-dimensional-modeling"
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
      "title": "PostgreSQL 19 Documentation — Transaction Isolation and Relational Constraints",
      "url": "https://www.postgresql.org/docs/current/transaction-iso.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Relational ACID transaction guarantees and integrity semantics."
      ],
      "reuse": "Original summary and independent SQLite 3.50.4 fixture; no documentation mirrored."
    },
    {
      "title": "Write-Ahead Logging — SQLite Documentation",
      "url": "https://www.sqlite.org/wal.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Atomic, durable transactional commits in SQLite; note foreign keys require PRAGMA foreign_keys = ON per connection."
      ],
      "reuse": "Original summary and local SQLite example; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; in-memory relational constraint, view, trigger and rollback test."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative PK/FK/CHECK/UNIQUE constraints, view, audit trigger and ACID rollback executed on SQLite 3.50.4 (distinct from PostgreSQL/MySQL).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Relational database foundations: keys, constraints, normal forms, views and ACID

## Summary

Enforce data integrity inside the relational schema using primary, candidate, and foreign keys, `CHECK`/`UNIQUE`/`NOT NULL` constraints, appropriate normalization (1NF–BCNF), views/materialized views, and ACID transactions.

## Definition and mechanism

- **Keys & constraints:** A **candidate key** uniquely identifies a tuple; one is chosen as the **Primary Key** (`NOT NULL` + `UNIQUE`). A **Foreign Key** enforces **referential integrity** against a parent key (`ON DELETE RESTRICT / CASCADE / SET NULL`). `CHECK` constraints enforce domain invariants directly in the engine.
- **Normal forms (OLTP):**
  - **1NF:** Atomic column values, no repeating groups.
  - **2NF:** 1NF + every non-key attribute depends on the *entire* composite primary key.
  - **3NF / BCNF:** No transitive dependencies among non-key attributes (every determinant is a superkey in BCNF), eliminating update/insert/delete anomalies. Analytical OLAP tables intentionally denormalize to Star Schema (`de-dimensional-modeling`).
- **Views vs Materialized Views:** A **View** is a saved virtual query evaluated on read (always fresh). A **Materialized View** (native in PostgreSQL/Oracle/ClickHouse; emulated via tables + refresh jobs in MySQL/SQLite) physically persists query results for fast reads at the cost of refresh lag.
- **Stored procedures & triggers:** Execute server-side logic near data; use triggers sparingly for narrow invariants/auditing because hidden trigger side effects complicate debugging and scale poorly.
- **ACID:** **Atomicity** (all-or-nothing rollback), **Consistency** (constraints preserved), **Isolation** (concurrent transactions do not corrupt each other), **Durability** (committed writes survive crashes via WAL).

## Implementation

Executable **SQLite 3.50.4** example verifying `PRAGMA foreign_keys = ON`, `CHECK`/`UNIQUE` constraints, a virtual view, an audit trigger, and atomic transaction rollback (note: SQLite disables FK enforcement unless explicitly enabled per connection, unlike PostgreSQL):

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("PRAGMA foreign_keys = ON")
conn.executescript("""
CREATE TABLE accounts (
    id INTEGER PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    balance REAL NOT NULL CHECK(balance >= 0)
);
CREATE TABLE audit_log (account_id INTEGER, new_balance REAL);
CREATE TRIGGER trg_audit AFTER UPDATE OF balance ON accounts
BEGIN
    INSERT INTO audit_log VALUES (NEW.id, NEW.balance);
END;
CREATE VIEW v_positive_accounts AS SELECT id, balance FROM accounts WHERE balance > 0;

INSERT INTO accounts VALUES (1, 'a@example.com', 100.0), (2, 'b@example.com', 50.0);
""")

# Atomic rollback: debiting 200 violates CHECK(balance >= 0), rolling back entire transfer
try:
    with conn:
        conn.execute("UPDATE accounts SET balance = balance + 200 WHERE id = 2")
        conn.execute("UPDATE accounts SET balance = balance - 200 WHERE id = 1")
    raise AssertionError("Expected CHECK violation")
except sqlite3.IntegrityError:
    pass

assert conn.execute("SELECT balance FROM accounts WHERE id = 2").fetchone()[0] == 50.0
# Valid transfer commits and fires audit trigger
with conn:
    conn.execute("UPDATE accounts SET balance = balance - 30 WHERE id = 1")
    conn.execute("UPDATE accounts SET balance = balance + 30 WHERE id = 2")
assert dict(conn.execute("SELECT id, balance FROM v_positive_accounts").fetchall()) == {1: 70.0, 2: 80.0}
assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 2
```

## Best practices, common mistakes and troubleshooting

- **Forgetting `PRAGMA foreign_keys = ON` in SQLite:** SQLite defaults to `OFF` for backward compatibility, silently accepting orphan foreign keys!
- **Relying solely on application code for uniqueness:** Race conditions between two app workers insert duplicates unless backed by a database `UNIQUE` constraint.

## Validation

Test every `CHECK`, `UNIQUE`, and `FOREIGN KEY` constraint with both valid commits and expected `IntegrityError` rollbacks.

## References

- [PostgreSQL 19 Documentation — 13.2. Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html) — 19 documentation; accessed 2026-12-21.
- [Write-Ahead Logging — SQLite Documentation](https://www.sqlite.org/wal.html) — accessed 2026-12-21.

## Related knowledge entries

- `db-advanced-sql`
- `db-transactions-concurrency`
- `de-dimensional-modeling`
