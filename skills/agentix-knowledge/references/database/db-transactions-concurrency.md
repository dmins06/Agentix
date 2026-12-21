---
{
  "id": "db-transactions-concurrency",
  "title": "Transaction isolation levels, MVCC, locking, deadlocks and WAL recovery",
  "domain": "database",
  "subdomain": "Transactions and concurrency",
  "tags": [
    "transactions",
    "isolation-levels",
    "mvcc",
    "deadlocks",
    "wal",
    "concurrency"
  ],
  "aliases": [
    "write skew lost updates",
    "optimistic vs pessimistic locking",
    "Write-Ahead Logging",
    "Serializable Snapshot Isolation"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "db-relational-foundations"
  ],
  "related_entries": [
    "db-relational-foundations",
    "ds-foundations-consistency",
    "ds-distributed-transactions"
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
      "title": "PostgreSQL 19 Documentation — 13.2. Transaction Isolation",
      "url": "https://www.postgresql.org/docs/current/transaction-iso.html",
      "version": "19 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "MVCC snapshot isolation, Read Committed, Repeatable Read, Serializable (SSI), read anomalies and serialization-failure retry requirements."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Write-Ahead Logging — SQLite Documentation",
      "url": "https://www.sqlite.org/wal.html",
      "version": "executed on SQLite 3.50.4",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "SQLite WAL concurrent reader/single-writer model and crash recovery."
      ],
      "reuse": "Original summary and local SQLite 3.50.4 example; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; local file-backed WAL mode and optimistic version-column concurrency check."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative SQLite 3.50.4 WAL concurrent read-snapshot isolation and optimistic concurrency version-check preventing lost updates executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Transaction isolation levels, MVCC, locking, deadlocks and WAL recovery

## Summary

Choose database isolation levels and concurrency control (MVCC, optimistic version checks, or pessimistic `SELECT FOR UPDATE`) by the exact anomalies your business invariants must prevent—dirty reads, non-repeatable reads, phantoms, lost updates, and write skew—and implement bounded serialization-failure retries.

## Definition and mechanism

- **Isolation anomalies:**
  - **Dirty read:** Reading uncommitted writes from another transaction.
  - **Non-repeatable read / Phantom read:** Re-reading a row or range sees committed changes/new rows from concurrent transactions.
  - **Lost update:** Two read-modify-write transactions overwrite each other's updates.
  - **Write skew:** Two transactions read overlapping premises (e.g., *"at least 1 doctor on call"*) and update *disjoint* rows, violating the global invariant even under Snapshot Isolation!
- **Engine-specific guarantees (do not conflate):**
  - **PostgreSQL:** MVCC (readers never block writers); default `READ COMMITTED` (never allows dirty reads); `REPEATABLE READ` implements Snapshot Isolation (prevents phantoms too, still allows write skew); `SERIALIZABLE` uses Serializable Snapshot Isolation (SSI) and aborts conflicting transactions with SQLSTATE `40001` requiring application retry.
  - **MySQL InnoDB:** Default `REPEATABLE READ` using MVCC + next-key gap locks for locking reads.
  - **SQLite (WAL mode):** Allows concurrent readers alongside a **single writer**; serializable single-writer lock model, not a high-concurrency multi-writer server.
- **Optimistic vs Pessimistic locking:** **Optimistic Concurrency Control (OCC)** reads a `version` column and executes `UPDATE ... SET version = version + 1 WHERE id = ? AND version = ?` (zero lock hold time; retry if 0 rows affected). **Pessimistic locking** (`SELECT ... FOR UPDATE`) locks rows upfront under high contention.
- **Deadlocks & WAL:** Deadlocks occur when T1 holds lock A waiting for B while T2 holds B waiting for A — prevent by acquiring locks in a consistent deterministic key order. **Write-Ahead Logging (WAL)** appends changes sequentially to a durable log before modifying data pages, enabling fast atomic crash recovery.

## Implementation

Executable **SQLite 3.50.4** example verifying WAL mode snapshot isolation (reader sees consistent pre-commit snapshot while writer updates) and Optimistic Concurrency Control (version column) preventing a lost update:

```python
import sqlite3
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    db = str(Path(tmp) / "occ.db")
    w = sqlite3.connect(db, isolation_level=None)
    r = sqlite3.connect(db, isolation_level=None)
    assert w.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    w.execute("CREATE TABLE inventory (sku TEXT PRIMARY KEY, qty INTEGER, ver INTEGER)")
    w.execute("INSERT INTO inventory VALUES ('A1', 10, 1)")

    # WAL snapshot: reader starts tx, writer commits qty=8, reader still sees snapshot qty=10
    r.execute("BEGIN")
    assert r.execute("SELECT qty FROM inventory WHERE sku='A1'").fetchone()[0] == 10
    w.execute("BEGIN IMMEDIATE")
    w.execute("UPDATE inventory SET qty=8, ver=2 WHERE sku='A1' AND ver=1")
    w.execute("COMMIT")
    assert r.execute("SELECT qty FROM inventory WHERE sku='A1'").fetchone()[0] == 10
    r.execute("COMMIT")
    assert r.execute("SELECT qty FROM inventory WHERE sku='A1'").fetchone()[0] == 8

    # Optimistic concurrency control: stale worker with ver=1 updates 0 rows (prevents lost update)
    cur = w.execute("UPDATE inventory SET qty=7, ver=2 WHERE sku='A1' AND ver=1")
    assert cur.rowcount == 0
    w.close()
    r.close()
```

## Best practices, common mistakes and troubleshooting

- **Assuming `REPEATABLE READ` prevents write skew:** Snapshot Isolation does not prevent write skew across disjoint rows; use `SERIALIZABLE` (with retry loop) or explicit `SELECT FOR UPDATE` on a shared parent row.
- **Holding transactions open across external HTTP calls:** Exhausts connection pools, holds row locks, and blocks MVCC vacuum/garbage collection.

## Validation

Test concurrent read/write invariants, optimistic version conflicts, and serialization retry loops explicitly in integration tests against the target database engine.

## References

- [PostgreSQL 19 Documentation — 13.2. Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html) — 19 documentation; accessed 2026-12-21.
- [Write-Ahead Logging — SQLite Documentation](https://www.sqlite.org/wal.html) — accessed 2026-12-21.

## Related knowledge entries

- `db-relational-foundations`
- `ds-foundations-consistency`
- `ds-distributed-transactions`
