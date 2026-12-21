---
{
  "id": "ds-distributed-transactions",
  "title": "Distributed transactions: 2PC limitations, Saga compensation and Transactional Outbox",
  "domain": "big-data",
  "subdomain": "Distributed systems",
  "tags": [
    "distributed-transactions",
    "saga-pattern",
    "transactional-outbox",
    "two-phase-commit",
    "cdc",
    "idempotent-consumers"
  ],
  "aliases": [
    "Saga pattern",
    "Transactional Outbox",
    "Two-Phase Commit limitations",
    "compensation workflows"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "db-transactions-concurrency",
    "ds-foundations-consistency"
  ],
  "related_entries": [
    "db-transactions-concurrency",
    "ds-event-driven-architecture",
    "de-ingestion-reliability"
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
      "title": "Pattern: Saga — microservices.io",
      "url": "https://microservices.io/patterns/data/saga.html",
      "version": "accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Sequence of local ACID transactions with explicit compensating transactions replacing distributed 2PC locks."
      ],
      "reuse": "Original summary and local Saga/Outbox simulation; no documentation mirrored."
    },
    {
      "title": "Pattern: Transactional outbox — microservices.io",
      "url": "https://microservices.io/patterns/data/transactional-outbox.html",
      "version": "accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Atomic write of domain state and outbox event in one local DB transaction, published asynchronously via relay/CDC."
      ],
      "reuse": "Original summary and local SQLite outbox example; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, SQLite 3.50.4; local Transactional Outbox and Saga compensation simulation."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative SQLite 3.50.4 atomic domain+outbox commit and reverse-order Saga compensation on step failure executed on CPU (simplified simulation).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Distributed transactions: 2PC limitations, Saga compensation and Transactional Outbox

## Summary

Avoid blocking Two-Phase Commit (2PC) across microservices and heterogeneous stores; instead, publish reliable cross-service events atomically via the **Transactional Outbox + CDC** pattern and coordinate multi-service workflows with **Saga** compensating transactions and idempotent consumers.

## Definition and mechanism

- **Two-Phase Commit (2PC) limitations:** Phase 1 (`PREPARE`) locks resources across participants; Phase 2 (`COMMIT`/`ABORT`) finalizes. If the coordinator crashes after participants vote `YES`, participants remain **indefinitely blocked** holding locks. 2PC also performs poorly across heterogeneous systems (e.g., PostgreSQL + Kafka + Stripe API).
- **Transactional Outbox:** Solves the *dual-write problem* (writing to DB and publishing to Kafka cannot be atomic). Write both the business row (`orders`) and an event row (`outbox`) inside **one local ACID DB transaction**. A separate relay or log-based CDC (Debezium) reads `outbox` and publishes at-least-once to the broker; consumers deduplicate by `event_id`.
- **Saga Pattern:** Decomposes a multi-service business process into a sequence of local ACID transactions \(T_1, T_2, \dots, T_n\), each paired with an explicit semantic **compensating transaction** \(C_i\) (e.g., `refund_payment`, `release_inventory`). If \(T_k\) fails, execute \(C_{k-1}, \dots, C_1\) in reverse order. Note: Sagas provide eventual consistency without isolation (intermediate states are visible — mitigate with semantic pending states like `ORDER_PENDING`).

## Implementation

Executable CPU example combining a **SQLite 3.50.4 Transactional Outbox** (atomic domain + event write) and a **Saga orchestrator** rolling back completed steps via compensating actions when step 3 fails:

```python
import sqlite3

# 1. Transactional Outbox in SQLite: order + outbox event commit or roll back atomically
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (id TEXT PRIMARY KEY, amount REAL CHECK(amount > 0))")
conn.execute("CREATE TABLE outbox (event_id TEXT PRIMARY KEY, payload TEXT, published INTEGER DEFAULT 0)")

def create_order(oid, amount):
    with conn:
        conn.execute("INSERT INTO orders VALUES (?, ?)", (oid, amount))
        conn.execute("INSERT INTO outbox(event_id, payload) VALUES (?, ?)", (f"evt-{oid}", f"order:{oid}"))

create_order("o1", 50.0)
try:
    create_order("o2", -10.0)  # fails CHECK -> neither order nor outbox event is written
except sqlite3.IntegrityError:
    pass
assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 1

# 2. Saga orchestrator with reverse compensation on failure
state = {"inventory": 10, "charged": 0}
def reserve(): state["inventory"] -= 1
def unreserve(): state["inventory"] += 1
def charge(): state["charged"] += 50
def refund(): state["charged"] -= 50
def ship(): raise RuntimeError("carrier unavailable")

steps = [(reserve, unreserve), (charge, refund), (ship, lambda: None)]
completed = []
try:
    for action, comp in steps:
        action()
        completed.append(comp)
except RuntimeError:
    for comp in reversed(completed):
        comp()

assert state == {"inventory": 10, "charged": 0}
```

## Best practices, common mistakes and troubleshooting

- **Dual-writing directly to DB then Kafka inside a request handler:** Crashes between the two calls leave the database and event stream permanently inconsistent; always use the Transactional Outbox.
- **Non-idempotent compensating actions:** Compensations can be retried after timeouts and must themselves be idempotent.

## Validation

Inject failures at every step of a Saga (including compensation retries) and verify atomic rollback of both business and outbox tables on DB errors.

## References

- [Pattern: Saga — microservices.io](https://microservices.io/patterns/data/saga.html) — accessed 2026-12-21.
- [Pattern: Transactional outbox — microservices.io](https://microservices.io/patterns/data/transactional-outbox.html) — accessed 2026-12-21.

## Related knowledge entries

- `db-transactions-concurrency`
- `ds-event-driven-architecture`
- `de-ingestion-reliability`
