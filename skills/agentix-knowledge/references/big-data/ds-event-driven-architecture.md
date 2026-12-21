---
{
  "id": "ds-event-driven-architecture",
  "title": "Event-driven architecture: queues, pub-sub, Event Sourcing, CQRS and schema compatibility",
  "domain": "big-data",
  "subdomain": "Distributed systems",
  "tags": [
    "event-driven",
    "message-queues",
    "pub-sub",
    "event-sourcing",
    "cqrs",
    "schema-compatibility"
  ],
  "aliases": [
    "Event Sourcing and CQRS",
    "poison messages DLQ",
    "backward forward schema compatibility",
    "idempotent event consumers"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "bd-apache-kafka",
    "ds-distributed-transactions"
  ],
  "related_entries": [
    "bd-apache-kafka",
    "ds-distributed-transactions",
    "ds-resilience-patterns"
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
      "title": "Apache Kafka Documentation",
      "url": "https://kafka.apache.org/documentation/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Publish-subscribe log retention, consumer groups, ordering keys and decoupled event streaming."
      ],
      "reuse": "Original summary and local Event Sourcing/DLQ simulation; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic Event Sourcing replay, duplicate-delivery idempotency and poison-message DLQ simulation."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative Event Sourcing + CQRS read-model projection, duplicate event deduplication, and poison-message DLQ isolation executed on CPU (simplified simulation).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Event-driven architecture: queues, pub-sub, Event Sourcing, CQRS and schema compatibility

## Summary

Decouple producers and consumers via point-to-point queues or publish-subscribe logs, evolve event schemas safely under backward/forward compatibility rules, isolate poison messages with dead-letter queues, and apply Event Sourcing and CQRS selectively where auditability or read/write scaling justifies eventual consistency.

## Definition and mechanism

- **Message Queues vs Pub-Sub:** **Point-to-point queues** (SQS, RabbitMQ) deliver each task to one competing worker and delete it after acknowledgment. **Publish-subscribe** (Kafka, Pub/Sub, SNS) broadcasts events to multiple independent subscriber groups.
- **Event Sourcing & CQRS:** **Event Sourcing** stores an immutable append-only log of domain events (`AccountCredited`, `AccountDebited`) as the source of truth rather than mutating current state in place; current state is derived by replaying events (plus periodic snapshots). **CQRS** separates the write command model from optimized read projections (eventually consistent).
- **Schema compatibility:**
  - **Backward compatible:** New consumer reads old events (e.g., adding an optional field with a default).
  - **Forward compatible:** Old consumer reads new events (ignoring unknown fields).
  - **Full compatible:** Both backward and forward (safest for rolling upgrades).
- **Duplicate delivery & poison messages:** Network retries guarantee at-least-once delivery → consumers must track processed `event_id`s or perform idempotent updates. Unparseable or permanently failing **poison messages** must move to a **Dead-Letter Queue (DLQ)** after \(N\) retries so healthy messages continue flowing.

## Implementation

Executable CPU **simulation** (simplified local model) verifying Event Sourcing replay into a CQRS read view, idempotent duplicate-delivery handling, and poison-message isolation into a DLQ:

```python
# Event Sourcing + CQRS projection with idempotent consumer and poison-message DLQ
event_log = [
    {"id": "e1", "type": "deposited", "acct": "A1", "amt": 100},
    {"id": "e1", "type": "deposited", "acct": "A1", "amt": 100},  # duplicate delivery
    {"id": "e2", "type": "corrupt",   "acct": "A1", "amt": "??"}, # poison message
    {"id": "e3", "type": "withdrawn", "acct": "A1", "amt": 35},
]

seen_ids, balances, dlq = set(), {}, []
for ev in event_log:
    if ev["id"] in seen_ids:
        continue  # idempotent dedup
    if ev["type"] not in ("deposited", "withdrawn") or not isinstance(ev["amt"], (int, float)):
        dlq.append(ev["id"])
        continue
    seen_ids.add(ev["id"])
    delta = ev["amt"] if ev["type"] == "deposited" else -ev["amt"]
    balances[ev["acct"]] = balances.get(ev["acct"], 0) + delta

assert balances == {"A1": 65}
assert dlq == ["e2"]
```

## Best practices, common mistakes and troubleshooting

- **Applying Event Sourcing everywhere:** Adds schema-versioning and eventual-consistency complexity; use standard CRUD for simple domains and reserve Event Sourcing for ledgers, auditing, and temporal replay.
- **Unmonitored DLQs:** A DLQ without alerts and a replay tool is just a silent trash bin.

## Validation

Test event consumers with duplicate IDs, out-of-order events, new optional fields (forward compatibility), and malformed poison payloads.

## References

- [Apache Kafka Documentation](https://kafka.apache.org/documentation/) — latest accessed 2026-12-21.

## Related knowledge entries

- `bd-apache-kafka`
- `ds-distributed-transactions`
- `ds-resilience-patterns`
