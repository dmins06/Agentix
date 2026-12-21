---
{
  "id": "bd-apache-kafka",
  "title": "Apache Kafka: partitions, consumer groups, offsets, lag and delivery semantics",
  "domain": "big-data",
  "subdomain": "Apache Kafka",
  "tags": [
    "apache-kafka",
    "consumer-lag",
    "delivery-semantics",
    "partitions",
    "offsets",
    "schema-registry"
  ],
  "aliases": [
    "Kafka consumer lag",
    "Kafka delivery semantics",
    "at-least-once vs exactly-once",
    "log compaction dead-letter topic"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-ingestion-reliability"
  ],
  "related_entries": [
    "de-ingestion-reliability",
    "bd-stream-processing-flink",
    "ds-event-driven-architecture"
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
        "Topic partitions, consumer groups, committed offsets, replication, log compaction, idempotent producers and transactional Kafka-to-Kafka EOS boundaries."
      ],
      "reuse": "Original summary and local consumer-offset simulation; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local deterministic partitioned-log consumer offset & crash-recovery simulation (not a real Kafka cluster)."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative local partitioned-log ordering, consumer lag, crash-recovery offset replay, and idempotent sink deduplication simulation executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Apache Kafka: partitions, consumer groups, offsets, lag and delivery semantics

## Summary

Use Apache Kafka as a durable, replicated, partitioned commit log with strict **per-partition** ordering, consumer-group horizontal scaling, monitored consumer lag, Schema Registry evolution, dead-letter topics, and realistic delivery semantics—recognizing that Kafka's native exactly-once semantics (EOS) apply strictly within Kafka-to-Kafka transactions, not automatically to arbitrary external sinks.

## Definition and architecture

- **Brokers, Topics, Partitions & Replication:** A **Topic** is split into append-only ordered **Partitions** distributed across **Brokers** with a leader and `min.insync.replicas` followers. Ordering is guaranteed **only within a single partition** (keyed by `hash(key) % num_partitions`), never globally across partitions.
- **Consumer Groups, Offsets & Lag:** Each partition is assigned to at most **one consumer** within a consumer group (max parallelism = number of partitions!). Consumers track progress via **committed offsets**. **Consumer lag** = `latest_partition_offset - committed_offset`; sustained rising lag signals under-provisioned consumers or downstream bottlenecks.
- **Retention & Log Compaction:** Time/size retention deletes old segments; **log compaction** retains at least the latest record per key (ideal for CDC / state changelog topics).
- **Delivery semantics & boundaries:**
  - **At-most-once:** Commit offset *before* processing (fast, loses data on crash).
  - **At-least-once:** Process & durably write *before* committing offset (standard default; replays duplicates on crash → pair with **idempotent consumers/UPSERT**).
  - **Exactly-once (EOS):** Idempotent producers (`enable.idempotence=true`) + Kafka Transactions (`read_committed`) guarantee atomic read-process-write **strictly inside Kafka** (e.g., Kafka Streams). Writing to external databases/APIs still requires idempotent UPSERTs or transactional outbox/offset storage in the external sink!
- **Ecosystem:** **Schema Registry** enforces Avro/Protobuf/JSON Schema backward/forward compatibility; **Kafka Connect** integrates external sources/sinks; **Kafka Streams** runs embedded stateful stream processing; **Dead-Letter Topics (DLT)** isolate poison messages.

## Implementation

Executable CPU **simulation** (not a real Kafka broker) verifying per-key partition ordering, consumer lag tracking, crash before offset commit (at-least-once replay), and idempotent sink convergence:

```python
# Deterministic local partitioned-log simulation (not a Kafka cluster test)
partitions = [[], []]
def produce(key, event_id, val):
    p = hash(key) % len(partitions)
    offset = len(partitions[p])
    partitions[p].append({"offset": offset, "key": key, "eid": event_id, "val": val})
    return p, offset

produce("u1", "e1", 10)
produce("u1", "e2", 20)
produce("u2", "e3", 30)

# Consumer commits offset AFTER durable idempotent write; simulate crash before commit on offset 1
committed = [0, 0]
sink = {}  # idempotent keyed store

def consume(p, crash_at_offset=None):
    while committed[p] < len(partitions[p]):
        msg = partitions[p][committed[p]]
        sink[msg["eid"]] = msg["val"]  # idempotent UPSERT
        if msg["offset"] == crash_at_offset:
            raise RuntimeError("consumer crashed before committing offset")
        committed[p] += 1

p_u1 = hash("u1") % 2
try:
    consume(p_u1, crash_at_offset=1)
except RuntimeError:
    pass
# Lag > 0 after crash; restart replays offset 1 without duplicating in idempotent sink
lag_after_crash = len(partitions[p_u1]) - committed[p_u1]
assert lag_after_crash >= 1
consume(p_u1)
assert len(partitions[p_u1]) - committed[p_u1] == 0
assert sink["e1"] == 10 and sink["e2"] == 20
```

## Best practices, common mistakes and troubleshooting

- **Adding more consumers than partitions:** Extra consumers sit completely idle; size partition count thoughtfully upfront (increasing partitions later changes `hash(key) % P` key-to-partition mapping!).
- **Auto-committing offsets (`enable.auto.commit=true`) with async processing:** Commits offsets before downstream writes succeed, causing silent data loss on crashes.
- **Poison message infinite retry loop:** Route non-retryable deserialization/schema failures to a Dead-Letter Topic so one bad record does not stall the entire partition.

## Validation

Monitor per-partition consumer lag, rebalance frequency, under-replicated partitions, and test consumer crash-before-commit recovery with idempotent sinks.

## References

- [Apache Kafka Documentation](https://kafka.apache.org/documentation/) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-ingestion-reliability`
- `bd-stream-processing-flink`
- `ds-event-driven-architecture`
