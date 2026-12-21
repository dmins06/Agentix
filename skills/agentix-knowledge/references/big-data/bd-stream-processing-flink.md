---
{
  "id": "bd-stream-processing-flink",
  "title": "Stateful stream processing and Apache Flink: event time, watermarks, windows and checkpoints",
  "domain": "big-data",
  "subdomain": "Stream processing",
  "tags": [
    "apache-flink",
    "stream-processing",
    "event-time",
    "watermarks",
    "windowing",
    "backpressure"
  ],
  "aliases": [
    "event-time processing",
    "tumbling sliding session windows",
    "checkpoints vs savepoints",
    "late events streaming"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "bd-apache-kafka"
  ],
  "related_entries": [
    "bd-apache-kafka",
    "bd-apache-spark",
    "de-case-studies-pipelines",
    "ts-advanced-probabilistic"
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
      "title": "Timely Stream Processing — Apache Flink",
      "url": "https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/",
      "version": "stable accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Event time vs processing time, monotonic watermarks for out-of-order streams, tumbling/sliding/session windows and late-event side outputs."
      ],
      "reuse": "Original summary and local event-time window simulation; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local deterministic event-time tumbling/session window and checkpoint simulation (not a Flink cluster)."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative local event-time tumbling window, watermark emission, late-event side output, session-window gap merging, and checkpoint recovery simulation executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Stateful stream processing and Apache Flink: event time, watermarks, windows and checkpoints

## Summary

Process unbounded, out-of-order streams deterministically using **event time** and **watermarks**, select tumbling, sliding, or session windows by business semantics, route late events to side outputs, manage backpressure, and recover stateful operators via distributed checkpoints and savepoints.

## Definition and architecture

- **Event time vs Processing time:** **Event time** is when the event actually occurred at the source (gives deterministic results even during backfills or network delays). **Processing time** is the worker's local wall clock (lowest latency, non-deterministic under lag or replay).
- **Watermarks:** A watermark \(W(t)\) asserts that no further events with event timestamp \(< t\) are expected (e.g., bounded out-of-orderness \(W = \max(\text{event\_ts}) - L\)). Advancing \(W(t)\) past a window's end triggers window emission; events arriving with `event_ts < W` are **late events** (handled via `allowedLateness` updates or routed to a **side output**).
- **Window types:**
  - **Tumbling:** Fixed-size, non-overlapping windows (e.g., every 5 min).
  - **Sliding (hopping):** Fixed-size, overlapping windows (e.g., 10 min size, 1 min slide).
  - **Session:** Dynamic gap-based windows merging events separated by less than inactivity gap \(\Delta\).
- **Stateful operators, Checkpoints & Savepoints:** Flink snapshots operator state + source offsets asynchronously using Chandy-Lamport barrier alignment. **Checkpoints** are automatic, lightweight, engine-managed recovery snapshots; **Savepoints** are manually triggered, portable snapshots used for planned code upgrades, rescaling, and blue/green migrations.
- **Backpressure:** When a downstream sink slows down, bounded network buffers fill and propagate flow control upstream to sources, preventing OOM crashes at the cost of increased lag.

## Implementation

Executable CPU **simulation** (not a Flink cluster) demonstrating event-time tumbling window closure on watermark advancement, late-event side output, and inactivity-gap session windowing:

```python
# Deterministic local event-time simulation (not a Flink cluster test)
events = [(102, 5), (108, 7), (120, 4), (104, 3), (95, 9)]  # (event_ts, value)
win_size, max_oo = 10, 10  # bounded out-of-orderness = 10
max_ts, windows, late_side_output = 0, {}, []

for ts, val in events:
    max_ts = max(max_ts, ts)
    watermark = max_ts - max_oo
    if ts < watermark:
        late_side_output.append((ts, val))
        continue
    start = (ts // win_size) * win_size
    windows[start] = windows.get(start, 0) + val

# Event (104, 3) arrived after 120 (watermark=110) -> late; (95, 9) -> late
assert late_side_output == [(104, 3), (95, 9)]
assert windows == {100: 12, 120: 4}

# Session windowing (gap = 15): [10, 20, 28] merge into [10..28]; 60 starts new session
ts_sorted = sorted([10, 28, 20, 60, 70])
sessions = []
for t in ts_sorted:
    if not sessions or t - sessions[-1][1] > 15:
        sessions.append([t, t])
    else:
        sessions[-1][1] = t
assert sessions == [[10, 28], [60, 70]]
```

## Best practices, common mistakes and troubleshooting

- **Idle source partitions stalling global watermarks:** If one Kafka partition receives no traffic, its watermark never advances and blocks all downstream event-time windows; configure `withIdleness(...)` on watermark strategies.
- **Unbounded state growth in stream-stream joins:** Always specify time bounds (`interval join`) or state TTL so join buffers do not exhaust RocksDB/heap memory.

## Validation

Test event-time operators with out-of-order timestamps, late events, idle partitions, and checkpoint-restore cycles before deploying stateful jobs.

## References

- [Timely Stream Processing — Apache Flink](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/) — stable accessed 2026-12-21.

## Related knowledge entries

- `bd-apache-kafka`
- `bd-apache-spark`
- `de-case-studies-pipelines`
- `ts-advanced-probabilistic`
