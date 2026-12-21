---
{
  "id": "ds-resilience-patterns",
  "title": "Distributed resilience: timeouts, backoff with jitter, circuit breakers, bulkheads and DR",
  "domain": "big-data",
  "subdomain": "Distributed systems",
  "tags": [
    "resilience",
    "circuit-breaker",
    "exponential-backoff",
    "bulkhead",
    "rate-limiting",
    "disaster-recovery"
  ],
  "aliases": [
    "circuit breaker transitions",
    "exponential backoff jitter",
    "RTO and RPO",
    "graceful degradation failover"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ds-foundations-consistency"
  ],
  "related_entries": [
    "de-ingestion-reliability",
    "ds-event-driven-architecture",
    "cloud-architecture-review"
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
      "title": "AWS Well-Architected Framework — Reliability Pillar",
      "url": "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Fault isolation (bulkheads), bounded retries with exponential backoff and jitter, graceful degradation and RTO/RPO disaster recovery targets."
      ],
      "reuse": "Original summary and local circuit-breaker simulation; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic circuit-breaker (CLOSED->OPEN->HALF_OPEN->CLOSED) and capped jittered backoff simulation."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative circuit-breaker state machine and deterministic capped backoff-with-jitter calculation executed on CPU (simplified simulation).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Distributed resilience: timeouts, backoff with jitter, circuit breakers, bulkheads and DR

## Summary

Prevent cascading failures across distributed services by combining explicit timeouts, bounded exponential backoff with jitter, circuit breakers, bulkhead resource isolation, rate limiting, health checks, and quantified Recovery Time Objective (RTO) and Recovery Point Objective (RPO) disaster recovery plans.

## Definition and mechanism

- **Timeouts & Retries with Jitter:** Every network call must set finite connect and read timeouts. Retry only idempotent operations on transient errors using **capped exponential backoff with full jitter** (`random(0, min(cap, base * 2**attempt))`) so clients do not synchronize into a thundering-herd retry storm.
- **Circuit Breaker:** Wraps flaky downstream dependencies with three states:
  - **CLOSED:** Normal traffic; counts consecutive failures.
  - **OPEN:** Threshold tripped; immediately fast-fails calls without hitting the struggling dependency until `reset_timeout` elapses.
  - **HALF_OPEN:** Allows a probe request; success closes the circuit, failure re-opens it.
- **Bulkheads & Rate Limiting:** Bulkheads partition thread pools/connection pools per downstream dependency so one slow service cannot starve unrelated endpoints. Token-bucket or leaky-bucket rate limiters shed excess load gracefully (`HTTP 429`).
- **Failover & Disaster Recovery:**
  - **RTO (Recovery Time Objective):** Maximum acceptable downtime before service is restored.
  - **RPO (Recovery Point Objective):** Maximum acceptable data loss window measured in time (e.g., RPO = 5 min requires replicating/archiving WAL at least every 5 min).

## Implementation

Executable CPU **simulation** (deterministic clock & RNG) verifying full Circuit Breaker state transitions (`CLOSED → OPEN → HALF_OPEN → CLOSED`) and bounded exponential backoff with jitter:

```python
import random

class CircuitBreaker:
    def __init__(self, fail_threshold=2, reset_sec=10):
        self.fail_threshold, self.reset_sec = fail_threshold, reset_sec
        self.state, self.failures, self.opened_at = "CLOSED", 0, None

    def call(self, fn, now_sec):
        if self.state == "OPEN":
            if now_sec - self.opened_at >= self.reset_sec:
                self.state = "HALF_OPEN"
            else:
                raise RuntimeError("circuit_open")
        try:
            res = fn()
            self.state, self.failures = "CLOSED", 0
            return res
        except ValueError:
            self.failures += 1
            if self.state == "HALF_OPEN" or self.failures >= self.fail_threshold:
                self.state, self.opened_at = "OPEN", now_sec
            raise

cb = CircuitBreaker(fail_threshold=2, reset_sec=10)
def fail(): raise ValueError("downstream 503")
for t in (0, 1):
    try: cb.call(fail, now_sec=t)
    except ValueError: pass
assert cb.state == "OPEN"
# Fast-fail while OPEN at t=5
try:
    cb.call(lambda: "ok", now_sec=5)
    raise AssertionError("Expected fast-fail")
except RuntimeError as e:
    assert str(e) == "circuit_open"
# Probe succeeds at t=12 -> HALF_OPEN -> CLOSED
assert cb.call(lambda: "recovered", now_sec=12) == "recovered"
assert cb.state == "CLOSED"

# Capped exponential backoff with deterministic full jitter
rng = random.Random(42)
delays = [rng.uniform(0.0, min(30.0, 1.0 * (2 ** a))) for a in range(6)]
assert all(0.0 <= d <= 30.0 for d in delays)
```

## Best practices, common mistakes and troubleshooting

- **Retrying at every layer simultaneously:** If service A retries 3× calling B which retries 3× calling C which retries 3×, one outage multiplies load by \(27\times\) (retry amplification); enforce retry budgets and deadlines.
- **Unchecked health-check cascades:** A liveness probe that queries a slow external database causes Kubernetes to kill and restart healthy pods during a DB blip; keep liveness local and put dependency checks in readiness probes.

## Validation

Unit-test circuit-breaker transitions, retry caps, and timeout bounds with deterministic clocks and fault injection.

## References

- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-ingestion-reliability`
- `ds-event-driven-architecture`
- `cloud-architecture-review`
