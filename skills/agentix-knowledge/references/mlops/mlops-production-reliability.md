---
{
  "id": "mlops-production-reliability",
  "title": "ML production reliability: SLOs, error budgets, resilience patterns, and log redaction",
  "domain": "mlops",
  "subdomain": "Reliability and observability",
  "tags": [
    "sli-slo",
    "error-budget",
    "latency-percentiles",
    "circuit-breaker",
    "backpressure",
    "log-redaction"
  ],
  "aliases": [
    "p50 p95 p99 latency SLO",
    "retries with exponential backoff and jitter",
    "bounded queue backpressure and fallback",
    "privacy-aware PII log redaction"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "mlops-model-serving",
    "mlops-deployment-strategies"
  ],
  "related_entries": [
    "mlops-model-serving",
    "mlops-deployment-strategies",
    "mlops-drift-monitoring",
    "llmops-observability-routing",
    "ds-resilience-patterns",
    "agent-reliability-controls",
    "db-operations-security"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Google SRE Book: Service Level Objectives",
      "url": "https://sre.google/sre-book/service-level-objectives/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "textbook",
      "claims": [
        "Defines SLIs, SLOs, error budgets, percentile-based latency indicators, and operational governance balancing release velocity against reliability."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Prometheus Histograms and Summaries",
      "url": "https://prometheus.io/docs/practices/histograms/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Demonstrates why fleet-wide p50/p95/p99 latency percentiles must be computed from aggregatable histograms rather than averaging per-instance summary quantiles."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "OpenTelemetry Documentation",
      "url": "https://opentelemetry.io/docs/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Provides standard telemetry signals (traces, metrics, logs) and processor pipelines where sensitive attributes can be scrubbed or redacted before export."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15; numpy 2.5.1; local simulation of SLI/SLO error budgets, percentile latency computation, circuit breaker state machine, exponential backoff with deterministic jitter, queue backpressure with fallback, and PII log redaction."
  ],
  "verification_notes": "Source URLs verified 2026-12-22. Executable Python simulation runs deterministically on CPU verifying error budgets, p50/p95/p99 latencies, circuit breaker transitions, backoff jitter, bounded queue load-shedding, and regex log redaction.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# ML production reliability: SLOs, error budgets, resilience patterns, and log redaction

## Summary

Operating ML systems reliably requires defining quantitative Service Level Indicators (SLIs), Service Level Objectives (SLOs), and error budgets tracked via aggregatable latency percentiles (p50/p95/p99), hardening inference paths with timeouts, jittered retries, circuit breakers, bounded queues, and graceful model fallbacks, and scrubbing sensitive PII or credentials from logs before storage.

## Definition

Core Site Reliability Engineering (SRE) constructs adapted to ML inference include:

- **SLI (Service Level Indicator):** A carefully measured ratio of good events to total valid events (e.g., percentage of valid prediction requests completing successfully in under $100\text{ ms}$, or feature-store freshness within 5 minutes).
- **SLO (Service Level Objective):** A target threshold over a rolling compliance window (e.g., $99.9\%$ availability over 30 days).
- **Error budget:** The permissible unreliability implied by the SLO ($1 - \text{SLO}$), governing release risk and burn-rate alerting.
- **Latency percentiles (p50 / p95 / p99):** The median, 95th percentile, and 99th percentile response durations. Average latency hides severe tail slowness affecting the busiest or most complex requests.
- **Circuit breaker:** A state machine (`CLOSED` → `OPEN` → `HALF_OPEN`) that stops forwarding calls to a failing model or dependency so resources recover instead of piling up timeouts.
- **Backpressure & load shedding:** Rejecting or degrading excess requests when a bounded queue fills up, preserving latency for admitted requests rather than crashing the entire service via OOM.
- **Privacy-aware log redaction:** Deterministic masking/hashing of emails, phone numbers, API tokens, or personal identifiers inside structured logs and telemetry spans prior to persistence.

## Mathematical foundations

Given $N$ total valid requests and $N_{\text{good}}$ requests meeting both correctness and latency criteria over a rolling window, the observed SLI availability and error budget consumed are:

$$\text{SLI} = \frac{N_{\text{good}}}{N}, \qquad B_{\text{allowed}} = (1 - \text{SLO}) \cdot N, \qquad \text{BurnRate} = \frac{1 - \text{SLI}}{1 - \text{SLO}}$$

A burn rate of $1.0$ consumes the entire 30-day budget exactly at day 30; sustained burn rates above $6\text{–}14\times$ exhaust it within hours or days and warrant immediate paging.

For **exponential backoff with full jitter** on retry attempt $k \in \{0, 1, \dots, k_{\max}\}$ with base delay $b > 0$ and cap $d_{\max}$:

$$d_{\text{raw}}(k) = \min\!\left(d_{\max},\; b \cdot 2^k\right), \qquad d_{\text{sleep}}(k) \sim \operatorname{Uniform}\!\big(0,\; d_{\text{raw}}(k)\big)$$

Random jitter breaks synchronized retry waves ("thundering herds") when a degraded model replica restarts.

## Mechanism

Defense-in-depth reliability combines five coordinated mechanisms along the serving path:

1. **Strict client timeouts:** Every call to a feature store, vector database, or downstream model carries an explicit deadline strictly smaller than the caller's remaining SLO budget.
2. **Bounded jittered retries (idempotent calls only):** Retry only transient errors (`429`, `502`, `503`, `504`, connection resets), never deterministic client errors (`400`, `422`), and cap total retries to prevent multiplicative amplification across microservice hops.
3. **Circuit breaker state transitions:**
   - **CLOSED:** Normal traffic flows; track consecutive or windowed failure rate.
   - **OPEN:** After hitting failure threshold $F_{\max}$, immediately short-circuit requests to a fast **fallback** (cached score, previous champion, or deterministic heuristic rule) for cooldown interval $T_{\text{cool}}$.
   - **HALF_OPEN:** After $T_{\text{cool}}$, allow a small probe call through; success resets to `CLOSED`, failure re-opens immediately.
4. **Bounded queue & backpressure:** Enforce fixed queue capacity $Q_{\max}$. When full, return HTTP `429`/`503` (or degrade to a cheaper model) immediately instead of accumulating unbounded memory and stale requests callers have already abandoned.
5. **Pre-export log redaction:** Apply deterministic sanitization processors (regex masking, allowlisted schemas, salted hashing) to request logs and trace attributes so raw PII and secrets never land in monitoring storage.

## When to use

- Define **SLIs, SLOs, and error budgets** for every user-facing or SLA-bound ML service to replace subjective debate over release risk with shared quantitative policy.
- Place **circuit breakers and model fallbacks** around external LLM APIs, online feature stores, and heavy accelerator endpoints whose outages must not break the parent application.
- Apply **allowlist-based log redaction** on every inference endpoint handling user text, account identifiers, financial details, or authentication headers.

## When not to use

- Do not retry **non-idempotent side effects** (charging cards, sending emails, mutating state via agent tools) without idempotency keys—blind retries duplicate real-world actions.
- Do not average per-pod p99 quantiles (`avg(p99_pod)`) to estimate cluster p99; use aggregatable histogram buckets (Prometheus/OpenTelemetry style) or compute percentiles directly on pooled observations.
- Avoid silently masking **all** model errors with constant fallback values without emitting explicit `fallback_used=1` metrics—otherwise silent business degradation goes undetected.

## Implementation

The following deterministic CPU script using `numpy 2.5.1` and Python stdlib implements SLI/SLO error-budget burn-rate tracking, p50/p95/p99 latency percentiles, a `CLOSED → OPEN → HALF_OPEN → CLOSED` circuit breaker, exponential backoff with deterministic jitter, bounded-queue backpressure with heuristic fallback, and regex-based PII/secret log redaction.

```python
import re
import numpy as np


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TOKEN_RE = re.compile(r"\b(sk|Bearer)[ _-]?[A-Za-z0-9_-]{8,}\b")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")


def redact_log(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = TOKEN_RE.sub("[SECRET_REDACTED]", text)
    text = PHONE_RE.sub("[PHONE_REDACTED]", text)
    return text


def compute_slo_report(latencies_ms: np.ndarray, errors: np.ndarray, slo_target: float = 0.99, latency_budget_ms: float = 100.0) -> dict:
    total = len(latencies_ms)
    good = int(np.sum((errors == 0) & (latencies_ms <= latency_budget_ms)))
    sli = good / total
    allowed_err = 1.0 - slo_target
    burn_rate = (1.0 - sli) / allowed_err if allowed_err > 0 else 0.0
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    return {
        "sli": round(sli, 4),
        "burn_rate": round(burn_rate, 2),
        "budget_exhausted": sli < slo_target,
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "p99_ms": round(float(p99), 2),
    }


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 10.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.state = "CLOSED"
        self.failures = 0
        self.opened_at = 0.0

    def allow_request(self, now_s: float) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN" and (now_s - self.opened_at) >= self.cooldown_s:
            self.state = "HALF_OPEN"
            return True
        return False

    def record(self, ok: bool, now_s: float) -> None:
        if ok:
            self.failures = 0
            self.state = "CLOSED"
            return
        self.failures += 1
        if self.state == "HALF_OPEN" or self.failures >= self.failure_threshold:
            self.state = "OPEN"
            self.opened_at = now_s


def backoff_delays(attempts: int, base_s: float, cap_s: float, rng: np.random.Generator) -> list[float]:
    return [round(float(rng.uniform(0.0, min(cap_s, base_s * (2 ** k)))), 3) for k in range(attempts)]


def process_with_backpressure(incoming: int, queue_cap: int) -> dict:
    admitted = min(incoming, queue_cap)
    shed_to_fallback = max(0, incoming - queue_cap)
    return {"admitted": admitted, "fallback": shed_to_fallback}


def main() -> None:
    rng = np.random.default_rng(99)
    latencies = np.concatenate([rng.normal(35.0, 8.0, size=980), rng.uniform(110.0, 180.0, size=20)])
    errors = np.zeros(len(latencies), dtype=int)
    errors[:5] = 1
    slo = compute_slo_report(latencies, errors, slo_target=0.99, latency_budget_ms=100.0)
    assert slo["budget_exhausted"] is True and slo["p99_ms"] > slo["p95_ms"] > slo["p50_ms"]

    cb = CircuitBreaker(failure_threshold=2, cooldown_s=5.0)
    assert cb.allow_request(0.0) is True
    cb.record(False, 0.0)
    cb.record(False, 1.0)
    assert cb.state == "OPEN" and cb.allow_request(3.0) is False
    assert cb.allow_request(7.0) is True and cb.state == "HALF_OPEN"
    cb.record(True, 7.1)
    assert cb.state == "CLOSED"

    delays = backoff_delays(attempts=4, base_s=0.2, cap_s=1.0, rng=rng)
    assert len(delays) == 4 and all(0.0 <= d <= 1.0 for d in delays)

    bp = process_with_backpressure(incoming=14, queue_cap=10)
    assert bp["admitted"] == 10 and bp["fallback"] == 4

    raw_log = "user=alice@example.com phone=555-123-4567 token=sk_live_abc1234567"
    clean_log = redact_log(raw_log)
    assert "alice@example.com" not in clean_log and "555-123-4567" not in clean_log and "sk_live_" not in clean_log
    print(
        f"sli={slo['sli']} burn_rate={slo['burn_rate']} p50={slo['p50_ms']} "
        f"p99={slo['p99_ms']} cb_final={cb.state} shed_fallback={bp['fallback']} redacted_ok=True"
    )


if __name__ == "__main__":
    main()
```

## Best practices

- **Combine availability and latency inside one clear user-facing SLI:** Counting a fast 500 error or a 10-second 200 OK response as "good" gives misleading green dashboards.
- **Prefer multi-window burn-rate alerts:** Alert fast on high burn rates (e.g., $14\times$ over 1h/5m windows) and ticket slowly on chronic low burn rates ($2\times$ over 24h) to minimize pager fatigue.
- **Log structured `fallback_used` and `redaction_applied` counters:** Make degraded responses immediately observable so teams know when the ML model is bypassed.
- **Prefer schema allowlisting over blocklist regexes alone:** Redaction regexes catch accidental leaks, while logging only explicitly permitted non-PII fields provides stronger privacy guarantees.

## Common mistakes

- **Retry storms without budgets or jitter:** Three service layers each retrying $3\times$ synchronously turn a minor slowdown into $27\times$ load amplification and full cascading outage.
- **Averaging pre-computed percentiles across replicas:** `mean(p99)` across uneven pods produces mathematically invalid cluster-wide tail latency; aggregate histogram buckets instead.
- **Unbounded async worker queues:** Accepting requests faster than inference throughput inflates memory and latency until every queued request times out simultaneously.
- **Logging full exception payloads with request headers:** Uncaught stack traces frequently dump `Authorization` headers, cookies, or raw user inputs verbatim into log aggregators.

## Evaluation and validation

- **Fault-injection drills:** Intentionally inject dependency timeouts, `503` responses, and traffic bursts in staging to verify circuit breakers open, fallbacks meet latency SLAs, and recovery returns cleanly to `CLOSED`.
- **Privacy redaction unit tests:** Run synthetic payloads containing emails, phone numbers, credit cards, bearer tokens, and Unicode obfuscations through the redaction processor and assert zero raw matches survive.

## Computational considerations

- Circuit breakers, retry timers, and bounded queue counters execute in $O(1)$ time and space per request.
- Regex-based log redaction runs linearly in log string length; precompile patterns once at module load and enforce maximum log payload truncation to prevent catastrophic backtracking or CPU spikes on oversized inputs.
- Fixed-bucket histograms require $O(B)$ memory per metric label combination; avoid putting unbounded high-cardinality IDs (`user_id`, `request_id`) into Prometheus metric labels—keep those inside sampled trace spans only.

## References

- [Google SRE Book: Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)
- [Prometheus Histograms and Summaries](https://prometheus.io/docs/practices/histograms/)
- [OpenTelemetry Documentation](https://opentelemetry.io/docs/)

## Related entries

- `mlops-model-serving`
- `mlops-deployment-strategies`
- `mlops-drift-monitoring`
- `llmops-observability-routing`
- `ds-resilience-patterns`
- `agent-reliability-controls`
- `db-operations-security`
