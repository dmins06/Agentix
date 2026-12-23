# Benchmark

## Exploratory paired benchmark

The preserved paired benchmark covers 24 scored trials, four development tasks and two repetitions for each of the A and E/E2 configurations. The locked model label was `gemini-helium-high`.

| Configuration | Mean platform-reported tokens |
|---|---:|
| A, baseline | 201,592.6 |
| E, original full condition | 219,263.4 |
| E2, optimized adaptive condition | 155,554.9 |

Observed E2 reductions were 22.84% versus A and 29.06% versus E. All 24 paired trials were successful. Mean transcript event-span reduction versus A was approximately 18.36%. The Holm-adjusted p-value was 0.375.

These values are exploratory, not a proof of statistical significance or universal improvement. Monetary cost, correctness improvement and broader task coverage are not established. Held-out evaluation remains incomplete at 6/50 scored trials.

## Preserved evidence

- [Benchmark summary](evaluation/benchmark-summary.md)
- [Paired schedule](evaluation/phase-6-paired-schedule.json)
- [Paired results](evaluation/phase-6-paired-results.json)
- [Statistical results](evaluation/phase-6-statistical-results.json)
- [Attempt ledger](evaluation/phase-6-attempt-ledger.json)
- [Research limitations](evaluation/agentix-research-report.md)
- [Reproducibility guide](evaluation/reproducibility-guide.md)

The full raw/private research archive is not included in public product archives. Phase 6.4 remains incomplete and must not be reported as complete.
