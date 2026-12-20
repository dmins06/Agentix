# Knowledge retrieval evaluation

This is a retrieval-only, in-sample smoke benchmark for Phase 2.1–2.2. The six-entry library and relevance sets were authored together. A relevant entry may support only one part of a scenario; it is not a complete task solution.

## Reproduce

```sh
python3 scripts/benchmark_knowledge.py --output docs/evaluation/retrieval-results.json
```

The [scenario definitions](../../tests/knowledge/scenarios.json) contain all ten requested tasks, manually declared relevance sets and coverage limits. The [raw results](retrieval-results.json) record Python/platform, timestamp, catalog/engine digests, parameters, per-query timing and context measurements. Re-running updates machine-dependent timing and the timestamp.

## Recorded results

Executed on 2026-12-20T16:02:54.927914+00:00 with Python 3.13.15: top-K 3, 8192-byte JSON summary budget, 20 repetitions per query.

- Eight scenarios have directly relevant seed entries; all eight retrieved that entry at rank 1 (recall 1.0 and hit@1 1.0 on those defined relevance sets).
- Mean precision@3 across those eight scenarios: 0.3333. Each set contains one relevant entry; unfilled slots remain in the denominator.
- Median of per-scenario median latency: 7.203 ms. This includes catalog/schema reads, validation, ranking and serialization, but excludes Python process startup.
- Mean rendered context: 4774.8 UTF-8 bytes; mean approximate token count: 1194.0, using ceil(bytes/4). No tokenizer measurement was performed.
- All six entries carry source-checked verified metadata. This fraction is not an independent source audit.

| Scenario | Returned IDs | Precision among returned | Recall | Context bytes |
| --- | --- | --- | --- | --- |
| fashionmnist-cnn | dl-pytorch-cnn | 1.000 | 1.000 | 4286 |
| cuda-oom | dl-pytorch-cnn, ts-temporal-validation | 0.500 | 1.000 | 7176 |
| ppo-dqn | rl-ppo-dqn | 1.000 | 1.000 | 3127 |
| forecast-pipeline | ts-temporal-validation, de-idempotent-etl | 0.500 | 1.000 | 5539 |
| detection-metrics | cv-coco-metrics, ts-temporal-validation | 0.500 | 1.000 | 5678 |
| etl-pipeline | de-idempotent-etl | 1.000 | 1.000 | 2628 |
| cloud-data | cloud-architecture-review, ts-temporal-validation, de-idempotent-etl | 0.333 | 1.000 | 7940 |
| sql-query | none | undefined | undefined: gap | 313 |
| data-leakage | ts-temporal-validation, cloud-architecture-review, de-idempotent-etl | 0.333 | 1.000 | 7880 |
| model-monitoring | ts-temporal-validation | 0.000 | undefined: gap | 3181 |

## Limits and next evaluation work

SQL optimization has no relevant entry and returns no result. Model deployment/monitoring also has no relevant entry, but lexical overlap returns the temporal-validation entry: this is a false positive under the declared relevance set. Other scenarios include additional irrelevant matches. Inspect unmatched query terms, narrow domain/tag filters and review applicability before use.

No CNN training, RL experiment, detector evaluation, forecasting pipeline, ETL execution, cloud deployment or model monitoring task was executed. Task correctness, agent-without-retrieval versus agent-with-retrieval outcomes, and token savings remain unmeasured (null in the report). Do not interpret retrieval recall or a byte cap as those results.

Phase 2.10 should add independently judged held-out queries, broader relevance sets, reviewed source freshness, repeated controlled agent task runs and real tokenizer/context measurements. Preserve both successes and failures in the evaluation record.
