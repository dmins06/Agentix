# Phase 2.3 retrieval evaluation

Executed 2026-12-20. [Raw reports](phase-2.3-results.json) include individual queries/results, timing ranges, environment, catalog/engine/scenario hashes and parameters. [Original Phase 2 measurements](retrieval-results.json) remain unchanged.

## Design and definitions

The ten legacy queries and judgments are unchanged. The 24 foundation scenarios include ten requested questions, five independently worded positive queries, two ambiguous queries and seven unsupported queries; they were declared before matcher edits. “Independent” describes wording and synthetic orchard vocabulary, not independent authorship: the implementation agent wrote content and judgments. These are not a held-out human evaluation. Relevance means direct supporting knowledge, not a complete end-to-end solution or every incidental concept mention.

Both matchers run on the original six-entry catalog to isolate matching changes, then on the same expanded 26-entry catalog to expose effects of content growth. The local baseline commit is `bd37e2a828e6b43b0f82214fce4bdfadaf468897`. The common parser is checked byte-identical before comparison. No checkout, reset or real-index staging is performed.

Let R be a query's declared relevant IDs, S the returned IDs, and TP the size of their intersection:

- Top-1 accuracy: fraction of covered queries whose first result belongs to R; a covered query returning nothing scores zero.
- Precision@3: TP/3, including unfilled slots in the denominator. A query with one relevant entry has a maximum P@3 of 1/3.
- Precision returned: TP/|S|; undefined for empty output. The table averages this over covered nonempty queries (8 legacy, 17 foundation); raw reports expose that denominator. Irrelevant returned entries score zero for unsupported queries, whose behavior is reported separately.
- Recall@3: TP/|R| over covered queries. Recall and top-1 are undefined for empty relevance sets, never assigned perfect values.
- Unsupported-query false-positive rate: unsupported queries returning any entry / all unsupported queries. This is a query-level rate, not a document-level false-positive probability.
- No-result behavior: empty result count on unsupported and covered queries, plus status counts. Budget exhaustion and no-match are distinct; an empty result does not by itself establish absence of knowledge.
- Latency: median of each query's median over 20 repetitions, including catalog/schema I/O, validation, ranking and serialization; excluding process startup. No controlled timing confidence interval is claimed.
- Context: whole rendered JSON UTF-8 bytes, averaged across all queries including no-results. Tokens are ceil(bytes/4), an estimate, not a tokenizer measurement.

All comparisons use summary mode, top K=3 and an 8192-byte hard budget. There are six reports and 1760 final-run retrieval calls. No covered scenario exhausted the entire budget; individual extra records can still be omitted.

## Results

| Comparison | Top-1 | P@3 | Precision returned | Recall@3 | Unsupported FPR | Gap no-results | Median ms | Mean bytes | Estimated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original matcher / 6 entries / legacy 10 | 1.000 | 0.333 | 0.646 | 1.000 | 0.500 | 1/2 | 6.225 | 4774.8 | 1194.0 |
| Revised matcher / 6 entries / legacy 10 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 5.727 | 2675.3 | 669.3 |
| Original matcher / 26 entries / legacy 10 | 1.000 | 0.333 | 0.583 | 1.000 | 0.500 | 1/2 | 21.260 | 5497.8 | 1374.8 |
| Revised matcher / 26 entries / legacy 10 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 22.234 | 2675.3 | 669.3 |
| Original matcher / 26 entries / foundation 24 | 1.000 | 0.333 | 0.824 | 0.950 | 0.429 | 4/7 | 22.626 | 4842.7 | 1211.3 |
| Revised matcher / 26 entries / foundation 24 | 1.000 | 0.333 | 0.971 | 0.950 | 0.000 | 7/7 | 25.042 | 3435.5 | 859.4 |

The same-catalog six-entry comparison preserves all eight relevant rank-one hits and removes the monitoring false positive. Precision among returned results improves from 0.646 to 1.000, while P@3 stays 0.333 because each legacy query has only one relevant ID. This is improved exclusion of unrelated material, not evidence of broader topic coverage.

With 26 entries, all ten requested foundation questions retrieve their relevant entry at rank one. All seven unsupported foundation scenarios return `no-results` / `no-match`. One false-positive extra result remains: “MLE and MAP” also matches the existing COCO alias “mAP” after case folding. A domain filter can disambiguate; aliases were not removed to optimize the metric.

The broad “variance” query retrieves one of seven judged relevant entries at this budget (recall 1/7). Four are lexical candidates, and two of its top three complete metadata records do not fit after the first. Raising the budget to 32768 returns those top three; other relevance is body-only and therefore not indexed. This explains the 0.950 mean foundation recall and shows why top-one accuracy alone is insufficient.

## Historical comparison and limits

The historical ten-query report measured 7.203 ms median scenario latency and 4774.8 mean bytes with the original matcher/catalog. The contemporaneous rerun reproduces the returned IDs and output sizes; timing changes with machine load. Compare matcher quality within identical catalog/query pairs. Do not attribute the larger catalog's latency to ranking alone or treat small timing changes as a proven optimization.

The lexical gate can reject relevant summary-only multiword requests and still admit ambiguous aliases or incidental metadata matches. Single-word exploration intentionally stays permissive. English stop words, no stemming/synonym model, exact version labels, metadata-heavy output and whole-record budget omission remain limitations. These small query sets cannot establish general false-positive rates.

No agent task was executed with/without retrieval; task correctness and agent token savings remain null. Smaller retrieval outputs do not establish lower total agent cost.

## Reproduce

```sh
python3 skills/agentix-knowledge/scripts/validate.py
python3 scripts/compare_retrieval.py
python3 scripts/benchmark_knowledge.py --scenarios tests/knowledge/scenarios-foundation.json --output /tmp/agentix-foundation-evaluation.json
```

The comparison refuses to run if the common parser differs from the exported baseline. Future parser changes require isolated-process comparison rather than silently mixing implementations.
