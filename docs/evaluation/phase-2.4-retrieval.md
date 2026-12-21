# Phase 2.4 retrieval evaluation

The Phase 2.3 matcher is unchanged. This comparison isolates catalog growth from 26 to 56 entries; it does not demonstrate a matcher improvement. The baseline was uncommitted, so the runner reconstructs its library from 26 preserved entry files and digest-checked schema/taxonomy/parser/matcher, then verifies byte-identical generated catalog content. It never checks out a commit or writes the real Git index.

## Scenarios and reproducibility

Ten legacy and 24 foundation scenarios retain their exact queries, relevance sets and 8192-byte budgets. The 32 new scenarios were authored before final retrieval investigation and any potential matcher edit; they cover ML tasks, selection, debugging, multiple topics, ambiguity, unsupported subjects, English paraphrases and Vietnamese. There was no matcher edit. An additional 104 generated exact-title/alias cases test the retrieval contract separately. The author also implemented the library; none of these labels is independently reviewed or held out.

```sh
python3 scripts/compare_ml_dl.py --repeats 20 --output docs/evaluation/phase-2.4-results.json
```

All main runs use top-k=3, summary JSON and 8192 UTF-8 bytes, repeated 20 times with deterministic output checked. The raw report records timestamps, Python/platform, catalog/engine/scenario hashes, per-query returned IDs, timings and status. Twelve further probes vary budgets across 512, 8192 and 32768 bytes.

For the new ML/DL scenarios only, baseline relevance sets are intersected with IDs available in the 26-entry library because the existing benchmark rejects nonexistent gold IDs. Full Phase 2.4 gold sets remain in each projected row. This means baseline covered/gap denominators differ: its 29 gaps include unavailable future content, whereas the expanded library has seven unsupported/under-specified questions. Do not compare those conditional accuracies or FPRs as if they had equal denominators. Legacy/foundation comparisons do use identical labels.

## Metric definitions

Top-1 is the fraction of covered queries whose first returned ID is relevant. P@3 divides relevant returned IDs by three, counting unfilled slots. Precision returned divides by the actual result count and is averaged only over nonempty covered queries; its denominator is recorded. Recall@3 divides retrieved relevant IDs by the declared relevance-set size and is macro-averaged over covered queries. Sets are intentionally incomplete for future content in the frozen legacy comparisons.

Unsupported-query FPR is the fraction of empty-gold queries returning any entry, not a document-level false-positive rate. Correct gap no-result counts empty returned sets; status distinguishes genuine no-match from a budget that cannot fit a record. The expanded new set has 22/25 covered queries with results and 7/7 unsupported queries with no results: 29/32 correct result/no-result decisions under these labels. This binary availability count does not replace ranking precision. Three covered queries are false negatives.

Latency is the median of per-query median elapsed times; it includes catalog loading, validation, ranking and serialization, excluding interpreter startup. Mean output bytes include metadata and JSON overhead. Tokens are ceil(bytes/4), not tokenizer measurements. Timing is machine-dependent; correctness and agent savings are unmeasured.

## Results

| Catalog / queries | Covered / gaps | Top-1 | P@3 | Precision returned | Recall@3 | Gap FPR | Correct gap no-result | Median ms | Mean bytes / tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / legacy 10 | 8 / 2 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 20.732 | 2675.3 / 669.3 |
| 56 / legacy 10 | 8 / 2 | 0.875 | 0.333 | 0.938 | 1.000 | 0.000 | 2/2 | 43.019 | 2936.1 / 734.5 |
| 26 / foundation 24 | 17 / 7 | 1.000 | 0.333 | 0.971 | 0.950 | 0.000 | 7/7 | 21.314 | 3435.5 / 859.4 |
| 56 / foundation 24 | 17 / 7 | 0.941 | 0.314 | 0.853 | 0.941 | 0.000 | 7/7 | 39.433 | 3681.1 / 920.8 |
| 26 / ML-DL 32 (projected gold) | 3 / 29 | 1.000 | 0.333 | 0.667 | 0.733 | 0.138 | 25/29 | 20.133 | 1419.2 / 355.5 |
| 56 / ML-DL 32 | 25 / 7 | 0.880 | 0.307 | 0.841 | 0.783 | 0.000 | 7/7 | 39.498 | 3167.4 / 792.3 |
| 56 / generated titles+aliases 104 | 104 / 0 | 1.000 | 0.333 | 0.768 | 1.000 | — | 0/0 | 38.830 | 4797.3 / 1199.7 |

## Investigation of limitations

- **Frozen-label rank changes:** “Detect data leakage” now ranks `ml-leakage-pipelines` before the old gold `ts-temporal-validation`, which remains returned. Both are useful, but the frozen legacy label only credits the latter, so legacy Top-1 changes from 1.000 to 0.875. This is not evidence that the new answer is wrong; independent expanded judgments are still needed.
- **Broad variance:** the old seven-label foundation set receives `ml-learning-foundations` and `ml-bagging` at 8192 bytes. Neither was in the original catalog, so frozen-gold recall for that query is zero. The new broad set credits those relevant additions but still retrieves only 2/8. At 32768 bytes top-3 also includes `stats-descriptive`; more bytes do not remove the top-k cap or metadata matching limit.
- **MAP/mAP and alias collisions:** “MLE and MAP” returns `stats-estimation` plus `cv-coco-metrics`. Matching is case-folded; the mathematical estimate and object-detection metric remain ambiguous. All 104 new title/alias cases rank their intended entry first, but this does not resolve every cross-domain acronym.
- **Metadata-only indexing:** “out-of-bag predictions” returns no match although the new forest and bagging bodies discuss the concept. Raising the context budget does not change the candidate set.
- **English-oriented lexical matching:** the Vietnamese leakage question returns no match. No translation, stemming or semantic encoder was introduced.
- **Topical filtering:** the indirect “Keep tomorrow out of yesterday when fitting transforms” paraphrase has no sufficient topical metadata evidence and returns no match. The gate controls false positives at the cost of such paraphrase recall.
- **Budget status:** 512-byte probes for variance and MAP correctly report `budget-exhausted`, whereas unsupported wording reports `no-results`. Whole-record metadata consumes much of an 8192-byte budget.
- **Catalog cost:** latency increases with more entries because each request validates and ranks the catalog. The recorded timing is not a controlled single-variable hardware benchmark.

The seven new unsupported/negative queries all return no results, including monitoring, unrelated electrical-transformer and forest-fire requests. This small set is insufficient evidence for general false-positive guarantees. No engine redesign was justified solely by these implementation-authored labels; ambiguous abbreviations, body indexing and multilingual retrieval remain explicit follow-up work requiring broader independently judged cases.

See [raw results](phase-2.4-results.json), [baseline manifest](phase-2.4-baseline.json), [Phase 2.3 evaluation](phase-2.3-retrieval.md) and [final report](../phase-2.4-report.md). No end-to-end agent token savings are claimed.
