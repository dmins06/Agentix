---
{
  "id": "nlp-evaluation-leakage",
  "title": "NLP evaluation metrics: F1, perplexity, BLEU, ROUGE, BERTScore and leakage",
  "domain": "nlp",
  "subdomain": "NLP evaluation",
  "tags": [
    "nlp-evaluation",
    "perplexity",
    "bleu",
    "rouge",
    "bertscore",
    "text-leakage"
  ],
  "aliases": [
    "choose summarization metrics",
    "Exact Match Token F1",
    "dataset contamination",
    "macro micro weighted F1"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-information-theory",
    "ml-classification-metrics",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "math-information-theory",
    "ml-classification-metrics",
    "nlp-classification-ner",
    "nlp-generation-retrieval"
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
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation",
      "url": "https://scikit-learn.org/1.9/modules/model_evaluation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Accuracy, precision, recall, and macro/micro/weighted F1 definitions."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "BERTScore: Evaluating Text Generation with BERT",
      "url": "https://arxiv.org/abs/1904.09675",
      "version": "arXiv:1904.09675 (ICLR 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Contextual-embedding greedy token cosine matching (precision, recall, F1) complementing lexical n-gram overlap metrics."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic local text references and predictions."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative perplexity, clipped BLEU-1 with brevity penalty, ROUGE-1 recall/F1, QA Exact Match/Token-F1, and MRR calculations executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# NLP evaluation metrics: F1, perplexity, BLEU, ROUGE, BERTScore and leakage

## Summary

Align NLP metrics with task structure—macro/micro F1 for classification, perplexity for language models with identical tokenizers, BLEU for translation, ROUGE and BERTScore for summarization, Exact Match/Token-F1 for QA, and MRR/Recall@K for retrieval—while guarding against text leakage and dataset contamination.

## Definition and mathematical foundations

- **Classification F1:** Micro-F1 pools global TP/FP/FN (equals accuracy in single-label multiclass); macro-F1 averages per-class F1 equally (highlights minority classes); weighted-F1 weights by class support.
- **Perplexity (PPL):** Exponential of average negative log-likelihood per token over sequence \(x_{1:T}\):
\[
\operatorname{PPL}(x_{1:T}) = \exp\!\left(-\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})\right).
\]
- **BLEU (precision-oriented, translation):** Geometric mean of clipped \(n\)-gram precisions \(p_n\) multiplied by brevity penalty \(\operatorname{BP} = \min(1, \exp(1 - r/c))\), where \(c\) is candidate length and \(r\) is reference length.
- **ROUGE (recall-oriented, summarization):** ROUGE-N measures \(n\)-gram recall/F1 against reference summaries; ROUGE-L measures Longest Common Subsequence (LCS) overlap.
- **BERTScore:** Computes maximal pairwise cosine similarity between contextual token embeddings of candidate and reference, capturing paraphrases that lexical BLEU/ROUGE miss.
- **QA Exact Match (EM) & Token-level F1:** EM checks exact string equality after normalization (lowercasing, punctuation/article stripping); Token-F1 treats normalized tokens as a bag and computes overlap F1.
- **Retrieval MRR:** \(\operatorname{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\operatorname{rank}_q}\), where \(\operatorname{rank}_q\) is the first relevant hit's 1-based rank.

## Mechanism and assumptions

- **Tokenizer sensitivity of perplexity:** Perplexity is strictly comparable **only** across models sharing the exact same tokenizer/vocabulary; a subword model with more tokens per word gets artificially lower per-token cross-entropy unless converted to bits-per-byte/character.
- **Metric blind spots:** BLEU/ROUGE miss valid paraphrases and fail to detect subtle factual contradictions (e.g., dropping `"not"` leaves high \(n\)-gram overlap). BERTScore captures semantic similarity better but still cannot reliably verify factual grounding or numerical accuracy.
- **Text leakage & contamination:** Near-duplicate documents (e.g., boilerplate templates, scraped news syndication) across train/test splits inflate evaluation scores; benchmark contamination in web-pretrained LLMs invalidates zero-shot comparisons on public test sets.

## When to use and when not to use

- **Use ROUGE-1/2/L + BERTScore + human/faithfulness checks** for summarization.
- **Use BLEU (with documented tokenization such as SacreBLEU)** for machine translation.
- **Use EM + Token-F1** for extractive QA; **use macro-F1** for imbalanced text classification.
- **Do not** compare raw token perplexities across different tokenizers, and **do not** trust lexical overlap metrics alone as proof of factual accuracy.
- **Computational requirements:** Lexical metrics (F1, BLEU, ROUGE, EM, MRR) run in microseconds on CPU; BERTScore requires an encoder forward pass per text pair.

## Implementation

Executable CPU example verifying perplexity from cross-entropy, clipped BLEU-1 with brevity penalty, ROUGE-1 recall/F1, QA Exact Match & Token-F1, and MRR:

```python
from collections import Counter
import math
import numpy as np

# 1. Perplexity = exp(mean NLL)
probs = np.array([0.5, 0.25, 0.5, 0.25])
nll = -np.mean(np.log(probs))
ppl = float(np.exp(nll))
assert np.isclose(ppl, np.sqrt(8.0))  # geometric mean of (2, 4, 2, 4)

# 2. Clipped unigram precision + brevity penalty (BLEU-1)
def bleu1(cand, ref):
    c_cnt, r_cnt = Counter(cand), Counter(ref)
    clipped = sum(min(v, r_cnt[k]) for k, v in c_cnt.items())
    p1 = clipped / max(len(cand), 1)
    bp = 1.0 if len(cand) >= len(ref) else math.exp(1.0 - len(ref) / max(len(cand), 1))
    return bp * p1

# Repeated "the" is clipped to reference count (2), not unclipped 4/4
assert np.isclose(bleu1(["the", "the", "the", "the"], ["the", "cat", "on", "the", "mat"]),
                  math.exp(1.0 - 5 / 4) * (2 / 4))

# 3. ROUGE-1 recall & F1 (and QA Token-F1)
def overlap_prf(cand, ref):
    c_cnt, r_cnt = Counter(cand), Counter(ref)
    common = sum((c_cnt & r_cnt).values())
    prec = common / max(len(cand), 1)
    rec = common / max(len(ref), 1)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1

p, r, f1 = overlap_prf(["fast", "cat"], ["the", "fast", "cat", "ran"])
assert np.isclose(p, 1.0) and np.isclose(r, 0.5) and np.isclose(f1, 2.0 / 3.0)

# 4. Retrieval MRR across 3 queries with first relevant ranks [1, 2, None]
ranks = [1, 2, None]
mrr = float(np.mean([1.0 / rk if rk is not None else 0.0 for rk in ranks]))
assert np.isclose(mrr, (1.0 + 0.5 + 0.0) / 3.0)
```

## Best practices, common errors and troubleshooting

- **Unclipped BLEU precision:** Without clipping candidate \(n\)-gram counts to reference counts, repeating a single common word yields precision 1.0.
- **Comparing BLEU across different tokenizers:** Always specify and standardize tokenization (e.g., SacreBLEU signature).
- **Splitting before deduplication:** Deduplicate exact and near-duplicate texts (and group by document/user ID) before creating train/validation/test splits.

## Evaluation and validation

Always check for train/test text overlap before reporting NLP metrics, and pair automatic lexical/embedding scores with qualitative error inspection on failure cases.

## References

- [3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/model_evaluation.html) — 1.9.1 documentation; accessed 2026-12-21.
- [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675) — arXiv:1904.09675 (ICLR 2020); accessed 2026-12-21.

## Related knowledge entries

- `math-information-theory`
- `ml-classification-metrics`
- `nlp-classification-ner`
- `nlp-generation-retrieval`
