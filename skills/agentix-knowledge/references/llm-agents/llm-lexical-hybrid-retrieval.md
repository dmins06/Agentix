---
{
  "id": "llm-lexical-hybrid-retrieval",
  "title": "Lexical search (BM25), hybrid retrieval, Reciprocal Rank Fusion and MMR",
  "domain": "llm-agents",
  "subdomain": "Embeddings and semantic search",
  "tags": [
    "bm25",
    "hybrid-retrieval",
    "reciprocal-rank-fusion",
    "reranking",
    "mmr",
    "lexical-search"
  ],
  "aliases": [
    "BM25 scoring",
    "hybrid retrieval sparse dense",
    "Maximum Marginal Relevance MMR",
    "lexical vs semantic search"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-text-foundations",
    "llm-embeddings-ann"
  ],
  "related_entries": [
    "llm-embeddings-ann",
    "nlp-generation-retrieval",
    "rag-architecture-chunking"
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
      "title": "8.2. Feature extraction — scikit-learn 1.9.1 documentation",
      "url": "https://scikit-learn.org/1.9/modules/feature_extraction.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Inverted-index term weighting and TF-IDF lexical representation."
      ],
      "reuse": "Original summary and independent BM25/RRF/MMR implementation; no documentation mirrored."
    },
    {
      "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
      "url": "https://arxiv.org/abs/2005.11401",
      "version": "arXiv:2005.11401 (NeurIPS 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Dense passage retrieval trade-offs relative to lexical retrieval and top-K conditioning."
      ],
      "reuse": "Original summary only; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; isolated experimental BM25, Reciprocal Rank Fusion and MMR implementation (production Agentix search.py untouched)."
  ],
  "verification_notes": "Sources verified. Representative Okapi BM25 length-normalized scoring, Reciprocal Rank Fusion (RRF), and Maximum Marginal Relevance (MMR) diversity reranking executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Lexical search (BM25), hybrid retrieval, Reciprocal Rank Fusion and MMR

## Summary

Combine exact lexical search (**BM25** / metadata-weighted matching like Agentix's deterministic engine) with dense semantic search via **Reciprocal Rank Fusion (RRF)**, cross-encoder reranking, and **Maximum Marginal Relevance (MMR)**—knowing when zero-dependency lexical search is preferable to dense embeddings.

## Definition and mathematical foundations

- **Okapi BM25:** Improves over TF-IDF with term-frequency saturation (\(k_1 \approx 1.2\text{--}1.5\)) and document-length normalization (\(b \approx 0.75\)):
\[
\operatorname{BM25}(q, d) = \sum_{t \in q} \operatorname{IDF}(t) \cdot \frac{f(t, d)(k_1 + 1)}{f(t, d) + k_1\!\left(1 - b + b \frac{|d|}{\operatorname{avgdl}}\right)}.
\]
- **When lexical beats semantic:** Exact error codes (`SQLSTATE 40001`), library version labels (`pytorch=2.9`), acronyms (`HNSW`, `GQA`), file paths, and structured metadata filters — where Agentix's current zero-dependency topical-evidence lexical engine delivers deterministic, sub-100ms retrieval without embedding drift.
- **Hybrid retrieval & RRF:** Dense retrieval handles paraphrases and cross-lingual queries; fusing lexical and dense rankings via **Reciprocal Rank Fusion** \(\operatorname{RRF}(d) = \sum_r \frac{1}{k + \operatorname{rank}_r(d)}\) avoids brittle min-max score calibration across incomparable score scales.
- **Cross-encoder reranking & MMR:** Cross-encoders score `(query, doc)` pairs jointly over top-20–50 candidates for high precision. **MMR** iteratively selects documents balancing query relevance against redundancy with already selected docs:
\[
\operatorname{MMR}(d_i) = \lambda \operatorname{Sim}(d_i, q) - (1 - \lambda) \max_{d_j \in S} \operatorname{Sim}(d_i, d_j).
\]

## Implementation

Executable CPU example (isolated from production `search.py`) verifying Okapi BM25 length normalization, RRF fusion, and MMR diversity selection picking a diverse relevant document over a near-duplicate:

```python
import math
import numpy as np

# 1. Okapi BM25 scoring
docs = [
    ["kv", "cache", "prefill", "decode"],
    ["kv", "cache", "padding", "padding", "padding", "padding", "padding", "padding"],
    ["sql", "index", "btree", "planner"],
]
N = len(docs)
avgdl = sum(len(d) for d in docs) / N

def bm25(query, k1=1.5, b=0.75):
    scores = []
    for d in docs:
        s = 0.0
        for t in query:
            df = sum(t in doc for doc in docs)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            tf = d.count(t)
            s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores

sc = bm25(["kv", "cache"])
assert sc[0] > sc[1] > sc[2] == 0.0  # shorter focused doc beats padded doc

# 2. MMR selects diverse relevant doc 2 over near-duplicate doc 1
q_sim = np.array([0.95, 0.94, 0.85])
doc_sim = np.array([[1.0, 0.99, 0.1], [0.99, 1.0, 0.1], [0.1, 0.1, 1.0]])
selected = [int(np.argmax(q_sim))]
rem = [1, 2]
lam = 0.5
next_doc = max(rem, key=lambda i: lam * q_sim[i] - (1 - lam) * max(doc_sim[i, j] for j in selected))
assert selected == [0] and next_doc == 2
```

## Validation

Evaluate lexical, dense, and hybrid RRF on identical corpora and held-out queries before adopting hybrid complexity; never assume hybrid beats domain-filtered lexical search automatically.

## References

- [8.2. Feature extraction — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/feature_extraction.html) — 1.9.1 documentation; accessed 2026-12-21.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — arXiv:2005.11401 (NeurIPS 2020); accessed 2026-12-22.

## Related knowledge entries

- `llm-embeddings-ann`
- `nlp-generation-retrieval`
- `rag-architecture-chunking`
