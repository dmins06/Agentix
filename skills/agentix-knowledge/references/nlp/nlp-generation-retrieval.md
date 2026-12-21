---
{
  "id": "nlp-generation-retrieval",
  "title": "Translation, summarization, question answering and semantic retrieval",
  "domain": "nlp",
  "subdomain": "NLP applications",
  "tags": [
    "machine-translation",
    "text-summarization",
    "question-answering",
    "information-retrieval",
    "semantic-search",
    "document-similarity"
  ],
  "aliases": [
    "extractive vs abstractive summarization",
    "bi-encoder vs cross-encoder",
    "extractive QA"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-embeddings-similarity",
    "nlp-pretrained-transformers"
  ],
  "related_entries": [
    "nlp-embeddings-similarity",
    "nlp-pretrained-transformers",
    "nlp-evaluation-leakage"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
      "url": "https://arxiv.org/abs/1910.10683",
      "version": "arXiv:1910.10683 (JMLR 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Encoder-decoder text-to-text formulation for machine translation, abstractive summarization and question answering."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "8.2. Feature extraction — scikit-learn 1.9.1 documentation",
      "url": "https://scikit-learn.org/1.9/modules/feature_extraction.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "TF-IDF cosine document similarity for lexical information retrieval."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, scikit-learn 1.9.0; synthetic local corpus."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative TF-IDF lexical retrieval + Reciprocal Rank Fusion (hybrid ranking) and extractive QA span-logit selection executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Translation, summarization, question answering and semantic retrieval

## Summary

Match conditional NLP applications to their structural output contract: seq2seq decoders for translation and abstractive summarization, span-pointer heads for extractive QA, and lexical + dense bi-encoder/cross-encoder stages for document similarity and information retrieval.

## Definition and mathematical foundations

- **Machine translation & abstractive summarization:** Model conditional generation \(P_\theta(y \mid x) = \prod_{t=1}^{|y|} P_\theta(y_t \mid y_{<t}, x)\) using beam search (or length-penalized beam search \(\log P(y \mid x) / |y|^\alpha\)) to decode high-probability sequences. Extractive summarization selects verbatim source sentences, guaranteeing source faithfulness at the cost of fluency.
- **Extractive Question Answering (QA):** Predicts start and end token probabilities \(p_{\text{start}}(i), p_{\text{end}}(j)\) over a context passage and selects the valid span \((i^*, j^*)\) maximizing \(\log p_{\text{start}}(i) + \log p_{\text{end}}(j)\) subject to \(i \le j \le i + L_{\max}\).
- **Information retrieval & hybrid fusion:** Combines lexical retrieval (BM25 / TF-IDF cosine) with dense semantic search (bi-encoder cosine similarity) using Reciprocal Rank Fusion:
\[
\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)} \quad (\text{typically } k = 60).
\]

## Mechanism and assumptions

- **Bi-encoder vs cross-encoder retrieval:** Bi-encoders embed query and document independently so document vectors can be pre-indexed for fast retrieval; cross-encoders jointly attend over `(query, document)` pairs for higher reranking accuracy at \(O(K)\) inference cost over top-\(K\) candidates.
- **Decoding trade-offs:** Greedy decoding is fast but myopic; beam search improves translation/summarization adequacy; temperature/top-\(p\) sampling is reserved for creative generation, not factual extraction.
- **Scope boundary:** Production vector databases, RAG orchestration, and LLM agent memory are deferred to planned Phase 2.7 (`llm-agents`).

## When to use and when not to use

- **Use extractive summarization / extractive QA** when hallucination risk is unacceptable and answers must quote source spans verbatim.
- **Use hybrid lexical + dense retrieval** when queries mix exact identifiers/acronyms with natural-language paraphrases.
- **Avoid** running a cross-encoder over an entire unindexed corpus; always retrieve top-\(K\) with lexical or bi-encoder search first.
- **Computational requirements:** Beam search multiplies decoder compute by beam width \(B\); keep \(B \in [2, 5]\) on limited VRAM.

## Implementation

Executable CPU example verifying TF-IDF cosine document retrieval, Reciprocal Rank Fusion (RRF), and constrained extractive QA span decoding (`start <= end`):

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Lexical document similarity + Reciprocal Rank Fusion
corpus = [
    "gradient descent optimization for neural networks",
    "kalman filter object tracking in video frames",
    "temporal cross validation prevents forecasting leakage",
]
vec = TfidfVectorizer()
D = vec.fit_transform(corpus)
q = vec.transform(["forecasting leakage cross validation"])
lex_scores = (D @ q.T).toarray().ravel()
lex_rank = np.argsort(-lex_scores)
assert int(lex_rank[0]) == 2

# RRF combining lexical ranks [2, 0, 1] and dense ranks [2, 1, 0]
def rrf(rankings, k=60):
    scores = {}
    for rank_list in rankings:
        for pos, doc_id in enumerate(rank_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

fused = rrf([lex_rank.tolist(), [2, 1, 0]])
assert fused[0][0] == 2

# 2. Extractive QA constrained span selection (i <= j)
start_logits = np.array([-1.0, 2.5, 0.2, 3.0])  # max start is index 3
end_logits = np.array([0.0, 0.5, 2.8, -2.0])    # max end is index 2 (< 3!)
best_score, best_span = -np.inf, None
for i in range(len(start_logits)):
    for j in range(i, len(end_logits)):
        s = start_logits[i] + end_logits[j]
        if s > best_score:
            best_score, best_span = s, (i, j)
assert best_span == (1, 2)  # avoids invalid (3, 2) span
```

## Best practices, common errors and troubleshooting

- **Unconstrained QA argmax:** Taking `argmax(start_logits)` and `argmax(end_logits)` independently can yield invalid spans where `start > end`; always enforce `i <= j` and maximum span length.
- **Faithfulness failures in abstractive summarization:** High ROUGE scores do not guarantee factual consistency; audit abstractive outputs against source passages.
- **Evaluating retrieval only by top-1:** Report Recall@K, MRR, and nDCG@K on labeled query-document sets.

## Evaluation and validation

Evaluate translation with BLEU/chrF, summarization with ROUGE + BERTScore + faithfulness audits, QA with Exact Match + Token F1, and retrieval with Recall@K and MRR (see `nlp-evaluation-leakage`).

## References

- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) — arXiv:1910.10683 (JMLR 2020); accessed 2026-12-21.
- [8.2. Feature extraction — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/feature_extraction.html) — 1.9.1 documentation; accessed 2026-12-21.

## Related knowledge entries

- `nlp-embeddings-similarity`
- `nlp-pretrained-transformers`
- `nlp-evaluation-leakage`
