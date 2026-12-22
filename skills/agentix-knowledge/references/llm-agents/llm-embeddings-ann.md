---
{
  "id": "llm-embeddings-ann",
  "title": "Dense embeddings, similarity metrics and Approximate Nearest Neighbor indexes (HNSW, IVF, PQ)",
  "domain": "llm-agents",
  "subdomain": "Embeddings and semantic search",
  "tags": [
    "embeddings",
    "ann-search",
    "hnsw",
    "ivf",
    "product-quantization",
    "semantic-search"
  ],
  "aliases": [
    "embedding similarity cosine dot L2",
    "HNSW IVF Product Quantization",
    "vector indexing recall latency",
    "embedding version migration"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-embeddings-similarity",
    "math-projections"
  ],
  "related_entries": [
    "nlp-embeddings-similarity",
    "llm-lexical-hybrid-retrieval",
    "rag-advanced-vectordb",
    "db-query-optimization"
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
      "title": "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs",
      "url": "https://arxiv.org/abs/1603.09320",
      "version": "arXiv:1603.09320 (IEEE TPAMI 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Multi-layer proximity graph HNSW achieving logarithmic-like ANN search with tunable recall-latency parameters (M, efConstruction, efSearch)."
      ],
      "reuse": "Original summary and local exact-NN NumPy check; no paper redistributed."
    },
    {
      "title": "FAISS — Facebook AI Similarity Search",
      "url": "https://github.com/facebookresearch/faiss",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "maintainer-source",
      "claims": [
        "Exact Flat, Inverted File (IVF), HNSW and Product Quantization (PQ) vector index trade-offs."
      ],
      "reuse": "Original summary only; no code copied."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic dense vector exact-NN, metric equivalence and metadata pre-filtering."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative unit-sphere equivalence of cosine, dot-product and Euclidean ranking plus metadata-filtered exact NN executed on CPU (FAISS not installed).",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Dense embeddings, similarity metrics and Approximate Nearest Neighbor indexes (HNSW, IVF, PQ)

## Summary

Choose embedding models matched to language/code/domain needs, normalize unit vectors so cosine, dot-product, and Euclidean rankings agree, use exact search for small corpora (<100k vectors), and adopt ANN indexes (HNSW, IVF, Product Quantization) with pre-filtering and versioned re-indexing only when scale demands it.

## Definition and mathematical foundations

For \(L_2\)-normalized vectors \(\hat{u}, \hat{v} \in \mathbb{R}^d\) (\(\|\hat{u}\|_2 = \|\hat{v}\|_2 = 1\)):
\[
\|\hat{u} - \hat{v}\|_2^2 = 2 - 2(\hat{u}^T \hat{v}) = 2(1 - \cos(\hat{u}, \hat{v})),
\]
so maximizing cosine similarity, maximizing dot product, and minimizing Euclidean distance yield **identical nearest-neighbor rankings**.

- **Exact vs Approximate Nearest Neighbor (ANN):**
  - **Exact (Flat):** \(O(Nd)\) brute-force scan — 100% recall, fast enough in NumPy/FAISS up to ~50k–100k vectors.
  - **HNSW (Hierarchical Navigable Small World):** Multi-layer graph delivering high recall (>95%) and sub-millisecond query latency at the cost of higher RAM (stores graph edges + full vectors; tune `M`, `efConstruction`, `efSearch`).
  - **IVF (Inverted File):** Clusters vectors with \(k\)-means into `nlist` cells and probes only `nprobe` closest centroids.
  - **Product Quantization (PQ):** Splits \(d\)-dim vectors into \(m\) subspaces quantized to 8-bit centroids, cutting RAM 8–32× at the cost of approximate distance error (often paired with full-precision reranking).
- **Metadata filtering & Embedding version migration:** **Post-filtering** after ANN top-K can return 0 results when filters are selective; prefer **pre-filtering** or filtered HNSW traversal. Vectors from different embedding models (or different versions of the same model) live in **incompatible geometric spaces** — upgrading an embedding model requires re-embedding the entire corpus (blue/green index swap).

## Implementation

Executable CPU example verifying unit-vector cosine/dot/L2 rank identity and metadata-filtered exact nearest-neighbor search:

```python
import numpy as np

rng = np.random.default_rng(7)
docs = rng.normal(size=(20, 8))
q = rng.normal(size=(8,))
docs_n = docs / np.linalg.norm(docs, axis=1, keepdims=True)
q_n = q / np.linalg.norm(q)

# On unit sphere, dot-product, cosine, and negative L2 distance produce identical ranking
rank_dot = np.argsort(-(docs_n @ q_n))
rank_l2 = np.argsort(np.linalg.norm(docs_n - q_n, axis=1))
assert np.array_equal(rank_dot, rank_l2)

# Pre-filtered metadata search avoids empty post-filter results
domains = ["cv" if i % 4 == 0 else "nlp" for i in range(20)]
cv_idx = np.array([i for i, d in enumerate(domains) if d == "cv"])
cv_scores = docs_n[cv_idx] @ q_n
top_cv = int(cv_idx[int(np.argmax(cv_scores))])
assert domains[top_cv] == "cv"
```

## Best practices, common mistakes and troubleshooting

- **Mixing vectors from two embedding models in one index:** Produces meaningless cosine distances; store `embedding_model_id` in index metadata and enforce version checks.
- **Building HNSW for 500 documents:** Adds complexity and approximate recall loss when exact matrix multiplication takes <0.1 ms.

## Validation

Measure Recall@K of ANN indexes against exact brute-force search on held-out queries before deploying tuned `efSearch`/`nprobe` settings.

## References

- [Efficient and robust approximate nearest neighbor search using HNSW](https://arxiv.org/abs/1603.09320) — arXiv:1603.09320 (IEEE TPAMI 2020); accessed 2026-12-22.
- [FAISS — Facebook AI Similarity Search](https://github.com/facebookresearch/faiss) — accessed 2026-12-22.

## Related knowledge entries

- `nlp-embeddings-similarity`
- `llm-lexical-hybrid-retrieval`
- `rag-advanced-vectordb`
- `db-query-optimization`
