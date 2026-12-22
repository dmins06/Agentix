---
{
  "id": "rag-advanced-vectordb",
  "title": "Advanced RAG patterns and vector database selection (FAISS, pgvector, Qdrant, Milvus)",
  "domain": "llm-agents",
  "subdomain": "Retrieval-Augmented Generation",
  "tags": [
    "advanced-rag",
    "vector-databases",
    "pgvector",
    "qdrant",
    "faiss",
    "query-rewriting"
  ],
  "aliases": [
    "GraphRAG CRAG Self-RAG Agentic RAG",
    "FAISS Chroma Qdrant Milvus Weaviate pgvector",
    "multi-query contextual retrieval"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "rag-architecture-chunking",
    "llm-embeddings-ann"
  ],
  "related_entries": [
    "rag-architecture-chunking",
    "llm-embeddings-ann",
    "db-engine-selection",
    "rag-evaluation-grounding"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "FAISS — Facebook AI Similarity Search",
      "url": "https://github.com/facebookresearch/faiss",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "maintainer-source",
      "claims": [
        "In-process vector similarity search library without built-in database persistence or metadata filtering."
      ],
      "reuse": "Original summary only; no code copied."
    },
    {
      "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
      "url": "https://arxiv.org/abs/2005.11401",
      "version": "arXiv:2005.11401 (NeurIPS 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Foundational RAG retrieval-conditioning baseline against which advanced query/reranking extensions must be evaluated."
      ],
      "reuse": "Original summary only; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated query-decomposition + retrieval-cache simulation (no vector database required for Agentix)."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative multi-query decomposition and deterministic retrieval-cache hit check executed on CPU; experimental RAG variants explicitly distinguished from proven baselines.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Advanced RAG patterns and vector database selection (FAISS, pgvector, Qdrant, Milvus)

## Summary

Add advanced RAG techniques (query rewriting, multi-query decomposition, contextual retrieval, caching, reranking, GraphRAG/CRAG/Self-RAG/Agentic RAG) only when baseline RAG evaluation exposes specific failure modes, and choose vector storage (`pgvector`, FAISS, Qdrant, Chroma, Milvus, Weaviate) strictly by scale, filtering, and operational complexity.

## Advanced RAG patterns (research vs production)

- **High-ROI production patterns:** **Contextual retrieval** (prepending doc/section summary before indexing), **query rewriting** (resolving pronouns in multi-turn chat), **metadata self-query filters**, **hybrid lexical+dense + cross-encoder reranking**, and **retrieval caching** (memoizing repeated normalized queries).
- **Specialized / experimental patterns (higher latency & cost; not universally superior):**
  - **Multi-query / Query decomposition / Multi-hop:** Splits complex questions into sub-queries and merges results.
  - **Corrective RAG (CRAG) / Self-RAG / Adaptive RAG:** Grades retrieved evidence relevance before generation, triggering fallback web/tool search or abstention when confidence is low.
  - **GraphRAG:** Extracts entity-relation graphs for global corpus-wide synthesis queries (*"What are the top themes across 10,000 docs?"*), at high indexing LLM cost.
  - **Agentic RAG:** Lets an agent iteratively choose search tools, filters, and follow-up queries under strict step/token budgets.

## Vector database selection matrix

| Store | Architecture | Best Fit | Key Limitation |
| --- | --- | --- | --- |
| **None / Lexical** | Local JSON/BM25 | Small structured repos (<10k docs, e.g., Agentix today) | No semantic paraphrase matching |
| **FAISS** | In-process C++/Python lib | Offline research, static read-only indexes | No native ACID DB, metadata filter, or distributed server |
| **pgvector** | PostgreSQL extension | Teams already on Postgres needing ACID + SQL joins + <5M vectors | Lower extreme-scale throughput than dedicated engines |
| **Chroma** | Embedded/local Python DB | Fast local prototyping | Less mature for massive multi-tenant clusters |
| **Qdrant** | Rust vector DB | Fast filtered HNSW, payload indexing, sparse+dense hybrid | Extra service to operate |
| **Milvus / Weaviate** | Distributed vector DBs | Tens/hundreds of millions of vectors, multi-tenant cloud scale | High operational/memory footprint |

## Implementation

Executable CPU example demonstrating deterministic query-decomposition union and normalized retrieval caching:

```python
corpus = {
    "d1": "LoRA freezes base weights and trains low-rank adapters",
    "d2": "QLoRA quantizes base weights to 4-bit NF4 with LoRA adapters",
}
cache = {}

def cached_retrieve(subquery):
    key = " ".join(subquery.lower().split())
    if key in cache:
        return cache[key], True
    hits = [did for did, txt in corpus.items() if any(w in txt.lower() for w in key.split())]
    cache[key] = hits
    return hits, False

# Decompose "Compare LoRA vs QLoRA" into two sub-queries and merge unique doc IDs
subqueries = ["LoRA adapters", "QLoRA NF4"]
merged = []
for sq in subqueries:
    hits, was_cached = cached_retrieve(sq)
    assert was_cached is False
    for h in hits:
        if h not in merged:
            merged.append(h)
assert merged == ["d1", "d2"]
# Second identical subquery hits cache
_, was_cached_2 = cached_retrieve("  lora   adapters ")
assert was_cached_2 is True
```

## Validation

Always benchmark advanced RAG extensions against a strong hybrid baseline on latency, token cost, and held-out answer faithfulness before adopting them.

## References

- [FAISS — Facebook AI Similarity Search](https://github.com/facebookresearch/faiss) — accessed 2026-12-22.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — arXiv:2005.11401 (NeurIPS 2020); accessed 2026-12-22.

## Related knowledge entries

- `rag-architecture-chunking`
- `llm-embeddings-ann`
- `db-engine-selection`
- `rag-evaluation-grounding`
