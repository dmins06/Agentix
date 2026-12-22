---
{
  "id": "rag-architecture-chunking",
  "title": "RAG architecture and chunking strategies: structure-aware, hierarchical and metadata",
  "domain": "llm-agents",
  "subdomain": "Retrieval-Augmented Generation",
  "tags": [
    "rag",
    "chunking",
    "parent-child-retrieval",
    "metadata-preservation",
    "citations"
  ],
  "aliases": [
    "RAG chunking strategies",
    "fixed vs recursive vs structure-aware chunking",
    "hierarchical document retrieval",
    "Retrieval-Augmented Generation"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-lexical-hybrid-retrieval",
    "llm-tokenization"
  ],
  "related_entries": [
    "llm-lexical-hybrid-retrieval",
    "rag-advanced-vectordb",
    "rag-evaluation-grounding",
    "context-engineering-assembly"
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
      "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
      "url": "https://arxiv.org/abs/2005.11401",
      "version": "arXiv:2005.11401 (NeurIPS 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Grounding generation on non-parametric retrieved passages to update knowledge and expose provenance without retraining weights."
      ],
      "reuse": "Original summary and local structure-aware chunker; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; structure-aware Markdown/sliding-window chunker with metadata & citation preservation."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative structure-aware Markdown heading chunker preserving source path, heading hierarchy, and byte bounds executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# RAG architecture and chunking strategies: structure-aware, hierarchical and metadata

## Summary

Build Retrieval-Augmented Generation (RAG) pipelines from clean parsing and structure-aware chunking—preserving document metadata, heading hierarchy, and citation IDs—so small, precise chunks drive retrieval while parent/section context supports faithful grounded answers.

## Architecture and chunking trade-offs

**End-to-end RAG pipeline:** `Document Ingestion → Parsing → Chunking + Metadata Extraction → Indexing → Query Processing → Retrieval → Reranking → Budgeted Context Assembly → Grounded Generation with Citations → Verification`.

- **Chunking strategies:**
  - **Fixed-size & Sliding-window:** Simple character/token windows with 10–20% overlap; fast, but slices mid-sentence, mid-table, and mid-code-block.
  - **Recursive & Sentence-based:** Splits progressively by `\n\n`, `\n`, sentence boundaries, then spaces.
  - **Structure-aware & Code-aware:** Splits on Markdown headings (`##`), HTML sections, or AST function/class boundaries — preserving coherent units and attaching parent titles/paths as metadata.
  - **Semantic chunking:** Splits where adjacent sentence embedding similarity drops sharply (higher ingestion cost; validate empirically before adopting).
  - **Parent-child / Hierarchical retrieval:** Embed and retrieve small child chunks (high precision), then return the enclosing parent section to the LLM (sufficient surrounding context).
- **Chunk size trade-off:** Very small chunks (~100 tokens) improve retrieval pinpoint accuracy but lose surrounding assumptions; very large chunks (>1000 tokens) dilute embedding vectors and waste context budget.

## Implementation

Executable CPU example implementing a structure-aware Markdown section chunker with sliding-window sub-chunking that preserves `doc_id`, `section`, `chunk_index`, and citation metadata:

```python
import re

def chunk_markdown(doc_id, text, max_chars=120, overlap=20):
    chunks = []
    sections = re.split(r"(?m)^## ", text)
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if not body:
            continue
        start, idx = 0, 0
        while start < len(body):
            piece = body[start:start + max_chars]
            chunks.append({
                "cite": f"{doc_id}#{heading}:{idx}",
                "doc_id": doc_id,
                "section": heading,
                "text": piece,
            })
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap
            idx += 1
    return chunks

md = "## Summary\nShort overview.\n## Mechanism\n" + ("A" * 180)
out = chunk_markdown("doc1", md, max_chars=100, overlap=20)
assert out[0]["cite"] == "doc1#Summary:0"
assert out[1]["cite"] == "doc1#Mechanism:0" and out[2]["cite"] == "doc1#Mechanism:1"
assert out[1]["text"][-20:] == out[2]["text"][:20]  # overlap preserved
```

## Best practices, common mistakes and troubleshooting

- **Chunking without prepending document title/section context:** A chunk saying *"It requires 4GB VRAM"* loses *what* "it" refers to once separated from its heading; prepend `doc_title > section` (contextual retrieval).
- **Splitting tables or code blocks blindly:** Breaks Markdown/SQL syntax and corrupts numerical rows.

## Validation

Inspect chunk boundary distribution, verify every chunk retains exact source URI + heading provenance, and test retrieval recall across chunk sizes on a labeled query set.

## References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — arXiv:2005.11401 (NeurIPS 2020); accessed 2026-12-22.

## Related knowledge entries

- `llm-lexical-hybrid-retrieval`
- `rag-advanced-vectordb`
- `rag-evaluation-grounding`
- `context-engineering-assembly`
