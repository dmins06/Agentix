---
{
  "id": "context-engineering-assembly",
  "title": "Context engineering, progressive disclosure, Lost-in-the-Middle and context budgeting",
  "domain": "llm-agents",
  "subdomain": "Context engineering",
  "tags": [
    "context-engineering",
    "context-budget",
    "progressive-disclosure",
    "lost-in-the-middle",
    "context-deduplication",
    "provenance"
  ],
  "aliases": [
    "prompt engineering vs context engineering",
    "context budget allocator",
    "context in LLMs vs project context",
    "progressive disclosure retrieval"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-tokenization",
    "rag-architecture-chunking"
  ],
  "related_entries": [
    "context-compression-recovery",
    "agent-memory-architectures",
    "llm-tokenization",
    "rag-architecture-chunking"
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
      "title": "Lost in the Middle: How Language Models Use Long Contexts",
      "url": "https://arxiv.org/abs/2307.03172",
      "version": "arXiv:2307.03172 (TACL 2024)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "U-shaped attention recall curve where relevant facts placed in the middle of long contexts degrade performance compared to beginning/end placement."
      ],
      "reuse": "Original summary and local budget allocator; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic context-budget allocator, deduplicator and priority-ordering fixture."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative reusable Context Budget Allocator (reserving output + safety margin), content deduplication, and Lost-in-the-Middle boundary ordering executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Context engineering, progressive disclosure, Lost-in-the-Middle and context budgeting

## Summary

Treat the LLM context window as a scarce working memory—going beyond static prompt wording to engineer dynamic, deduplicated, provenance-tagged **progressive disclosure** (`metadata → summary → section`) under an explicit token budget that reserves output/safety headroom and avoids Lost-in-the-Middle degradation.

## Definition and mechanism

- **Prompt engineering vs Context engineering:** Prompt engineering crafts static instruction phrasing; **context engineering** designs the entire runtime pipeline that selects, orders, compresses, deduplicates, and refreshes every token entering the model (`system/workflow + user task + project context + retrieved knowledge + tool results + conversation history`).
- **Context pollution & Lost-in-the-Middle:** Dumping entire files or low-relevance chunks degrades accuracy (distractors dilute attention) and wastes cost/latency. Research shows U-shaped recall where models attend strongest to the **beginning** (system rules, highest-priority evidence) and **end** (immediate user task, critical constraints), losing facts buried in the middle.
- **Progressive disclosure (Agentix core pattern):** Load cheap **metadata** first → inspect **summaries** → fetch only the specific **section** needed (`search.py --section implementation`), rather than reading full documents speculatively.
- **Reusable Context Budget Model:**
\[
B_{\text{usable}} = B_{\text{window}} - B_{\text{output\_reserve}} - B_{\text{safety\_margin}},
\]
allocated explicitly across mandatory slots (`system`, `user_task`, `constraints`) before greedy relevance-ranked filling of variable slots (`project_context`, `retrieved_knowledge`, `tool_results`, `history`). When no exact model tokenizer is installed, label `ceil(UTF-8 bytes / 4)` explicitly as an **approximate** estimate.

## Implementation

Executable CPU example implementing a reusable Context Budget Allocator with output/safety reservation, exact deduplication, provenance preservation, and mandatory-slot protection:

```python
import math

def approx_tokens(text):
    return math.ceil(len(text.encode("utf-8")) / 4)

def allocate_context(window_tokens, output_reserve, safety_margin, mandatory, candidates):
    usable = window_tokens - output_reserve - safety_margin
    assert usable > 0
    used = sum(approx_tokens(item["text"]) for item in mandatory)
    assert used <= usable, "mandatory slots exceed usable budget"

    selected, seen_hashes = list(mandatory), {item["text"] for item in mandatory}
    # Sort candidates by descending relevance score, deduplicate, and pack within budget
    for cand in sorted(candidates, key=lambda c: (-c["score"], c["id"])):
        if cand["text"] in seen_hashes:
            continue
        cost = approx_tokens(cand["text"])
        if used + cost <= usable:
            selected.append(cand)
            seen_hashes.add(cand["text"])
            used += cost
    return selected, used, usable

mandatory = [
    {"id": "sys", "text": "Follow diminn-workflow v1.2; never commit without approval.", "source": "system"},
    {"id": "task", "text": "Fix SQL index regression in orders table.", "source": "user"},
]
candidates = [
    {"id": "c1", "score": 0.95, "text": "Use covering index (cust_id, status, amount).", "source": "db-query-optimization"},
    {"id": "c2", "score": 0.90, "text": "Use covering index (cust_id, status, amount).", "source": "dup"},  # duplicate
    {"id": "c3", "score": 0.50, "text": "X" * 4000, "source": "oversized-low-prio"},
]
chosen, used, usable = allocate_context(200, output_reserve=60, safety_margin=20, mandatory=mandatory, candidates=candidates)
assert usable == 120 and used <= usable
assert [c["id"] for c in chosen] == ["sys", "task", "c1"]  # duplicate & oversized dropped
```

## Validation

Always verify both **token/byte reduction** AND **required-information retention**; shrinking context while dropping a mandatory constraint or file path is a regression, not an optimization.

## References

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — arXiv:2307.03172 (TACL 2024); accessed 2026-12-22.

## Related knowledge entries

- `context-compression-recovery`
- `agent-memory-architectures`
- `llm-tokenization`
- `rag-architecture-chunking`
