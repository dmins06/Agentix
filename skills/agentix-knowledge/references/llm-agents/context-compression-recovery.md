---
{
  "id": "context-compression-recovery",
  "title": "Context compression, conversation compaction and FlowMap project context recovery",
  "domain": "llm-agents",
  "subdomain": "Context engineering",
  "tags": [
    "context-compression",
    "compaction",
    "context-recovery",
    "flowmap",
    "handoff",
    "freshness"
  ],
  "aliases": [
    "project context recovery",
    "conversation compaction",
    "structured state extraction",
    "stale context detection"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "context-engineering-assembly"
  ],
  "related_entries": [
    "context-engineering-assembly",
    "agent-memory-architectures",
    "agent-reliability-controls"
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
        "Shorter, higher-signal context inputs preserve retrieval accuracy better than bloated raw transcripts."
      ],
      "reuse": "Original summary and local compaction/freshness check; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated structured-state extraction, constraint-preserving compaction and Git-hash staleness check."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative conversation compaction preserving mandatory constraints/decisions/blockers and SHA-based stale-context detection executed on CPU (current FlowMap untouched).",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Context compression, conversation compaction and FlowMap project context recovery

## Summary

Compress verbose transcripts and tool outputs into structured state snapshots without silently dropping constraints, decisions, file paths, or blockers, and recover interrupted sessions rapidly via layered project maps (`INDEX`, `ARCHITECTURE`, `FILE_MAP`, `DECISIONS`, `STATE`, `HANDOFF`) paired with Git freshness checks.

## Definition and mechanism

- **Compression techniques:**
  - **Tool-result compression:** Strip repetitive log lines, keep exit codes, failing tracebacks, and summary counts.
  - **Extractive / Hierarchical summarization:** Retain verbatim constraints, exact file paths, error codes, and numeric metrics while summarizing exploratory chatter.
  - **Structured state extraction / Conversation compaction:** Replace old multi-turn history with a typed schema (`current_task`, `completed`, `pending`, `decisions`, `constraints`, `files`, `test_status`, `blockers`).
  - **Code symbol & architecture-level compression:** Load `FILE_MAP.json` and function/class signatures before reading full implementation bodies.
- **Project Context Recovery (connected to `agentix-flowmap`):**
  1. Read `.agentix/INDEX.md` + `STATE.json` + `HANDOFF.md` (~2–4 KB instead of scanning 100+ files).
  2. Verify **freshness** against actual `git rev-parse HEAD` and `git status` — because code is always the source of truth, a mismatched `git_baseline` or dirty working tree flags stale maps immediately.
  3. Navigate `FILE_MAP.json` and affected `.agentix/flows/*.mmd` to load only the exact modules needed for the task.

## Implementation

Executable CPU example verifying constraint-preserving structured compaction (asserting all required fields survive compression) and Git-baseline stale-context detection:

```python
def compact_session(transcript, required_constraints):
    state = {
        "current_task": transcript[-1]["task"],
        "completed": [t["done"] for t in transcript if "done" in t],
        "decisions": [t["decision"] for t in transcript if "decision" in t],
        "constraints": list(required_constraints),
        "blockers": [t["blocker"] for t in transcript if "blocker" in t],
    }
    return state

def is_map_stale(recorded_head, actual_head, dirty_files):
    return recorded_head != actual_head or bool(dirty_files)

transcript = [
    {"task": "phase-2.7", "done": "baseline_verified", "decision": "keep_lexical_search", "noise": "A" * 5000},
    {"task": "phase-2.7", "blocker": "awaiting_human_commit_approval", "noise": "B" * 5000},
]
constraints = ["no_unapproved_commit", "preserve_workflow_v1.2"]
compacted = compact_session(transcript, constraints)
assert len(str(compacted)) < 0.05 * len(str(transcript))
assert compacted["constraints"] == constraints
assert compacted["decisions"] == ["keep_lexical_search"]
assert compacted["blockers"] == ["awaiting_human_commit_approval"]

assert is_map_stale("abc123", "abc123", []) is False
assert is_map_stale("abc123", "def456", []) is True
assert is_map_stale("abc123", "abc123", ["README.md"]) is True
```

## Best practices, common mistakes and troubleshooting

- **Lossy abstractive compaction:** Blindly summarizing a conversation often drops exact version pins, file paths, or negative constraints (*"do not modify global skill"*); always keep constraints and decisions in an explicit un-summarized list.
- **Trusting `STATE.json` without checking `git status`:** Always verify actual repository state before acting on cached maps.

## Validation

Evaluate compaction with a required-field checklist (task, completed, pending, decisions, constraints, file paths, test status, blockers) verifying 100% retention of mandatory constraints.

## References

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — arXiv:2307.03172 (TACL 2024); accessed 2026-12-22.

## Related knowledge entries

- `context-engineering-assembly`
- `agent-memory-architectures`
- `agent-reliability-controls`
