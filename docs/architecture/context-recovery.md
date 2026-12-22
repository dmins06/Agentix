# Context Recovery Engine Architecture

Phase 5 adds deterministic, local-first, snapshot-aware cross-session and cross-agent context recovery under `integration/recovery/` — without introducing a fourth mandatory skill, database, vector store, external LLM API, or modifying `diminn-workflow` v1.2.

```mermaid
flowchart TD
    M[Memory Store sessions and manifest]
    C[Checkpoint Store chain and write marker]
    K[Compaction Engine reusing context_budget]
    S[Snapshot-Aware Memory and Range Recovery]
    D[11-Category Conflict Detector]
    H[Portable Cross-Agent Handoff]
    R[15-Step Recovery Engine Read-Only]
    Sec[Security Checksum Redaction and Poisoning Defense]
    CLI[python3 -m integration.cli]
    M --> R
    C --> R
    K --> R
    S --> R
    D --> R
    H --> R
    Sec --> M
    Sec --> C
    Sec --> H
    R --> CLI
```

## Module Layout (`integration/recovery/`)

- `contracts.py`: shared versioned contracts (`version 0.5.0`, `SCHEMA_VERSION = 1`), 11 `RECOVERY_STATUSES`, 13 `MEMORY_CATEGORIES`, 5 `MEMORY_RECORD_TYPES`, 5 `SNAPSHOT_MEMORY_STATES`, 7 `TEST_FRESHNESS_STATES`, 11 `CONFLICT_CATEGORIES`, 5 `HANDOFF_MODES`, 12 `MANDATORY_COMPACTION_FIELDS`, and deny-all `MemoryApprovalPolicy`.
- `security.py`: strict `.agentix/memory/` path containment, bounded `lstat`/`O_NOFOLLOW`/`O_NONBLOCK`/`S_ISREG` JSON reads, atomic temp-file writes, SHA-256 checksum helpers (corruption detection, **not** cryptographic authorship), recursive secret redaction, global contradictory `test_evidence` guard, and prompt-injection/poisoning detection.
- `memory_store.py` & `checkpoint_store.py`: structured session memory (no raw transcripts/hidden reasoning) and chained persistent checkpoints with no-op skip, recovery marker, corrupt-latest fallback, optimistic concurrency guard (`expected_latest_id`), and bounded retention.
- `compaction.py`: zero-LLM evidence-preserving compaction delegating strictly to Phase 4 `integration.context_budget.allocate_budget`.
- `snapshot_memory.py` & `conflict_detector.py`: selective invalidation, `symbol_map` source range recovery, 7-state test freshness, and safe deterministic reconciliation (never auto-resolving conflicting constraints, approvals, or architectural decisions).
- `handoff.py`: platform-neutral portable JSON handoff packages (`approval_claims_stripped`, dry-run default, no proprietary conversation IDs).
- `recovery_engine.py`: read-only 15-step interrupted task recovery with replay safety (`completed_with_evidence` / `incomplete_pending` / `unknown_uncertain`).

## Storage & Git Privacy

- `.agentix/memory/manifest.json` & `.agentix/memory/handoffs/` (portable artifacts).
- `.gitignore` excludes private local session memory (`.agentix/memory/sessions/`, `.agentix/memory/archive/`, `.agentix/memory/checkpoints/.write-in-progress.json`).
