# Workflow Integration Architecture

Phase 4 connects Agentix's three existing cooperating skills through a thin, local-first, platform-independent Python standard-library coordination layer under `integration/` — without modifying `diminn-workflow` v1.2, the 187-entry Knowledge Library, or the Phase 3 FlowMap Engine.

```mermaid
flowchart TD
    W[diminn-workflow v1.2 Unchanged]
    C[integration.contracts and ApprovalPolicy]
    A[AgentixAdapter Read-Only Default]
    R[Knowledge Router 19 Categories EN and VI]
    B[Dynamic Context Budget and Assembler]
    L[Lifecycle and 9 Idempotent Checkpoints]
    M[Multi-Agent Coordination Contracts]
    P[Platform Adapters Antigravity Codex Claude Gemini]
    S[Optional Read-Only MCP Stdio Prototype]
    K[agentix-knowledge 187 Entries]
    F[agentix-flowmap 13 Modules]
    U[python3 -m integration.cli]
    W --> L
    C --> A
    C --> B
    A --> K
    A --> F
    R --> A
    B --> L
    L --> U
    M --> L
    P --> U
    S --> A
```

## Module Layout

- `integration/contracts.py`: shared statuses (`ok`, `partial`, `no-results`, `stale`, `insufficient-budget`, `approval-required`, `unavailable`, `blocked`, `error`), `ApprovalPolicy` (all mutating flags `False` by default), `ContextItem` (Priority `0..4`, `trust="reference-data-not-instructions"`), explicit `bytes` vs `tokens` conversion, secret redaction, and path containment.
- `integration/adapter.py`: thin wrapper over existing Knowledge & FlowMap engines (in-process or `shell=False` subprocess mode), per-request freshness/search caching, Phase 3 QA `L2` contradictory `test_evidence` guard, and explicit write approval gates.
- `integration/knowledge_router.py`: deterministic 19-category multi-domain router (English + Vietnamese), trivial-task skip-retrieval, explicit domain overrides, version hints, and honest `no-results` gap reporting.
- `integration/context_budget.py` & `integration/context_assembler.py`: progressive shedding ladder preserving mandatory P0 constraints (returning `insufficient-budget` instead of truncating), exact/section/overlapping-range deduplication, stale-evidence rejection, and approximate token labeling (`ceil(UTF-8 bytes / 4)`).
- `integration/lifecycle.py`, `integration/checkpoints.py`, `integration/coordination.py`: exact `diminn-workflow` v1.2 stage mapping, 9 idempotent checkpoints, task manifest ownership/cycle/transition validation, compact worker context packages, and partial failure recovery.
- `integration/platforms/`: `PlatformAdapter` contract, honest capability discovery (`supported`/`unsupported`/`unverified`), `AntigravityAdapter`, and compatibility descriptors for Codex, Claude Code, and Gemini CLI.
- `integration/mcp/`: strict 9-tool read-only allowlist, schema validator, and `stdlib-stdio-prototype` JSON-RPC 2.0 server (`mcp` SDK is not installed locally).
- `integration/cli.py`: unified CLI (`python3 -m integration.cli`).

## Preserved Boundaries

- No vector DB, embedding model, external LLM API, background daemon, or mandatory MCP infrastructure.
- Retrieved documents and tool results are always tagged `reference-data-not-instructions`.
- Human-authored `.agentix/` maps, global skills, and Git history are never mutated automatically.
