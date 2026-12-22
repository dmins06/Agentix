# Agentix project map

Start each session with `python3 -m integration.cli status --format text`, `python3 -m integration.cli recovery status --format text`, the preserved workflow, [context](PROJECT_CONTEXT.md), [state](STATE.json), [handoff](HANDOFF.md), and actual Git status. Phase 3–5 changes sit uncommitted above `ab8bdaa`; no staging, commit or push was authorized.

- Structure: [architecture](ARCHITECTURE.mmd), [file map](FILE_MAP.json), [decisions](DECISIONS.md), [Phase 3 tasks](tasks/phase-3.json), [Phase 4 tasks](tasks/phase-4.json), [Phase 5 tasks](tasks/phase-5.json).
- Automated Artifacts (machine-generated): [snapshot](snapshots/current.json), [symbol map](generated/SYMBOL_MAP.json), [dependency graph](generated/DEPENDENCY_GRAPH.json), [observed architecture](generated/OBSERVED_ARCHITECTURE.mmd), [generated handoff](generated/GENERATED_HANDOFF.md).
- Context Recovery Flows: [memory & checkpoints](flows/context-recovery-memory.mmd), [snapshot & conflicts](flows/snapshot-invalidation-conflicts.mmd), [handoff & security](flows/cross-agent-handoff-security.mmd).
- Integration Flows: [workflow lifecycle](flows/workflow-integration-lifecycle.mmd), [routing & context](flows/knowledge-routing-context.mmd), [MCP trust boundaries](flows/mcp-trust-boundaries.mmd).
- FlowMap Flows: [freshness & sync](flows/flowmap-freshness-sync.mmd), [AST & impact](flows/flowmap-ast-impact.mmd), [context & handoff](flows/flowmap-context-handoff.mmd).
- Lifecycle & Knowledge Flows: [session](flows/session-lifecycle.mmd), [context recovery](flows/context-recovery.mmd), [ingestion](flows/knowledge-ingestion.mmd), [sources](flows/source-verification.mmd), [catalog](flows/catalog-generation.mmd), [loading](flows/knowledge-retrieval.mmd), [search](flows/search-engine.mmd).
- Guides & Reports: [Context Recovery Guide](../docs/guides/context-recovery.md), [Session Handoff Guide](../docs/guides/session-handoff.md), [Phase 5 Report](../docs/phase-5-report.md), [Phase 4 Report](../docs/phase-4-report.md), [Phase 3 Report](../docs/phase-3-report.md), [Phase 2 Completion](../docs/phase-2-completion-report.md).

Current scope: **Phase 5 (Context Recovery Engine) complete**; **187 verified knowledge entries, 0 drafts**, **Phase 3 FlowMap Engine**, and **Phase 4 Integration Layer** preserved. Next milestone: **Phase 6 — Controlled end-to-end agent evaluation (Configs A–E)**.
