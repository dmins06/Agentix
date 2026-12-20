# Agentix project map

**Start here at every session.** Activate `diminn-workflow`, then read [context](PROJECT_CONTEXT.md), [state](STATE.json) and [handoff](HANDOFF.md). Inspect Git status, staged/unstaged changes and untracked files before trusting maps. The branch still has no commits; its baseline remains null.

- System view: [architecture](ARCHITECTURE.mmd) and [decisions](DECISIONS.md).
- Source selection: [file map](FILE_MAP.json), with separate knowledge contracts, source entries and engine modules.
- Session coordination: [session lifecycle](flows/session-lifecycle.mmd) and [context recovery](flows/context-recovery.mmd).
- Retrieval work: [retrieval flow](flows/knowledge-retrieval.mmd) and [search engine](flows/search-engine.mmd).
- Authoring work: [ingestion](flows/knowledge-ingestion.mmd), [source verification](flows/source-verification.mmd) and [catalog generation](flows/catalog-generation.mmd).
- Integration rules: [lifecycle contract](../docs/architecture/lifecycle.md).

Phase 2.1–2.2 is implemented with six verified seeds and a standard-library catalog/search engine. Read the [coverage tracker](../skills/agentix-knowledge/COVERAGE.md) before assuming topic coverage. FlowMap synchronization remains manual; source files override map claims.
