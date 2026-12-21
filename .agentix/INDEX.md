# Agentix project map

Start each session with the preserved workflow, [context](PROJECT_CONTEXT.md), [state](STATE.json), [handoff](HANDOFF.md) and actual Git status. Phase 2.6 changes sit uncommitted above committed Phase 2.5 baseline `f7cf3f8`; no staging, commit or push was authorized.

- Structure: [architecture](ARCHITECTURE.mmd), [file map](FILE_MAP.json), [decisions](DECISIONS.md).
- Lifecycle: [session](flows/session-lifecycle.mmd), [context recovery](flows/context-recovery.mmd).
- Knowledge: [ingestion](flows/knowledge-ingestion.mmd), [sources](flows/source-verification.mmd), [catalog](flows/catalog-generation.mmd).
- Retrieval: [loading](flows/knowledge-retrieval.mmd), [search](flows/search-engine.mmd), [Phase 2.6 retrieval](../docs/evaluation/phase-2.6-retrieval-results.json).
- Validation: [foundation](flows/foundation-validation.mmd), [ML/DL](flows/ml-dl-validation.mmd), [Specialized AI](flows/specialized-ai-validation.mmd), [Data Infrastructure](flows/data-infra-validation.mmd).
- Coverage: [generated tracker](../skills/agentix-knowledge/COVERAGE.md), [Specialized AI guide](../docs/guides/specialized-ai.md), [Data Infrastructure guide](../docs/guides/data-infrastructure.md).
- Completion evidence: [Phase 2.6 report](../docs/phase-2.6-report.md).

Current scope: 119 verified entries, zero drafts; 113 authored examples + 2 failure-injection tests on CPU (179 total CPU tests) and 21 PyTorch examples also on CUDA. Matcher unchanged; maps manually maintained. Next milestone: Phase 2.7 Generative AI, LLMs, RAG, AI Agents, MCP and Context Engineering.
