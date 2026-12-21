# Agentix project map

Start each session with the preserved workflow, [context](PROJECT_CONTEXT.md), [state](STATE.json), [handoff](HANDOFF.md) and actual Git status. Phase 2.3, Phase 2.4 and Phase 2.5 changes are uncommitted above baseline `bd37e2a828e6b43b0f82214fce4bdfadaf468897`; no staging, commit or push was authorized.

- Structure: [architecture](ARCHITECTURE.mmd), [file map](FILE_MAP.json), [decisions](DECISIONS.md).
- Lifecycle: [session](flows/session-lifecycle.mmd), [context recovery](flows/context-recovery.mmd).
- Knowledge: [ingestion](flows/knowledge-ingestion.mmd), [sources](flows/source-verification.mmd), [catalog](flows/catalog-generation.mmd).
- Retrieval: [loading](flows/knowledge-retrieval.mmd), [search](flows/search-engine.mmd), [Phase 2.4 evaluation](../docs/evaluation/phase-2.4-retrieval.md).
- Numerical checks: [foundation](flows/foundation-validation.mmd), [ML/DL](flows/ml-dl-validation.mmd), [Specialized AI](flows/specialized-ai-validation.mmd).
- Coverage: [generated tracker](../skills/agentix-knowledge/COVERAGE.md), [ML/DL guide](../docs/guides/machine-learning-deep-learning.md), [Specialized AI guide](../docs/guides/specialized-ai.md).
- Completion evidence: [Phase 2.5 report](../docs/phase-2.5-report.md).

Current scope: 89 verified entries, zero drafts; 83 authored numerical examples on CPU and 21 PyTorch examples also on CUDA. Matcher unchanged; maps manually maintained. Next milestone: Phase 2.6 Data Engineering, Databases, Big Data, Distributed Systems and Cloud Computing.
