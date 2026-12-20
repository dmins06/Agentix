# Architecture overview

Agentix is a repository of cooperating agent skills, documentation and local Python tools. Phase 2.1–2.2 adds deterministic catalog generation, validation and selective knowledge search. There is no runtime service. The [architecture diagram](agentix.mmd) shows actual folders and their ownership.

The core workflow owns planning, implementation, testing, review, Git and documentation. Knowledge owns selective technical retrieval; it does not make project-state decisions. FlowMap owns project context, relationships, decisions and handoff; it does not replace source inspection or implement the development lifecycle.

The workflow import is unchanged. The [lifecycle contract](lifecycle.md) supplies integration instructions outside that preserved file. An agent follows these checkpoints explicitly; there is no scheduler or independent background skill execution.

Global or repository-installed skills contain reusable instructions. A target repository's `.agentix/` contains project-specific state. The knowledge library remains inside its skill, while FlowMap templates are copied and adapted into a target project's `.agentix/`. Template metadata is deliberately empty until inspected project facts are available.

Context is loaded progressively: index → relevant state and flow → mapped files → relevant knowledge. Missing or stale mappings trigger focused source inspection. Mapping entries are navigation aids, not guarantees of exhaustiveness or correctness.

Python standard-library tools validate the scaffold and knowledge entries, generate catalog/index/coverage, search local knowledge, and measure retrieval-only scenarios. See [knowledge architecture](knowledge-library.md). FlowMap automation remains planned. No vector database, embeddings, RAG service, runtime external API, paid dependency or orchestration framework is present.
