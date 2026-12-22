# Agentix self-application assessment and evolution proposals

This document applies Phase 2.7 (Context Engineering, Retrieval, MCP, Agent Reliability, and AI Safety) to critically evaluate Agentix's current architecture without modifying the stable production system in this phase.

## 1. Current architecture assessment

- **Core workflow (`diminn-workflow` v1.2):** Strong explicit lifecycle, validation checkpoints, atomic commits, and human approval gates. Main gap: manual coordination depends on the agent remembering to invoke checkpoints.
- **Knowledge engine (`agentix-knowledge`):** 145 verified entries, zero runtime dependencies, deterministic catalog/index/coverage, topical-evidence lexical matcher, exact version filters, progressive loading (`metadata → summary → section → full`), and byte-bounded output. Main gaps: lexical-only matching misses paraphrases and Vietnamese/English cross-lingual queries; latency grows linearly with catalog size (~87–105 ms at 145 entries); token counts use `ceil(bytes / 4)` approximation.
- **Project map (`agentix-flowmap`):** Compact context recovery (`INDEX`, `STATE`, `HANDOFF`, `FILE_MAP`) avoids scanning 150+ files. Main gaps: manual checkpoint synchronization and unverified freshness unless the agent runs `git status` / `git rev-parse HEAD`.

## 2. Evaluated evolution proposals

| Proposal | Classification | Problem Solved | Expected Benefit | Runtime Deps | Security / Cost / Maintenance | Target Phase |
| --- | --- | --- | --- | --- | --- | --- |
| **Automated FlowMap Git freshness & sync** | **Adopt** | Manual map drift & stale `STATE.json` | Verifiable map freshness at session start via `git status`/`rev-parse` | None (stdlib + Git) | Low risk; read-only check by default; zero extra tokens | Phase 3 |
| **Dynamic context budget allocator** | **Adopt** | Ad-hoc context truncation & Lost-in-the-Middle | Explicit reservation for output/constraints + deduplication | None (stdlib) | Low complexity; improves signal density without new services | Phase 4 |
| **Agent evaluation harness (golden + held-out + pass^k)** | **Adopt** | No controlled agent-with-vs-without-Agentix proof | Real measured correctness, latency & token-savings evidence | Optional test runner | Zero prod overhead; prevents unverified efficiency claims | Phase 6 |
| **MCP read-only knowledge/FlowMap server (stdio)** | **Prototype** | CLI subprocess friction across MCP-native hosts | Standardized `tools/resources` access with capability allowlists | `mcp` Python SDK | Strict read-only allowlist, path containment & untrusted-data tagging | Phase 5 |
| **Hybrid lexical + BM25/RRF retrieval** | **Prototype** | Paraphrase recall gaps & length bias in lexical search | Better recall on long natural-language queries with zero ML deps | None (stdlib BM25) | Must pass all existing regression & unsupported-FPR gates first | Phase 4 |
| **Context compression (structured tool/transcript compaction)** | **Prototype** | Verbose tool logs polluting active context | Higher retention of constraints/decisions in smaller byte budgets | None (stdlib) | Risk of dropping subtle constraints if abstractive; enforce schema | Phase 4 |
| **Local dense semantic search / embeddings** | **Defer** | Cross-lingual (Vietnamese) & synonym queries | Higher semantic recall when lexical tokens do not overlap | Local embedding model + RAM/VRAM | High version-migration & dependency cost; unnecessary at 145 entries | Phase 5+ |
| **Knowledge cross-encoder reranking** | **Defer** | Top-3 precision dilution as catalog exceeds 500+ entries | Higher Precision@3 on ambiguous queries | Neural reranker | Latency/VRAM overhead unjustified at 145 entries | Phase 5+ |
| **Structured persistent agent memory** | **Defer** | Cross-session preference & episodic recall | Faster multi-session continuity beyond `HANDOFF.md` | Local SQLite/JSON | High memory-poisoning & privacy risk; needs strict trust gates | Phase 5+ |
| **Mandatory vector database / autonomous background multi-agent swarm** | **Reject** | Over-engineered for a 145-entry local repo framework | Marginal benefit vs severe operational/security/token overhead | External DB / LLM APIs | Violates KISS/YAGNI, zero-dependency core, and human-approval policy | Rejected |

## 3. Acceptance criteria before any production adoption

No `Prototype` proposal may replace stable Agentix components until: (1) all existing CPU/CUDA regressions pass, (2) held-out precision/recall and unsupported-query FPR improve measurably without latency regressions, (3) security boundaries (read-only defaults, path containment, secret redaction) are test-verified, and (4) explicit human approval is granted.
