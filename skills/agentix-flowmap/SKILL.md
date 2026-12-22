---
name: agentix-flowmap
description: Recover project context, check Git freshness, analyze AST dependencies and change impact, and maintain living Agentix project maps.
---

# Agentix FlowMap

Own the target project's `.agentix/` map and Phase 3 local automation engine. The core workflow owns development; `agentix-knowledge` owns reusable technical references. Read the [map contract](references/map-contract.md), [automation contract](references/automation-contract.md), and [static analysis limitations](references/static-analysis-limitations.md) before changing metadata or relying on static inference.

## Automated CLI checkpoints (read-only by default)

Run via `python3 skills/agentix-flowmap/scripts/flowmap.py`:

1. **Session start:** `status` (check `fresh`, `stale`, `partially-stale`, `missing-map`, `incompatible-map`, or `unknown`), then `context --task "..." --budget 4096` for bounded provenance-tagged context. Do not read broad source trees when the map suffices.
2. **During development:** `changes` (NUL-delimited Git + fingerprint diff), `symbols --file <path>` (Python AST / lexical adapters), `dependencies --file <path>`, and `impact` (evidence-backed affected modules and advisory candidate tests).
3. **Before review:** `sync --dry-run` and `drift` to review proposed generated updates and human-vs-observed architecture drift without overwriting human-authored maps.
4. **Approved synchronization:** `sync --apply` (or `sync --full --apply`) and `handoff --apply` write strictly inside `.agentix/snapshots/` and `.agentix/generated/` using temp-file replacement and a recovery marker. Human-authored `.agentix/{INDEX,PROJECT_CONTEXT,ARCHITECTURE,FILE_MAP,STATE,DECISIONS,HANDOFF}` are never overwritten.
5. **Integrity validation:** `validate` verifies snapshot schema, artifact SHA-256 digests, Mermaid `flowchart TD` headers, and absence of `file:///` links.

Pure Python 3.13 standard library plus Git CLI (`shell=False`, bounded timeouts). No database, GPU, LLM API, daemon, or automatic Git hook is used. Static analysis never executes repository code and cannot capture dynamic imports, reflection, or full runtime behavior. Source files remain authoritative when map and code disagree.
