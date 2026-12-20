---
name: agentix-flowmap
description: Recover project context and manually maintain architecture diagrams, file relationships, decisions, and handoffs at Agentix session and feature checkpoints.
---

# Agentix FlowMap

Own the target project's `.agentix/` map. The core workflow owns development; knowledge owns reusable technical references. Read the [map contract](references/map-contract.md) when initializing or changing metadata.

1. At session start, read `.agentix/INDEX.md`, then the relevant context, state, handoff and feature flow. Select files through the map before opening broad source trees.
2. Compare the recorded Git baseline with committed, staged, unstaged and untracked changes. A missing baseline or unborn repository means freshness is unverified. Inspect relevant sources before trusting their mapping; never claim automatic synchronization.
3. If no map exists, inspect the project, copy and adapt the [templates](templates/INDEX.md), and replace empty metadata with observed facts. Preserve existing maps. Include only real project-relative paths; do not invent modules, completed features or commit hashes.
4. At feature checkpoints, inspect affected sources and update corresponding diagrams and file relationships. Capture consequential decisions with rationale and status. Source code remains authoritative when map and implementation disagree.
5. Before commit, check mapped paths, diagram relationships and JSON; update implemented/planned state and a handoff with concrete next tasks, evidence and limitations. Do this explicitly under the core workflow; no independent background execution is available.

Phase 1 provides instructions and templates. Git-based change detection, automatic diagram generation and incremental synchronization scripts are planned. A static scaffold check is not proof of freshness.
