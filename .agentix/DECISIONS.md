# Technical decisions

## ADR-001 — Preserve the installed workflow

Date: 2026-12-20 · Status: accepted for Phase 1.

The request named workflow v1.0, but both inspected copies contain v1.2 and match byte for byte. Relocate the repository copy into `skills/diminn-workflow/` unchanged and leave the global installation untouched. Add integration outside the upstream file. This preserves existing behavior and makes provenance auditable. See the [import record](../docs/architecture/workflow-import.md).

## ADR-002 — Coordinate through explicit checkpoints

Date: 2026-12-20 · Status: accepted for Phase 1.

Antigravity background skill execution has not been established. Use the agent-driven [lifecycle contract](../docs/architecture/lifecycle.md) for session start, feature boundaries and pre-commit review. Installation alone does not automate coordination; runtime discovery remains to be verified.

## ADR-003 — Keep the foundation dependency-free

Date: 2026-12-20 · Status: accepted for Phase 1.

Use Markdown, Mermaid and JSON, with Python standard-library validation. Keep domain scripts and future engine tests empty until real implementations need them. An empty technical reference library is more accurate than invented knowledge entries. Search and synchronization remain roadmap items.

## ADR-004 — Separate static validity from freshness

Date: 2026-12-20 · Status: accepted for Phase 1.

The local branch is unborn. Use a null Git baseline and unverified freshness; record manual review scope independently. Static path and metadata checks do not establish map freshness. Future Git detection must include committed, staged, unstaged and untracked changes, renames and removals.

## ADR-005 — Scope templates and maps honestly

Date: 2026-12-20 · Status: accepted for Phase 1.

Reusable templates have null project identity and empty path lists until populated from a real target. Agentix's own file map contains real files and maintenance relationships. Template architecture shows map maintenance only and must be replaced for a new project. Source content remains authoritative.

## ADR-006 — Single-source knowledge metadata and exact version scope

Date: 2026-12-20 · Status: accepted for Phase 2.1–2.2.

Use JSON-compatible frontmatter parsed with the standard library, a declarative metadata schema, and Markdown sections. Generate catalog, index and coverage deterministically. Version filters match exact evidence labels; never infer compatibility. See [knowledge architecture](../docs/architecture/knowledge-library.md).

## ADR-007 — Bounded lexical retrieval and explicit trust

Date: 2026-12-20 · Status: accepted for Phase 2.1–2.2.

Rank catalog tokens deterministically and read only selected bodies. Cap rendered UTF-8 bytes, preserve complete records, label token estimates, and expose unmatched terms. Source verification and future promotion approval remain explicit review steps. The current brief authorizes six verified seeds; no automatic promotion is implemented.
