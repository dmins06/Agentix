# Project map contract

## Files and reading order

Start at `INDEX.md`, which routes to `PROJECT_CONTEXT.md`, `STATE.json`, `HANDOFF.md` and relevant flows. `ARCHITECTURE.mmd` describes module relationships. `FILE_MAP.json` narrows source selection. `DECISIONS.md` records consequential decisions and rationale. `flows/` contains task-specific Mermaid flows. Load only relevant entries.

Paths in `FILE_MAP.json` are relative to the target repository root, use `/`, and must resolve inside that root. List real files, not nonexistent future paths. Empty template arrays are intentional; populated maps are navigation indexes and need not enumerate every file. `.gitkeep` files are not features.

## FILE_MAP.json, schema_version 1

- `schema_version`: integer `1`.
- `project`: project name, or `null` in an uninitialized template.
- `modules`: list of objects containing unique `id`, `summary`, `paths` (file paths) and `depends_on` (other module IDs). Dependencies express maintenance/navigation relationships, not necessarily runtime imports. Self-dependencies and unknown IDs are invalid.
- `flows`: list of objects containing unique `id`, `path` (existing `.mmd` file), and `modules` (known module IDs).

## STATE.json, schema_version 1

- `schema_version`: integer `1`.
- `project`: project name or `null` in a template.
- `phase`: descriptive phase name; templates use `uninitialized`.
- `updated_at`: `YYYY-MM-DD` or `null` in a template.
- `git_baseline`: full existing Git commit hash, or `null` when none has been reviewed. Never use a fabricated hash or the hash of a commit not yet created.
- `freshness`: `unverified` or `manually-reviewed`. Manual review is scoped evidence, not automatic freshness.
- `review_scope`: text describing sources reviewed and any limits.
- `implemented`: list of delivered capabilities, not promises.
- `planned`: list of undelivered capabilities.
- `validation`: object with `status` (`not-run`, `passed`, or `failed`), `commands` (list of commands actually run), and `limitations` (list of checks not covered). Templates use `not-run` with empty commands.

Agentix initially records a null baseline and unverified freshness because its branch has no commits. A manual review can still be recorded in `review_scope`; a later session must inspect changes before trusting the map. Validation status applies only to the listed commands and reviewed snapshot.

## Diagrams and handoff

Use Mermaid `flowchart TD` with explicit node declarations and meaningful edges. Distinguish planned processes in labels or adjacent documentation. Do not depict missing engines as operational. The handoff records completed scope, next actions, relevant files, blockers, known limitations and executed validation.

Template diagrams describe the manual map workflow, not a fictional target application's architecture. Replace the architecture template after inspecting the target project; add only real feature flows. Update maps at session start, feature checkpoints and pre-commit review through the orchestrator.
