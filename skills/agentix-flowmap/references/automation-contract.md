# FlowMap Automation Contract

Defines the Phase 3 automated engine interfaces, artifact ownership, freshness semantics, and safety boundaries alongside the existing [manual map contract](map-contract.md).

## 1. Artifact Ownership & Separation

| Artifact | Owner | Git Tracking | Overwritten by `sync --apply`? |
| --- | --- | --- | --- |
| `.agentix/INDEX.md`, `PROJECT_CONTEXT.md`, `ARCHITECTURE.mmd`, `FILE_MAP.json`, `STATE.json`, `DECISIONS.md`, `HANDOFF.md`, `flows/*.mmd` | Human-authored / Orchestrator | Tracked | **Never** |
| `.agentix/snapshots/current.json` | Machine-generated (`sync_flowmap.py`) | Tracked | Yes (explicit `--apply` only) |
| `.agentix/snapshots/.sync-in-progress.json` | Temporary recovery marker | Excluded when clean | Created & removed around multi-file apply |
| `.agentix/generated/SYMBOL_MAP.json` | Machine-generated | Tracked | Yes (explicit `--apply` only) |
| `.agentix/generated/DEPENDENCY_GRAPH.json` | Machine-generated | Tracked | Yes (explicit `--apply` only) |
| `.agentix/generated/OBSERVED_ARCHITECTURE.mmd` | Machine-generated | Tracked | Yes (explicit `--apply` only) |
| `.agentix/generated/GENERATED_HANDOFF.md` | Machine-generated | Tracked | Yes (explicit `--apply` only) |

## 2. Freshness Semantics

`check_freshness.py` is strictly read-only and evaluates three separate signals:

1. **Source freshness:** `source_snapshot_id` (deterministic SHA-256 over sorted eligible non-generated `(path, size, sha256, file_type)` entries). A dirty working tree is still `fresh` if it matches the recorded snapshot; an unchanged `HEAD` with edited file contents is `stale`.
2. **Generated-map integrity:** SHA-256 and byte length of every recorded `.agentix/generated/*` artifact. Mismatch or missing file with matching source yields `partially-stale`.
3. **Project-state freshness:** Read-only alignment check against `.agentix/STATE.json`.

Allowed statuses: `fresh`, `stale`, `partially-stale`, `missing-map`, `incompatible-map`, `unknown`.

## 3. Synchronization Modes & Exit Codes

Default mode is **read-only / dry-run**. Writing generated artifacts requires explicit `--apply` and is restricted strictly to `.agentix/snapshots/` and `.agentix/generated/`.

- Exit code `0`: command succeeded (including expected `stale` or `drift-detected` reports unless strict flag is passed).
- Exit code `1`: invalid arguments, unsafe paths, schema/JSON errors, concurrent-modification abort, or validation failure.
- Exit code `2`: optional `--fail-on-stale` or `--fail-on-drift` gate triggered.

## 4. Safety & Consistency Boundaries

- Pure Python 3.13 standard library + Git CLI (`shell=False`, NUL-delimited parsing, bounded timeouts).
- Individual file replacement uses same-directory temporary file + `os.fsync` + `os.replace`. This is **not** a single kernel multi-file transaction; `.agentix/snapshots/.sync-in-progress.json` detects interrupted runs and triggers a clean full rebuild.
- Concurrent source edits detected before finalizing abort or retry within `max_sync_retries`.
- No code execution of analyzed files; no secrets copied into generated maps.
