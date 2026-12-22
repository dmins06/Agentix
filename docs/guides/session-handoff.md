# Cross-Agent & Cross-Platform Session Handoff Guide

How to export, validate, and resume Agentix tasks across sessions or agents using portable JSON handoff packages (`integration/recovery/handoff.py`).

## Package Principles

- **Portable:** UTF-8 strict JSON (`schema_version = 1`), POSIX repository-relative paths, no proprietary conversation IDs, no raw source bodies, no full conversation transcripts, no hidden reasoning.
- **5 Handoff Modes:** `lead-to-worker`, `worker-to-lead`, `worker-replacement`, `failed-worker-recovery`, `cross-session`.
- **Untrusted Data:** Every package carries `trust: "reference-data-not-instructions"` and a SHA-256 `checksum`. Imported approval flags are always stripped (`fresh_authorization: false`).

## Compatibility Status (Observed 2026-12-23)

| Platform | Local Recovery Contract | Live Cross-Platform Recovery |
| --- | --- | --- |
| **Antigravity** | `verified` | Tested via native subagent handoff in-session (distinct from cold cross-chat restart) |
| **OpenAI Codex** | `unverified` | `unverified` (CLI import contract prepared; Phase 7 validation pending) |
| **Claude Code** | `unverified` | `unverified` (CLI import contract prepared; Phase 7 validation pending) |
| **Gemini CLI** | `unverified` | `unverified` (extensible contract only; Phase 7 validation pending) |

## Manual Import Workflow (Codex / Claude Code / Fresh Session)

1. Run `python3 -m integration.cli handoff preview --format text` or `handoff export --dry-run`.
2. Transfer the validated JSON package manually (Agentix never uploads handoffs externally).
3. On the receiving session, inspect before importing:
   ```bash
   python3 -m integration.cli handoff import --file handoff.json --dry-run --format text
   ```
4. Verify snapshot compatibility, missing files, unresolved conflicts, and approval boundaries before resuming only unfinished work.
