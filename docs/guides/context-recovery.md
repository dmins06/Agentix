# Context Recovery User Guide

Reference for Phase 5 memory, recovery, and handoff commands integrated into `python3 -m integration.cli`. All commands are read-only / dry-run by default; zero database, network, or GPU dependencies.

## Common Commands

```bash
# Inspect session memory store and validation state
python3 -m integration.cli memory status --format text
python3 -m integration.cli memory inspect --format text
python3 -m integration.cli memory prune --keep-last 5 --dry-run --format text

# Check checkpoint/recovery readiness, conflicts, and chain integrity
python3 -m integration.cli recovery status --format text
python3 -m integration.cli recovery conflicts --format text
python3 -m integration.cli recovery validate --format text

# Generate a bounded, evidence-backed resume plan (never auto-executes tasks)
python3 -m integration.cli recovery plan --budget 8192 --unit bytes --format text
python3 -m integration.cli recovery plan --budget 2048 --unit tokens --format text

# Preview, export, or validate import of a portable cross-agent handoff package
python3 -m integration.cli handoff preview --format text
python3 -m integration.cli handoff export --dry-run --format text
python3 -m integration.cli handoff import --file path/to/handoff.json --dry-run --format text
```

## Safety & Approval Rules

- **No blind replay:** Completed actions with evidence are never replayed; uncertain consequential actions (`file-write`, `git-mutation`, `db-write`, `deployment`, `package-install`, `external-request`) require explicit verification and confirmation (`approval-required`).
- **No silent truncation:** If mandatory fields (objective, constraints, security, approvals, active/incomplete tasks, failed tests, blockers, decisions, snapshot ID, provenance, next action) exceed the budget, `recovery plan` returns `insufficient-budget`.
- **Integrity vs. authenticity:** SHA-256 checksums detect accidental corruption or tampering, **not** trusted authorship. Imported approvals are never accepted as fresh authorization.

See [context recovery architecture](../architecture/context-recovery.md) and [session handoff guide](session-handoff.md).
