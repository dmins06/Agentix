# FlowMap Automation User Guide

Quick reference for the Agentix Phase 3 FlowMap CLI (`python3 skills/agentix-flowmap/scripts/flowmap.py`). All commands are read-only by default and require only Python 3.10+ (tested on 3.13.15) and Git.

## Common Commands

```bash
# Check freshness (returns exit code 2 with --fail-on-stale if not fresh)
python3 skills/agentix-flowmap/scripts/flowmap.py status --format text

# Inspect normalized Git + snapshot changes
python3 skills/agentix-flowmap/scripts/flowmap.py changes --format text

# Extract symbols for one file (Python AST or lexical adapter)
python3 skills/agentix-flowmap/scripts/flowmap.py symbols --file skills/agentix-flowmap/scripts/flowmap.py --format text

# Inspect forward/reverse dependencies or export bounded Mermaid
python3 skills/agentix-flowmap/scripts/flowmap.py dependencies --file skills/agentix-flowmap/scripts/flowmap.py --direction both --format text
python3 skills/agentix-flowmap/scripts/flowmap.py dependencies --mermaid --max-nodes 30

# Analyze change impact and advisory candidate tests
python3 skills/agentix-flowmap/scripts/flowmap.py impact --format text

# Preview vs apply synchronization (writes ONLY .agentix/snapshots/ and .agentix/generated/)
python3 skills/agentix-flowmap/scripts/flowmap.py sync --dry-run --format text
python3 skills/agentix-flowmap/scripts/flowmap.py sync --apply --format text
python3 skills/agentix-flowmap/scripts/flowmap.py sync --full --apply --format text

# Detect drift between human-authored maps and static evidence
python3 skills/agentix-flowmap/scripts/flowmap.py drift --format text

# Select bounded, provenance-tagged context for a task
python3 skills/agentix-flowmap/scripts/flowmap.py context --task "Fix retrieval regression" --file skills/agentix-knowledge/scripts/search.py --budget 4096 --format text

# Preview or write generated handoff (never overwrites .agentix/HANDOFF.md)
python3 skills/agentix-flowmap/scripts/flowmap.py handoff --dry-run --format text
python3 skills/agentix-flowmap/scripts/flowmap.py handoff --apply --format text

# Validate snapshot integrity, artifact SHA-256 hashes, Mermaid header, and links
python3 skills/agentix-flowmap/scripts/flowmap.py validate --format text
```

## Exit Codes

- `0`: success (including expected `stale` or `drift-detected` status without strict flags).
- `1`: validation failure, unsafe path, malformed JSON, or concurrent-modification abort.
- `2`: `--fail-on-stale` or `--fail-on-drift` strict gate triggered.

See [automation contract](../../skills/agentix-flowmap/references/automation-contract.md) and [static analysis limitations](../../skills/agentix-flowmap/references/static-analysis-limitations.md) for ownership, freshness, and dynamic-Python boundaries.
