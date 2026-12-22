# Workflow Integration User Guide

Reference for the unified Phase 4 integration CLI (`python3 -m integration.cli`). Pure Python 3.10+ stdlib (tested on 3.13.15), read-only by default, zero network or GPU required.

## Common Commands

```bash
# Check FlowMap freshness, platform capabilities, and engine availability
python3 -m integration.cli status --format text

# Classify a task and route relevant verified knowledge (English or Vietnamese)
python3 -m integration.cli route --task "Optimize a SQL query with composite index" --format text

# Assemble bounded provenance-tagged context (explicit bytes or estimated tokens)
python3 -m integration.cli prepare --task "Fix knowledge retrieval regression" --file skills/agentix-knowledge/scripts/search.py --budget 4096 --unit bytes --format text
python3 -m integration.cli prepare --task "Train a CNN on GPU" --budget 1024 --unit tokens --format text

# Run explicit idempotent lifecycle checkpoints (dry-run by default)
python3 -m integration.cli checkpoint session-start --format text
python3 -m integration.cli checkpoint pre-review --format text
python3 -m integration.cli checkpoint pre-commit --format text
python3 -m integration.cli checkpoint session-end --dry-run --format text

# Inspect platform capability discovery
python3 -m integration.cli capabilities --platform antigravity --format text
python3 -m integration.cli capabilities --platform codex --format text

# Inspect or invoke the optional read-only MCP stdio prototype (9 allowlisted tools)
python3 -m integration.cli mcp-tools --format text
python3 -m integration.cli mcp-call --tool flowmap_status --args '{}' --format text

# Validate integration contracts, engines, and task manifest
python3 -m integration.cli validate --format text
```

## Budget Units & Approval Rules

- `--unit bytes` uses exact UTF-8 byte counts.
- `--unit tokens` uses `ceil(UTF-8 bytes / 4)` approximate estimation (unless a tokenizer is supplied programmatically) and never conflates bytes with tokens.
- Mutating operations (`--apply` on `sync` or `handoff`) return `status="approval-required"` unless explicitly approved. `pre-commit` never runs `git add`, `git commit`, or `git push`.

## Exit Codes

- `0`: success (including expected `no-results`, `stale`, or `approval-required` statuses in non-strict mode).
- `1`: validation failure, invalid arguments, unsafe path, or engine error.
- `2`: strict gate triggered (`--require-fresh` rejection or `--fail-on-stale`).

See [workflow-integration architecture](../architecture/workflow-integration.md) and [Antigravity integration guide](antigravity-integration.md).
