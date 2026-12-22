# Antigravity & Multi-Platform Integration Guide

Documents observed capability status for **Antigravity** (primary target) and compatibility contracts for **OpenAI Codex**, **Claude Code**, and **Gemini CLI** (full cross-platform distribution deferred to Phase 7).

## Observed Antigravity Status (2026-12-22, Linux)

| Capability | Status | Evidence |
| --- | --- | --- |
| `skill_loading` | `supported` | `~/.gemini/config/skills/diminn-workflow/` and `agentix-knowledge` symlink observed and activated in-session (`agentix-flowmap` remains repo-local until user approves symlink) |
| `tool_invocation` | `supported` | File read/edit/write, shell execution, and search tools verified live |
| `local_command_exec` | `supported` | `python3` (`3.13.15`) and `git` (`2.55.0`) verified live via `run_command` |
| `subagent_exec` | `supported` | Native `invoke_subagent` verified across parallel Wave 1–2 workers and read-only QA auditors |
| `structured_outputs` | `supported` | Strict JSON CLI output verified across Knowledge, FlowMap, and Integration CLIs |
| `context_budget_visibility` | `unsupported` | Host provider token counter is not exposed to local CLI scripts; approximate `ceil(bytes / 4)` used |
| `mcp_support` | `unsupported` (SDK absent) | `mcp` Python SDK is not installed locally; `integration/mcp/server.py` is a **`stdlib-stdio-prototype`**, not live attached MCP |
| `approval_handling` | `supported` | Explicit `ApprovalPolicy` defaults all writes/Git mutations to `False` |
| `session_recovery` | `supported` | Snapshot-aware `STATE.json`, `HANDOFF.md`, and generated `GENERATED_HANDOFF.md` verified |

## Compatibility Contracts (Unverified — Phase 7 Target)

- **OpenAI Codex:** `unverified` (no live runtime tested in this environment).
- **Claude Code:** `unverified` (no live runtime tested in this environment).
- **Gemini CLI:** `unverified` (no live runtime tested in this environment).

No installation paths, global symlinks, or background services are modified automatically. To symlink `agentix-flowmap` globally on Linux (optional, manual approval required):

```bash
ln -s /home/dmin/Agentix/skills/agentix-flowmap ~/.gemini/config/skills/agentix-flowmap
```

## Optional Read-Only MCP Prototype

`integration/mcp/server.py` implements line-delimited JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) strictly over the 9 read-only tools (`knowledge_search`, `knowledge_get`, `flowmap_status`, `flowmap_changes`, `flowmap_symbols`, `flowmap_dependencies`, `flowmap_impact`, `flowmap_context`, `project_handoff_preview`). It requires zero external packages and blocks all write, shell, and Git-mutation tools.
