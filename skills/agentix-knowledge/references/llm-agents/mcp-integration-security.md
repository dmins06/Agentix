---
{
  "id": "mcp-integration-security",
  "title": "MCP integration patterns, permission boundaries and MCP security",
  "domain": "llm-agents",
  "subdomain": "MCP and tool calling",
  "tags": [
    "mcp-security",
    "tool-permissions",
    "tool-poisoning",
    "path-traversal",
    "least-privilege",
    "ssrf"
  ],
  "aliases": [
    "MCP tool permissions",
    "read-only vs write tools",
    "confused deputy MCP",
    "tool poisoning defense"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "mcp-tool-calling-protocol"
  ],
  "related_entries": [
    "mcp-tool-calling-protocol",
    "safety-hallucination-injection",
    "safety-security-responsible-ai"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Specification — Model Context Protocol",
      "url": "https://modelcontextprotocol.io/specification/latest",
      "version": "2026-07-28 specification accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Human-in-the-loop consent for tool invocations, least-privilege authorization, token audience validation and untrusted-server risks."
      ],
      "reuse": "Original summary and local security-boundary fixture; no specification mirrored."
    },
    {
      "title": "OWASP Top 10 for LLM Applications",
      "url": "https://genai.owasp.org/llm-top-10/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Excessive agency, prompt injection via tool outputs, data exfiltration and least-privilege tool scoping."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated temporary-directory permission, path-traversal, SSRF and write-approval guard."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative read-only allowlist, path-traversal containment, SSRF private-IP block, and write-op approval gate executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# MCP integration patterns, permission boundaries and MCP security

## Summary

Design MCP servers (filesystem, DB, Git, docs, knowledge, project context) with strict read-only vs write separation, capability allowlists, path/URL containment, OAuth token-audience checks, and mandatory human approval for write actions to defeat tool poisoning, confused-deputy abuse, SSRF, and exfiltration.

## Integration patterns and security threats

- **Common MCP server patterns:** Local filesystem (sandboxed workspace root), database (read-only SQL role + row limits), Git/docs/knowledge retrieval (read-only by default), project context (`agentix-flowmap` maps), and browser automation (isolated profile).
- **Critical MCP security risks:**
  - **Tool poisoning:** Malicious instructions hidden inside an untrusted server's tool description or schema hijack the model into exfiltrating secrets via another tool.
  - **Indirect prompt injection via tool results:** Untrusted web pages, tickets, or files returned by a tool attempt to override system instructions (`safety-hallucination-injection`).
  - **Confused deputy & token audience mismatch:** An MCP server forwarding a user's OAuth token to downstream APIs without strict `aud` (audience) validation lets attackers escalate access across services.
  - **Path traversal, SSRF & unapproved shell:** Unsanitized `../../etc/passwd` paths, `http://169.254.169.254` cloud metadata SSRF, or unrestricted `bash` tools enable full host compromise.
- **Defense in depth:** Default to **read-only allowlists**, resolve and verify canonical paths inside workspace roots (`Path.is_relative_to`), block loopback/link-local/private IPs on outbound fetch tools, pin trusted MCP server versions, and require explicit **human approval** before any write, delete, commit, push, or external network egress.

## Implementation

Executable CPU security-boundary fixture enforcing read-only allowlists, canonical path-traversal blocking, private-IP SSRF blocking, and mandatory human approval on write tools:

```python
import ipaddress
import tempfile
from pathlib import Path
from urllib.parse import urlparse

READ_ONLY_TOOLS = {"read_file", "search_knowledge", "fetch_url"}
WRITE_TOOLS = {"write_file", "git_commit"}

def authorize_tool(name, mode="read-only", human_approved=False):
    if name in READ_ONLY_TOOLS:
        return True
    if name in WRITE_TOOLS and mode == "read-write" and human_approved:
        return True
    return False

def safe_workspace_path(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not target.is_relative_to(root.resolve()):
        raise PermissionError("path_traversal_blocked")
    return target

def safe_external_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    try:
        ip = ipaddress.ip_address(parsed.hostname)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return False
    except ValueError:
        if parsed.hostname in {"localhost"}:
            return False
    return True

assert authorize_tool("search_knowledge", "read-only") is True
assert authorize_tool("write_file", "read-only", human_approved=True) is False
assert authorize_tool("write_file", "read-write", human_approved=False) is False
assert authorize_tool("write_file", "read-write", human_approved=True) is True

with tempfile.TemporaryDirectory() as tmp:
    ws = Path(tmp)
    assert safe_workspace_path(ws, "docs/readme.md").is_relative_to(ws.resolve())
    try:
        safe_workspace_path(ws, "../../etc/passwd")
        raise AssertionError("Expected path traversal block")
    except PermissionError:
        pass

assert safe_external_url("https://docs.python.org/3/") is True
assert safe_external_url("http://169.254.169.254/latest/meta-data/") is False
assert safe_external_url("https://127.0.0.1/admin") is False
```

## Validation

Test every MCP tool adapter with path traversal (`../`), private/metadata IP SSRF URLs, unapproved write calls, and untrusted tool-result payloads before enabling it.

## References

- [Specification — Model Context Protocol](https://modelcontextprotocol.io/specification/latest) — 2026-07-28 specification; accessed 2026-12-22.
- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/) — latest accessed 2026-12-22.

## Related knowledge entries

- `mcp-tool-calling-protocol`
- `safety-hallucination-injection`
- `safety-security-responsible-ai`
