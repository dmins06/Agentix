---
{
  "id": "mcp-tool-calling-protocol",
  "title": "Tool calling and Model Context Protocol (MCP): JSON-RPC, capabilities and transports",
  "domain": "llm-agents",
  "subdomain": "MCP and tool calling",
  "tags": [
    "mcp",
    "tool-calling",
    "function-calling",
    "json-rpc",
    "json-schema",
    "streamable-http"
  ],
  "aliases": [
    "Model Context Protocol",
    "MCP Host Client Server",
    "stdio vs Streamable HTTP",
    "JSON Schema tool arguments"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "agent-foundations-patterns",
    "agent-reliability-controls"
  ],
  "related_entries": [
    "mcp-integration-security",
    "agent-foundations-patterns",
    "agent-reliability-controls"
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
        "Host-Client-Server architecture, JSON-RPC 2.0 messaging, initialize capability negotiation, Tools/Resources/Prompts primitives, stdio and Streamable HTTP transports."
      ],
      "reuse": "Original summary and local protocol simulation; no specification mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic JSON-RPC 2.0 MCP capability negotiation and schema-validated tool registry simulation (mcp SDK not installed)."
  ],
  "verification_notes": "Source verified 2026-12-22 (resolved to 2026-07-28 spec). Representative local MCP initialize handshake, JSON Schema argument validation, and structured tool-call dispatch simulation executed on CPU (not a live network MCP server).",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Tool calling and Model Context Protocol (MCP): JSON-RPC, capabilities and transports

## Summary

Expose external capabilities to LLMs via strict JSON Schema tool definitions and the **Model Context Protocol (MCP)**—a Host-Client-Server JSON-RPC 2.0 standard supporting capability negotiation, Tools, Resources, Prompts, and stdio or Streamable HTTP transports while keeping protocol requirements distinct from SDK helpers.

## Definition and architecture

- **Function / Tool Calling:** The model receives tool names, descriptions, and JSON Schema parameter contracts; it emits structured `{name, arguments}` calls (single or parallel); the runtime **validates arguments against the schema before executing**, enforces timeouts/permissions, and returns structured results or typed errors back to the model.
- **MCP Architecture (Host / Client / Server):**
  - **Host:** User-facing AI application (e.g., IDE, Antigravity) managing security policies, user consent, and LLM orchestration.
  - **Client:** Stateful 1:1 protocol connector inside the Host talking to one MCP Server.
  - **Server:** Focused capability provider exposing:
    - **Tools** (model-controlled executable actions),
    - **Resources** (application/URI-addressable read-only data like `file://` or `db://`),
    - **Prompts** (user-controlled reusable templates).
- **Lifecycle & Transports:** Communication uses **JSON-RPC 2.0** (`id`, `method`, `params`, `result`/`error`). Sessions begin with `initialize` capability negotiation (`protocolVersion`, client/server capabilities) followed by `notifications/initialized`. Standard transports are **stdio** (local subprocesses, zero network exposure) and **Streamable HTTP** (remote servers with OAuth/auth, superseding the deprecated legacy HTTP+SSE transport).

## Implementation

Executable CPU **protocol simulation** (MCP SDK not installed; local mock, not a live server) verifying JSON-RPC 2.0 `initialize` capability negotiation, JSON Schema argument validation, and invalid-argument rejection:

```python
class MockMCPServer:
    PROTOCOL = "2026-07-28"
    TOOLS = {
        "search_docs": {
            "required": ["query"],
            "types": {"query": str, "top_k": int},
        }
    }

    def handle(self, req):
        assert req.get("jsonrpc") == "2.0"
        method, params, rid = req["method"], req.get("params", {}), req.get("id")
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": self.PROTOCOL,
                "capabilities": {"tools": {"listChanged": False}, "resources": {}},
            }}
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if name not in self.TOOLS:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown_tool"}}
            schema = self.TOOLS[name]
            for req_key in schema["required"]:
                if req_key not in args:
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"missing:{req_key}"}}
            for k, v in args.items():
                if k not in schema["types"] or not isinstance(v, schema["types"][k]):
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"bad_arg:{k}"}}
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"hits:{args['query']}"}]}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown_method"}}

srv = MockMCPServer()
init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28"}})
assert init["result"]["protocolVersion"] == "2026-07-28"
ok = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_docs", "arguments": {"query": "LoRA", "top_k": 3}}})
assert ok["result"]["content"][0]["text"] == "hits:LoRA"
bad = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_docs", "arguments": {"query": "LoRA", "top_k": "three"}}})
assert bad["error"]["code"] == -32602
```

## Validation

Test JSON-RPC schema compliance, version mismatch handling, missing/wrong-typed arguments, and timeout propagation before connecting any MCP server to a host.

## References

- [Specification — Model Context Protocol](https://modelcontextprotocol.io/specification/latest) — 2026-07-28 specification; accessed 2026-12-22.

## Related knowledge entries

- `mcp-integration-security`
- `agent-foundations-patterns`
- `agent-reliability-controls`
