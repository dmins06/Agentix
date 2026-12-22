"""Security and contract tests for read-only MCP tool contracts and stdlib prototype."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from integration.contracts import TRUST_LABEL
from integration.mcp import (
    ALLOWED_TOOL_NAMES,
    PROTOCOL_STATUS,
    ReadOnlyMCPPrototype,
    ToolValidationError,
    classify_tool_name,
    is_forbidden_tool,
    list_tool_specs,
    validate_tool_call,
)


REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_NINE_TOOLS = (
    "flowmap_changes",
    "flowmap_context",
    "flowmap_dependencies",
    "flowmap_impact",
    "flowmap_status",
    "flowmap_symbols",
    "knowledge_get",
    "knowledge_search",
    "project_handoff_preview",
)


def _rpc_call(req_id: int, tool_name: str, arguments: dict | None = None) -> dict:
    return {
        "id": req_id,
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "arguments": {} if arguments is None else arguments,
            "name": tool_name,
        },
    }


class MCPToolContractTests(unittest.TestCase):
    def test_allowlist_has_exact_nine_read_only_tools(self) -> None:
        self.assertEqual(tuple(sorted(ALLOWED_TOOL_NAMES)), EXPECTED_NINE_TOOLS)
        self.assertEqual(len(ALLOWED_TOOL_NAMES), 9)
        specs = list_tool_specs()
        self.assertEqual([s["name"] for s in specs], list(EXPECTED_NINE_TOOLS))
        for spec in specs:
            self.assertTrue(spec["readOnly"])
            self.assertFalse(spec["inputSchema"]["additionalProperties"])
            self.assertFalse(is_forbidden_tool(spec["name"]))
            self.assertEqual(classify_tool_name(spec["name"])[0], "allowed")

    def test_forbidden_and_unknown_tools_blocked(self) -> None:
        forbidden = (
            "write_file",
            "delete_file",
            "edit_file",
            "run_shell",
            "exec_command",
            "bash",
            "git_commit",
            "git_push",
            "git_reset",
            "flowmap_sync_apply",
            "handoff_apply",
            "deploy",
            "pip_install",
            "npm_install",
            "fs_read_unrestricted",
            "http_fetch",
            "unknown_custom_tool",
        )
        for name in forbidden:
            with self.subTest(tool=name):
                status, _ = classify_tool_name(name)
                self.assertEqual(status, "blocked")
                with self.assertRaises(ToolValidationError) as ctx:
                    validate_tool_call(name, {})
                self.assertEqual(ctx.exception.status, "blocked")

    def test_invalid_arguments_rejected(self) -> None:
        cases = (
            ("knowledge_search", {}),  # missing required query
            ("knowledge_search", {"query": "transformer", "extra": 1}),  # unknown arg
            ("knowledge_search", {"query": "transformer", "budget": 100}),  # budget < 512
            ("knowledge_search", {"query": "transformer", "budget": 70000}),  # budget > 65536
            ("knowledge_search", {"query": "transformer", "top_k": 0}),  # top_k < 1
            ("knowledge_search", {"query": "transformer", "top_k": 21}),  # top_k > 20
            ("knowledge_search", {"query": "transformer", "top_k": True}),  # bool as int
            ("knowledge_search", {"query": "x" * 513}),  # maxLength exceeded
            ("knowledge_search", {"query": "transformer", "mode": "section"}),  # missing section
            ("flowmap_status", {"include_details": "yes"}),  # wrong type
            ("flowmap_context", {"task": "check", "budget": 256}),  # out-of-range budget
        )
        for name, args in cases:
            with self.subTest(tool=name, args=args):
                with self.assertRaises(ToolValidationError) as ctx:
                    validate_tool_call(name, args)
                self.assertEqual(ctx.exception.code, -32602)

    def test_path_traversal_rejected(self) -> None:
        bad_paths = (
            "../etc/passwd",
            "skills/../../etc/passwd",
            "/etc/passwd",
            "skills\\agentix-knowledge\\catalog.json",
            "a\x00b",
        )
        for path in bad_paths:
            with self.subTest(path=path):
                with self.assertRaises(ToolValidationError) as ctx:
                    validate_tool_call("flowmap_symbols", {"file": path})
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(ctx.exception.status, "blocked")

                with self.assertRaises(ToolValidationError) as ctx2:
                    validate_tool_call("knowledge_get", {"path": path})
                self.assertEqual(ctx2.exception.code, -32602)
                self.assertEqual(ctx2.exception.status, "blocked")


class MCPReadOnlyServerTests(unittest.TestCase):
    def test_forbidden_tool_call_returns_blocked_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ReadOnlyMCPPrototype(Path(tmp))
            resp = server.handle_request(_rpc_call(1, "flowmap_sync_apply", {}))
            self.assertIn("error", resp)
            self.assertEqual(resp["error"]["data"]["status"], "blocked")
            self.assertEqual(resp["error"]["data"]["protocol_status"], PROTOCOL_STATUS)

            resp2 = server.handle_request(_rpc_call(2, "run_shell", {"cmd": "ls"}))
            self.assertEqual(resp2["error"]["data"]["status"], "blocked")

            resp3 = server.handle_request(_rpc_call(3, "not_in_allowlist", {}))
            self.assertEqual(resp3["error"]["data"]["status"], "blocked")

    def test_invalid_arguments_return_minus_32602(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ReadOnlyMCPPrototype(Path(tmp))
            resp = server.handle_request(
                _rpc_call(1, "knowledge_search", {"query": "test", "unknown_arg": 1})
            )
            self.assertEqual(resp["error"]["code"], -32602)
            resp2 = server.handle_request(
                _rpc_call(2, "knowledge_search", {"query": "test", "budget": 100})
            )
            self.assertEqual(resp2["error"]["code"], -32602)

    def test_path_traversal_and_symlink_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside_dir = Path(tmp) / "outside"
            repo = Path(tmp) / "repo"
            outside_dir.mkdir()
            (repo / "skills" / "agentix-knowledge" / "references" / "demo").mkdir(parents=True)
            secret_file = outside_dir / "secret.md"
            secret_file.write_text("outside secret\n", encoding="utf-8")

            escape_link = repo / "escape.py"
            escape_link.symlink_to(secret_file)
            kb_escape = repo / "skills" / "agentix-knowledge" / "references" / "demo" / "link.md"
            kb_escape.symlink_to(secret_file)

            server = ReadOnlyMCPPrototype(repo)

            traversal_resp = server.handle_request(
                _rpc_call(1, "flowmap_symbols", {"file": "../outside/secret.md"})
            )
            self.assertEqual(traversal_resp["error"]["code"], -32602)
            self.assertEqual(traversal_resp["error"]["data"]["status"], "blocked")

            symlink_resp = server.handle_request(
                _rpc_call(2, "flowmap_symbols", {"file": "escape.py"})
            )
            self.assertEqual(symlink_resp["error"]["code"], -32602)
            self.assertEqual(symlink_resp["error"]["data"]["status"], "blocked")

            kb_symlink_resp = server.handle_request(
                _rpc_call(3, "knowledge_get", {"path": "skills/agentix-knowledge/references/demo/link.md"})
            )
            self.assertEqual(kb_symlink_resp["error"]["code"], -32602)
            self.assertEqual(kb_symlink_resp["error"]["data"]["status"], "blocked")

            outside_kb = server.handle_request(
                _rpc_call(4, "knowledge_get", {"path": "README.md"})
            )
            self.assertEqual(outside_kb["error"]["code"], -32602)
            self.assertEqual(outside_kb["error"]["data"]["status"], "blocked")

    def test_oversized_output_truncated_with_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ReadOnlyMCPPrototype(Path(tmp), max_output_bytes=512)
            big_payload = {"data": "A" * 4000, "status": "ok"}
            with mock.patch.object(server, "_tool_flowmap_status", return_value=big_payload):
                resp = server.handle_request(_rpc_call(1, "flowmap_status", {}))
        result = resp["result"]
        self.assertTrue(result["truncated"])
        self.assertEqual(result["trust"], TRUST_LABEL)
        self.assertEqual(result["protocol_status"], PROTOCOL_STATUS)
        structured = result["structuredContent"]
        self.assertTrue(structured["truncated"])
        self.assertEqual(structured["status"], "partial")
        self.assertGreater(structured["original_bytes"], 512)
        self.assertEqual(structured["max_output_bytes"], 512)
        self.assertLessEqual(len(result["content"][0]["text"].encode("utf-8")), 512)

    def test_secret_redaction_applied_to_output(self) -> None:
        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        fake_gh = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWx"
        fake_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        fake_api = "sk-" + "1234567890abcdefghijklmn"
        fake_pw = "password=" + "SuperSecretValue99"

        with tempfile.TemporaryDirectory() as tmp:
            server = ReadOnlyMCPPrototype(Path(tmp))
            leaky_payload = {
                "nested": [f"token={fake_gh}", f"auth={fake_bearer}"],
                "notes": f"aws={fake_aws} api={fake_api} {fake_pw}",
                "status": "ok",
            }
            with mock.patch.object(server, "_tool_flowmap_status", return_value=leaky_payload):
                resp = server.handle_request(_rpc_call(1, "flowmap_status", {}))
        text = resp["result"]["content"][0]["text"]
        for raw_secret in (fake_aws, fake_gh, "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", fake_api, "SuperSecretValue99"):
            self.assertNotIn(raw_secret, text)
        self.assertIn("[REDACTED_AWS_KEY]", text)
        self.assertIn("[REDACTED_GH_TOKEN]", text)
        self.assertIn("[REDACTED_TOKEN]", text)
        self.assertIn("[REDACTED_API_KEY]", text)
        self.assertIn("[REDACTED]", text)
        self.assertEqual(resp["result"]["trust"], TRUST_LABEL)

    def test_malformed_json_and_nan_return_minus_32700(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ReadOnlyMCPPrototype(Path(tmp))
            in_stream = io.StringIO(
                "{not valid json\n"
                '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"x":NaN}}\n'
                "\n"
            )
            out_stream = io.StringIO()
            server.serve_stdio(in_stream, out_stream)
        lines = [json.loads(line) for line in out_stream.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["error"]["code"], -32700)
        self.assertIsNone(lines[0]["id"])
        self.assertEqual(lines[1]["error"]["code"], -32700)

    def test_stdio_round_trip_real_repo_read_only(self) -> None:
        server = ReadOnlyMCPPrototype(REPO_ROOT)
        requests = [
            {"id": 1, "jsonrpc": "2.0", "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"id": 2, "jsonrpc": "2.0", "method": "tools/list"},
            _rpc_call(3, "flowmap_status", {}),
            _rpc_call(4, "knowledge_search", {"query": "transformer", "top_k": 2, "budget": 4096}),
            _rpc_call(5, "project_handoff_preview", {"budget": 4096, "task_focus": "readonly check"}),
        ]
        in_stream = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        out_stream = io.StringIO()
        server.serve_stdio(in_stream, out_stream)

        responses = [json.loads(line) for line in out_stream.getvalue().splitlines()]
        self.assertEqual(len(responses), 5)  # notification emits no response

        # 1. initialize
        init_res = responses[0]["result"]
        self.assertEqual(init_res["protocol_status"], "stdlib-stdio-prototype")
        self.assertFalse(init_res["serverInfo"]["sdkBacked"])
        self.assertTrue(init_res["serverInfo"]["readOnly"])

        # 2. tools/list
        tools = responses[1]["result"]["tools"]
        self.assertEqual(len(tools), 9)
        self.assertEqual([t["name"] for t in tools], list(EXPECTED_NINE_TOOLS))

        # 3. flowmap_status
        fm_res = responses[2]["result"]
        self.assertFalse(fm_res["isError"])
        self.assertEqual(fm_res["trust"], TRUST_LABEL)
        self.assertEqual(fm_res["protocol_status"], PROTOCOL_STATUS)
        self.assertIn("freshness_status", fm_res["structuredContent"])

        # 4. knowledge_search
        kb_res = responses[3]["result"]
        self.assertFalse(kb_res["isError"])
        self.assertEqual(kb_res["trust"], TRUST_LABEL)
        self.assertIn(kb_res["structuredContent"]["status"], {"ok", "no-results"})

        # 5. project_handoff_preview
        ho_res = responses[4]["result"]
        self.assertFalse(ho_res["isError"])
        self.assertTrue(ho_res["structuredContent"]["read_only_preview"])
        self.assertEqual(ho_res["trust"], TRUST_LABEL)

    def test_stdio_round_trip_temp_repo_all_flowmap_tools_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "app.py").write_text(
                "import helper\n\ndef run() -> int:\n    return helper.value()\n",
                encoding="utf-8",
            )
            (repo / "helper.py").write_text(
                "def value() -> int:\n    return 42\n",
                encoding="utf-8",
            )
            server = ReadOnlyMCPPrototype(repo)
            calls = [
                _rpc_call(1, "flowmap_status", {}),
                _rpc_call(2, "flowmap_changes", {"max_paths": 10}),
                _rpc_call(3, "flowmap_symbols", {"file": "app.py"}),
                _rpc_call(4, "flowmap_dependencies", {"file": "app.py", "direction": "both"}),
                _rpc_call(5, "flowmap_impact", {"file": "helper.py"}),
                _rpc_call(6, "flowmap_context", {"task": "inspect run", "files": ["app.py"], "budget": 4096}),
                _rpc_call(7, "knowledge_search", {"query": "python", "budget": 2048}),
                _rpc_call(8, "project_handoff_preview", {"budget": 4096}),
            ]
            in_stream = io.StringIO("\n".join(json.dumps(r) for r in calls) + "\n")
            out_stream = io.StringIO()
            server.serve_stdio(in_stream, out_stream)
            # Ensure no generated files were written in temp repo
            self.assertFalse((repo / ".agentix").exists())

        responses = [json.loads(line) for line in out_stream.getvalue().splitlines()]
        self.assertEqual(len(responses), 8)
        for resp in responses:
            with self.subTest(id=resp["id"]):
                self.assertIn("result", resp, f"unexpected error: {resp}")
                self.assertEqual(resp["result"]["trust"], TRUST_LABEL)
                self.assertEqual(resp["result"]["protocol_status"], PROTOCOL_STATUS)
        # Missing knowledge catalog handled cleanly
        self.assertEqual(responses[6]["result"]["structuredContent"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
