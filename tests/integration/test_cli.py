"""End-to-end CLI tests for python3 -m integration.cli."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "integration.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class IntegrationCLITests(unittest.TestCase):
    def test_status_validate_and_capabilities(self):
        r_status = _run("status")
        self.assertEqual(r_status.returncode, 0, r_status.stderr)
        d = json.loads(r_status.stdout)
        self.assertIn(d["status"], {"ok", "stale", "partial"})

        r_val = _run("validate")
        self.assertEqual(r_val.returncode, 0, r_val.stdout + r_val.stderr)
        self.assertEqual(json.loads(r_val.stdout)["status"], "passed")

        r_cap = _run("capabilities", "--platform", "antigravity")
        self.assertEqual(r_cap.returncode, 0)
        self.assertEqual(json.loads(r_cap.stdout)["capabilities"]["local_command_exec"]["status"], "supported")

        r_codex = _run("capabilities", "--platform", "codex")
        self.assertEqual(r_codex.returncode, 0)
        self.assertEqual(json.loads(r_codex.stdout)["capabilities"]["skill_loading"]["status"], "unverified")

    def test_route_prepare_and_checkpoints(self):
        r_route = _run("route", "--task", "Optimize a SQL query with composite index")
        self.assertEqual(r_route.returncode, 0)
        rt = json.loads(r_route.stdout)
        self.assertTrue(rt["should_retrieve"])
        self.assertIn("sql", rt["classification"]["categories"])

        r_skip = _run("route", "--task", "fix typo in README")
        self.assertEqual(r_skip.returncode, 0)
        self.assertFalse(json.loads(r_skip.stdout)["should_retrieve"])

        r_prep = _run("prepare", "--task", "Fix retrieval regression", "--file", "skills/agentix-knowledge/scripts/search.py", "--budget", "8192", "--unit", "bytes")
        self.assertEqual(r_prep.returncode, 0, r_prep.stderr)
        pr = json.loads(r_prep.stdout)
        self.assertEqual(pr["context_allocation"]["budget_unit"], "bytes")
        self.assertLessEqual(pr["context_allocation"]["used_bytes"], 8192)
        # QA H1 regression: FlowMap items preserve real source_ref and source_type
        self.assertTrue(any(it.get("source_ref") == "skills/agentix-knowledge/scripts/search.py" for it in pr["context_allocation"]["selected_items"]))

        r_cp = _run("checkpoint", "pre-commit")
        self.assertEqual(r_cp.returncode, 0)
        cp_data = json.loads(r_cp.stdout)
        self.assertIn(cp_data["status"], {"approval-required", "stale"})
        self.assertTrue(cp_data.get("approval_requirements"))

    def test_mcp_tools_and_blocked_write_tool(self):
        r_tools = _run("mcp-tools")
        self.assertEqual(r_tools.returncode, 0)
        data = json.loads(r_tools.stdout)
        self.assertEqual(data["protocol_status"], "stdlib-stdio-prototype")
        self.assertEqual(data["count"], 9)

        r_ok = _run("mcp-call", "--tool", "flowmap_status", "--args", "{}")
        self.assertEqual(r_ok.returncode, 0)
        self.assertIn("result", json.loads(r_ok.stdout))

        r_bad = _run("mcp-call", "--tool", "shell_exec", "--args", '{"cmd":"id"}')
        self.assertEqual(r_bad.returncode, 1)
        self.assertIn("error", json.loads(r_bad.stdout))


if __name__ == "__main__":
    unittest.main()
