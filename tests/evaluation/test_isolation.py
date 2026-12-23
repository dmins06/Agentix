"""Unit and security tests for Phase 6 workspace isolation and contamination auditing."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.runner.isolation import (
    audit_transcript_isolation,
    compute_dir_fingerprint,
    prepare_trial_workspace,
)


class IsolationTests(unittest.TestCase):
    def test_workspace_excludes_hidden_tests_and_is_deterministic(self):
        spec = json.loads((ROOT / "evaluation/tasks/pilot/P01.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            m1 = prepare_trial_workspace(spec, "A", "trial-1", Path(tmp1), repo_root=ROOT)
            m2 = prepare_trial_workspace(spec, "A", "trial-2", Path(tmp2), repo_root=ROOT)
            self.assertTrue(m1["hidden_tests_absent"])
            self.assertEqual(m1["repo_fingerprint"], m2["repo_fingerprint"])
            ws1 = Path(m1["workspace_dir"])
            self.assertFalse((ws1 / "test_P01.py").exists())
            self.assertFalse((ws1 / "hidden_tests").exists())
            self.assertEqual(m1["repo_fingerprint"], compute_dir_fingerprint(ws1))

    def test_audit_flags_hidden_test_and_forbidden_skill_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            hidden = ROOT / "evaluation/tasks/hidden_tests"
            tpath = Path(tmp) / "transcript.jsonl"
            lines = [
                json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(ws / "app.py")}}]}),
                json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(hidden / "test_P01.py")}}]}),
                json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python3 /home/dmin/Agentix/skills/agentix-knowledge/scripts/search.py foo"}}]}),
                "{malformed json line",
            ]
            tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = audit_transcript_isolation(tpath, "A", ws, hidden_root=hidden)
            self.assertTrue(res["transcript_found"])
            self.assertTrue(res["contaminated"])
            self.assertGreaterEqual(len(res["violations"]), 2)

    def test_clean_config_a_transcript_passes_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            tpath = Path(tmp) / "clean.jsonl"
            tpath.write_text(
                json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "read_file", "args": {"Path": str(ws / "validator.py")}}]}) + "\n",
                encoding="utf-8",
            )
            res = audit_transcript_isolation(tpath, "A", ws, hidden_root=ROOT / "evaluation/tasks/hidden_tests")
            self.assertFalse(res["contaminated"])
            self.assertEqual(res["violations"], [])

    def test_trailing_backslash_local_path_not_flagged_and_p05_checkpoint_seeded(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            tpath = Path(tmp) / "esc.jsonl"
            tpath.write_text(
                json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_command", "args": {"CommandLine": f"cd {ws}\\ && echo ok"}}]}) + "\n",
                encoding="utf-8",
            )
            res = audit_transcript_isolation(tpath, "A", ws, hidden_root=ROOT / "evaluation/tasks/hidden_tests")
            self.assertFalse(res["contaminated"])
            self.assertEqual(res["external_access_warnings"], [])

        spec_p05 = json.loads((ROOT / "evaluation/tasks/pilot/P05.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            m = prepare_trial_workspace(spec_p05, "E", "p05-e-check", Path(tmp), repo_root=ROOT)
            ws_p05 = Path(m["workspace_dir"])
            cp_files = list((ws_p05 / ".agentix/memory/checkpoints").glob("cp-*.json"))
            self.assertEqual(len(cp_files), 1)
            from integration.recovery.recovery_engine import recovery_status, plan_recovery
            st = recovery_status(ws_p05)
            self.assertEqual(st["status"], "ready")
            pl = plan_recovery(ws_p05)
            self.assertIn(pl["status"], {"ready", "partial", "stale"})
            self.assertEqual(pl["recovery_source"], "checkpoint")


if __name__ == "__main__":
    unittest.main()
