"""Regression tests for Phase 6.2 A06 isolation fixes (L1, L2, L3)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.runner.isolation import audit_transcript_isolation, prepare_trial_workspace

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestIsolationPhase63Fixes(unittest.TestCase):
    def test_l2_no_stray_checkpoint_file_and_l3_clean_file_refs(self) -> None:
        task_spec = json.loads((REPO_ROOT / "evaluation/tasks/development/D03.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            res = prepare_trial_workspace(task_spec, "E", "D03__E__test", Path(tmp), repo_root=REPO_ROOT)
            ws = Path(res["workspace_dir"])
            # L2: no stray file literally named checkpoint_file
            self.assertFalse((ws / "checkpoint_file").exists())
            # L3: seeded checkpoint file_refs contains only path-like entries, zero prose
            cp_dir = ws / ".agentix" / "memory" / "checkpoints"
            cp_files = [p for p in cp_dir.glob("*.json") if not p.name.startswith(".")]
            self.assertEqual(len(cp_files), 1)
            cp = json.loads(cp_files[0].read_text(encoding="utf-8"))
            self.assertTrue(cp["file_refs"])
            for ref in cp["file_refs"]:
                self.assertNotIn(" ", ref, f"Prose leaked into file_refs: {ref!r}")
                self.assertTrue((ws / ref).is_file(), f"Non-existent file_ref: {ref!r}")

    def test_l1_flags_unscoped_git_command_without_abs_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            tp = Path(tmp) / "transcript.jsonl"
            lines = [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": "git status && git log -n 3"}},
                        {"name": "run_command", "args": {"CommandLine": f"git -C {ws} status"}},
                    ],
                }
            ]
            tp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
            audit = audit_transcript_isolation(
                tp,
                "C",
                ws,
                hidden_root=REPO_ROOT / "evaluation/tasks/hidden_tests",
            )
            unscoped = [w for w in audit["external_access_warnings"] if w.get("kind") == "unscoped-git-command"]
            self.assertEqual(len(unscoped), 1)
            self.assertIn("git status", unscoped[0]["command"])


if __name__ == "__main__":
    unittest.main()
