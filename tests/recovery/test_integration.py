"""End-to-end Phase 4 + Phase 5 lifecycle and CLI integration tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from integration.recovery.checkpoint_store import CheckpointStore
from integration.recovery.contracts import MemoryApprovalPolicy
from integration.recovery.recovery_engine import plan_recovery


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "integration.cli", *args], cwd=ROOT, capture_output=True, text=True, check=False)


class RecoveryIntegrationTests(unittest.TestCase):
    def test_cli_memory_recovery_and_handoff_commands(self):
        for cmd in (
            ("memory", "status"),
            ("memory", "inspect"),
            ("memory", "prune", "--keep-last", "5", "--dry-run"),
            ("recovery", "status"),
            ("recovery", "validate"),
            ("recovery", "conflicts"),
            ("recovery", "plan", "--budget", "8192", "--unit", "bytes"),
            ("handoff", "preview"),
            ("handoff", "export", "--dry-run"),
        ):
            with self.subTest(cmd=cmd):
                r = _run_cli(*cmd)
                self.assertEqual(r.returncode, 0, f"{cmd}: {r.stdout}\n{r.stderr}")
                self.assertIsInstance(json.loads(r.stdout), dict)

    def test_full_checkpoint_interrupt_recover_lifecycle_in_temp_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cs = CheckpointStore(root, project_id="demo")
            snap_id = "a" * 64
            saved = cs.save_checkpoint(
                {
                    "session_id": "sess-1",
                    "task_id": "task-1",
                    "workflow_stage": "implement",
                    "snapshot_id": snap_id,
                    "objective": "Implement retry backoff",
                    "completed_work": [{"action": "edit backoff.py", "kind": "file-write", "evidence": "saved diff"}],
                    "pending_work": ["add unit test for max retries"],
                    "constraints": ["Pure stdlib only", "Do not commit"],
                    "decisions": ["Use exponential backoff with jitter"],
                    "file_refs": ["src/backoff.py"],
                    "test_evidence": {"status": "not-executed", "passed": 0, "failed": 0, "skipped": 0},
                    "blockers": [],
                    "next_action": "Write retry cap test",
                },
                event="implementation-checkpoint",
                dry_run=False,
                approval=MemoryApprovalPolicy(allow_memory_writes=True),
            )
            self.assertEqual(saved["status"], "ready")

            # Recover cleanly on same snapshot
            plan = plan_recovery(
                root,
                project_id="demo",
                interruption_reason="context-exhausted",
                current_snapshot={"source_snapshot_id": snap_id, "file_fingerprints": {"src/backoff.py": {"path": "src/backoff.py", "sha256": "b" * 64, "size": 10}}},
                budget_amount=8192,
                budget_unit="bytes",
            )
            self.assertIn(plan["status"], {"ready", "partial"})
            self.assertTrue(plan["read_only"])
            self.assertFalse(plan["auto_executed"])
            # Completed action must NOT be replayed
            replay = plan["replay_safety"]
            self.assertEqual(len(replay["completed_with_evidence"]), 1)
            self.assertEqual(len(replay["incomplete_pending"]), 1)

            # CLI import dry-run against exported file (matching derived project_id)
            ho_path = root / "ho.json"
            ho_path.write_text(json.dumps(plan["handoff_preview"]), encoding="utf-8")
            r_imp = _run_cli("handoff", "import", "--root", str(root), "--project-id", "demo", "--file", str(ho_path), "--dry-run")
            self.assertEqual(r_imp.returncode, 0, r_imp.stderr)
            imp_payload = json.loads(r_imp.stdout)
            self.assertEqual(imp_payload["status"], "stale")
            self.assertTrue(imp_payload["validation"]["valid"])

            # Verify --format text summaries use real response keys (QA #7)
            for cmd, expected in (
                (("memory", "prune", "--root", str(root), "--keep-last", "5", "--dry-run", "--format", "text"), "preserved="),
                (("recovery", "plan", "--root", str(root), "--budget", "8192", "--format", "text"), "conflicts=0"),
                (("recovery", "conflicts", "--root", str(root), "--format", "text"), "conflicts=0"),
            ):
                r_txt = _run_cli(*cmd)
                self.assertEqual(r_txt.returncode, 0, r_txt.stderr)
                self.assertIn(expected, r_txt.stdout)

            # Verify mutually exclusive --dry-run and --apply (QA #9)
            r_bad = _run_cli("memory", "prune", "--dry-run", "--apply")
            self.assertNotEqual(r_bad.returncode, 0)

            # Verify CLI export/import uses derived project_id automatically (QA #3)
            r_exp = _run_cli("handoff", "export", "--root", str(root), "--dry-run")
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)
            exp_res = json.loads(r_exp.stdout)
            self.assertEqual(exp_res["status"], "ready")
            self.assertTrue(exp_res["validation"]["valid"])

            from integration.recovery.handoff import build_portable_handoff
            derived_pkg = build_portable_handoff(
                mode="cross-session",
                source_role="A00-lead",
                source_platform="antigravity",
                project_id=CheckpointStore(root).project_id,
                session_id="sess-cli",
                task_id="task-cli",
                objective="Test auto-derived project_id import",
                next_action="Verify roundtrip",
            )
            ho2 = root / "ho2.json"
            ho2.write_text(json.dumps(derived_pkg), encoding="utf-8")
            r_imp2 = _run_cli("handoff", "import", "--root", str(root), "--file", str(ho2), "--dry-run")
            self.assertEqual(r_imp2.returncode, 0, r_imp2.stderr)
            imp2 = json.loads(r_imp2.stdout)
            self.assertEqual(imp2["status"], "ready")
            self.assertTrue(imp2["validation"]["valid"])


if __name__ == "__main__":
    unittest.main()
