"""Regression tests for Phase 6.3 execution profiles, preflight bundle, and cache integrity."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from integration.activation import advise_activation, build_preflight_bundle
from integration.adapter import AgentixAdapter
from integration.contracts import INTEGRATION_VERSION, ApprovalPolicy
from integration.execution_profile import (
    VALID_PROFILES,
    evaluate_escalation,
    select_execution_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestExecutionProfile(unittest.TestCase):
    def test_integration_version_bumped(self) -> None:
        self.assertEqual(INTEGRATION_VERSION, "0.5.1")

    def test_fast_profile_small_single_file_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            res = select_execution_profile(root, "Fix typo in docstring", source_file_count=1)
            self.assertEqual(res["profile"], "FAST")
            self.assertTrue(res["mandatory_preserved"])
            self.assertIn("focused-test", res["workflow_stage_policy"]["mandatory_gates"])
            self.assertIn("review", res["workflow_stage_policy"]["mandatory_gates"])
            self.assertIn("no-auto-commit", res["workflow_stage_policy"]["mandatory_gates"])

    def test_standard_profile_specialized_small_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = select_execution_profile(
                root,
                "Fix SQLite upsert",
                source_file_count=4,
                specialized_hits=["sql"],
            )
            self.assertEqual(res["profile"], "STANDARD")
            self.assertIn("validation", res["workflow_stage_policy"]["mandatory_gates"])

    def test_deep_profile_security_or_large_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sec = select_execution_profile(root, "Fix auth token HMAC verification", source_file_count=2)
            self.assertEqual(sec["profile"], "DEEP")
            large = select_execution_profile(root, "Refactor module", source_file_count=31)
            self.assertEqual(large["profile"], "DEEP")

    def test_recovery_profile_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = select_execution_profile(
                root,
                "Fix auth token",
                source_file_count=30,
                has_checkpoint=True,
            )
            self.assertEqual(res["profile"], "RECOVERY")
            self.assertIn("checkpoint-validation", res["workflow_stage_policy"]["mandatory_gates"])
            self.assertIn("conflict-check", res["workflow_stage_policy"]["mandatory_gates"])

    def test_explicit_override_and_invalid_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in VALID_PROFILES:
                res = select_execution_profile(root, "Fix typo", explicit_profile=p, source_file_count=1)
                self.assertEqual(res["profile"], p)
                self.assertEqual(res["selection_mode"], "explicit-override")
            with self.assertRaises(ValueError):
                select_execution_profile(root, "Fix typo", explicit_profile="TURBO")

    def test_escalation_rules(self) -> None:
        e1 = evaluate_escalation("FAST", files_touched=["a.py", "b.py", "c.py"])
        self.assertTrue(e1["escalated"])
        self.assertEqual(e1["to_profile"], "STANDARD")

        e2 = evaluate_escalation("FAST", security_signal=True)
        self.assertTrue(e2["escalated"])
        self.assertEqual(e2["to_profile"], "DEEP")

        e3 = evaluate_escalation("STANDARD", dependency_fanout=5)
        self.assertTrue(e3["escalated"])
        self.assertEqual(e3["to_profile"], "DEEP")

        e4 = evaluate_escalation("DEEP", has_checkpoint=True)
        self.assertTrue(e4["escalated"])
        self.assertEqual(e4["to_profile"], "RECOVERY")

        e5 = evaluate_escalation("FAST", files_touched=["a.py"])
        self.assertFalse(e5["escalated"])
        self.assertEqual(e5["to_profile"], "FAST")

    def test_advise_enrichment_and_preflight_bundle_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            adv = advise_activation(root, "Fix typo in a.py")
            self.assertEqual(adv["execution_profile"], "FAST")
            self.assertFalse(adv["use_knowledge"])
            self.assertFalse(adv["use_flowmap"])
            self.assertFalse(adv["use_recovery"])

            bundle = build_preflight_bundle(root, "Fix typo in a.py", budget_bytes=1024, compact=True)
            self.assertEqual(bundle["execution_profile"], "FAST")
            self.assertLessEqual(bundle["bundle_bytes"], 1024)
            self.assertIn("mandatory_gates", bundle)

            tiny = build_preflight_bundle(root, "Fix typo in a.py", budget_bytes=300, compact=True)
            self.assertTrue(tiny["truncated"])
            self.assertIn("mandatory_gates", tiny["omitted_items"])

    def test_snapshot_aware_cache_and_duplicate_prevention(self) -> None:
        adapter = AgentixAdapter(REPO_ROOT)
        r1 = adapter.knowledge_search("CNN", domain="deep-learning", top_k=1, budget=2048, task_id="t1")
        r2 = adapter.knowledge_search("CNN", domain="deep-learning", top_k=1, budget=2048, task_id="t1")
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(r2["status"], "ok")
        self.assertEqual(adapter.stats["knowledge_calls"], 1)
        self.assertEqual(adapter.stats["duplicate_queries_prevented"], 1)

        # Different task_id creates a distinct cache identity.
        adapter.knowledge_search("CNN", domain="deep-learning", top_k=1, budget=2048, task_id="t2")
        self.assertEqual(adapter.stats["knowledge_calls"], 2)

        # Snapshot change invalidates cache automatically.
        changed = adapter.invalidate_if_snapshot_changed("snap-changed-999")
        self.assertTrue(changed)
        self.assertEqual(adapter.stats["cache_invalidations"], 1)

        # Different permission scope does not share cached entry.
        a2 = AgentixAdapter(REPO_ROOT, approval=ApprovalPolicy(allow_map_writes=True))
        self.assertNotEqual(adapter._permission_scope(), a2._permission_scope())

    def test_cli_advise_bundle_compact_and_override(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "integration.cli",
                "advise",
                "--root",
                str(REPO_ROOT),
                "--task",
                "Fix PPO numerical stability",
                "--profile",
                "DEEP",
                "--bundle",
                "--compact",
                "--budget",
                "2048",
                "--format",
                "json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["execution_profile"], "DEEP")
        self.assertLessEqual(payload["bundle_bytes"], 2048)
        self.assertTrue(payload["compact"])


if __name__ == "__main__":
    unittest.main()
