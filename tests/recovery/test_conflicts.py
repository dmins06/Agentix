"""Unit tests for integration.recovery.conflict_detector."""

from __future__ import annotations

import json
import unittest

from integration.recovery.conflict_detector import detect_conflicts, reconcile_safe_conflicts
from integration.recovery.contracts import CONFLICT_CATEGORIES


class TestDetectConflictsAllCategories(unittest.TestCase):
    def test_detects_all_eleven_categories(self) -> None:
        report = detect_conflicts(
            task_states=[
                {"task_id": "T1", "state": "completed", "timestamp": "2026-01-01T00:00:00Z"},
                {"task_id": "T1", "state": "in-progress", "timestamp": "2026-01-02T00:00:00Z"},
            ],
            decisions=[
                {"decision_id": "d1", "topic": "storage", "choice": "json", "timestamp": "2026-01-01T00:00:00Z"},
                {"decision_id": "d2", "topic": "storage", "choice": "sqlite", "timestamp": "2026-01-02T00:00:00Z"},
            ],
            source_refs=[
                {"path": "src/a.py", "symbol": "run", "start_line": 1, "end_line": 10},
                {"path": "src/a.py", "symbol": "run", "start_line": 15, "end_line": 30},
            ],
            workflow_stages=[
                {"workflow_id": "w1", "stage": "implement"},
                {"workflow_id": "w1", "stage": "review"},
            ],
            test_results=[
                {"suite": "unit", "status": "passed", "passed": 5, "failed": 0, "errors": 0},
                {"suite": "unit", "status": "failed", "passed": 4, "failed": 1, "errors": 0},
            ],
            approvals=[
                {"scope": "memory_delete", "target": "store", "approved": False},
                {"scope": "memory_delete", "target": "store", "approved": True},
            ],
            project_ids=["proj-alpha", "proj-beta"],
            schema_versions=[
                {"component": "checkpoint", "version": 1},
                {"component": "checkpoint", "version": 2},
            ],
            records=[
                {
                    "record_id": "m1",
                    "category": "approved-constraint",
                    "key": "network",
                    "content": "no external network",
                    "freshness_state": "current",
                },
                {
                    "record_id": "m2",
                    "category": "approved-constraint",
                    "key": "network",
                    "content": "allow external network",
                    "freshness_state": "stale",
                },
            ],
            platform_capabilities=[
                {"capability": "git", "available": True},
                {"capability": "git", "available": False},
            ],
        )

        detected_cats = {c["category"] for c in report["conflicts"]}
        self.assertEqual(detected_cats, CONFLICT_CATEGORIES)
        self.assertEqual(set(report["categories_checked"]), CONFLICT_CATEGORIES)
        self.assertTrue(report["has_blocking_conflicts"])
        self.assertEqual(report["auto_reconciled_count"], 0)
        self.assertEqual(report["unresolved_count"], report["total_conflicts"])

        # Every unresolved conflict must preserve both conflicting records.
        for c in report["conflicts"]:
            self.assertEqual(c["resolution_status"], "unresolved")
            self.assertFalse(c["auto_reconcilable"])
            self.assertGreaterEqual(len(c["affected_records"]), 2)
            self.assertIn(c["severity"], {"error", "warning", "informational"})
            self.assertTrue(c["conflict_id"].startswith("cnf-"))
            self.assertTrue(c["suggested_next_action"])


class TestSafeReconciliation(unittest.TestCase):
    def test_exact_duplicate_auto_reconciled(self) -> None:
        report = detect_conflicts(
            records=[
                {
                    "record_id": "r1",
                    "category": "relevant-file",
                    "content": "src/app.py handles CLI",
                    "timestamp": "2026-01-01T00:00:00Z",
                },
                {
                    "record_id": "r1",
                    "category": "relevant-file",
                    "content": "src/app.py handles CLI",
                    "timestamp": "2026-01-02T00:00:00Z",
                },
            ]
        )
        self.assertEqual(report["total_conflicts"], 1)
        c = report["conflicts"][0]
        self.assertEqual(c["category"], "memory-record")
        self.assertEqual(c["reconciliation_rule"], "exact-duplicate")
        self.assertTrue(c["auto_reconcilable"])
        self.assertEqual(c["resolution_status"], "auto-reconciled")

        reconciled = reconcile_safe_conflicts(report)
        self.assertEqual(reconciled["summary"]["reconciled_count"], 1)
        self.assertEqual(reconciled["summary"]["deferred_count"], 0)

    def test_explicit_supersession_chain_reconciled_and_cycle_rejected(self) -> None:
        report_ok = detect_conflicts(
            decisions=[
                {"decision_id": "d1", "topic": "format", "choice": "yaml", "superseded_by": "d2"},
                {"decision_id": "d2", "topic": "format", "choice": "toml", "superseded_by": "d3"},
                {"decision_id": "d3", "topic": "format", "choice": "json"},
            ]
        )
        self.assertEqual(report_ok["total_conflicts"], 1)
        c = report_ok["conflicts"][0]
        self.assertEqual(c["reconciliation_rule"], "explicit-supersession")
        self.assertEqual(c["resolution_status"], "auto-reconciled")
        self.assertEqual(c["canonical_record"]["decision_id"], "d3")

        report_cycle = detect_conflicts(
            decisions=[
                {"decision_id": "d1", "topic": "format", "choice": "yaml", "superseded_by": "d2"},
                {"decision_id": "d2", "topic": "format", "choice": "json", "superseded_by": "d1"},
            ]
        )
        self.assertEqual(report_cycle["total_conflicts"], 1)
        cc = report_cycle["conflicts"][0]
        self.assertEqual(cc["resolution_status"], "unresolved")
        self.assertFalse(cc["auto_reconcilable"])
        self.assertEqual(cc["severity"], "error")
        self.assertEqual(len(cc["affected_records"]), 2)

    def test_confirmed_rename_reconciled(self) -> None:
        report = detect_conflicts(
            source_refs=[
                {"path": "src/old_name.py", "symbol": "main", "start_line": 1, "end_line": 20},
                {"path": "src/new_name.py", "symbol": "main", "start_line": 1, "end_line": 20},
            ],
            renamed_map={"src/old_name.py": "src/new_name.py"},
        )
        self.assertEqual(report["total_conflicts"], 1)
        c = report["conflicts"][0]
        self.assertEqual(c["category"], "source-ref")
        self.assertEqual(c["reconciliation_rule"], "confirmed-rename")
        self.assertEqual(c["resolution_status"], "auto-reconciled")
        self.assertEqual(c["canonical_record"]["path"], "src/new_name.py")

    def test_identical_state_reconciled(self) -> None:
        report = detect_conflicts(
            task_states=[
                {"task_id": "T2", "state": "completed", "provenance": "session-1"},
                {"task_id": "T2", "state": "completed", "provenance": "session-2"},
            ]
        )
        self.assertEqual(report["total_conflicts"], 1)
        c = report["conflicts"][0]
        self.assertEqual(c["reconciliation_rule"], "identical-state")
        self.assertTrue(c["auto_reconcilable"])

    def test_newest_timestamp_trap_avoided_and_both_preserved(self) -> None:
        report = detect_conflicts(
            decisions=[
                {
                    "decision_id": "d-old",
                    "topic": "auth",
                    "choice": "local-only",
                    "timestamp": "2020-01-01T00:00:00Z",
                },
                {
                    "decision_id": "d-new",
                    "topic": "auth",
                    "choice": "oauth-cloud",
                    "timestamp": "2099-12-31T23:59:59Z",
                },
            ],
            test_results=[
                {
                    "suite": "security",
                    "status": "failed",
                    "passed": 2,
                    "failed": 1,
                    "errors": 0,
                    "timestamp": "2020-01-01T00:00:00Z",
                },
                {
                    "suite": "security",
                    "status": "passed",
                    "passed": 3,
                    "failed": 0,
                    "errors": 0,
                    "timestamp": "2099-12-31T23:59:59Z",
                },
            ],
        )
        self.assertEqual(report["unresolved_count"], 2)
        self.assertEqual(report["auto_reconciled_count"], 0)
        for c in report["conflicts"]:
            self.assertEqual(c["resolution_status"], "unresolved")
            self.assertIsNone(c["canonical_record"])
            self.assertEqual(len(c["affected_records"]), 2)

    def test_invalid_contradictory_test_evidence_flagged(self) -> None:
        report = detect_conflicts(
            test_results=[
                {"suite": "smoke", "status": "passed", "passed": 5, "failed": 2, "errors": 0},
            ]
        )
        self.assertEqual(report["total_conflicts"], 1)
        c = report["conflicts"][0]
        self.assertEqual(c["category"], "test-evidence")
        self.assertEqual(c["resolution_status"], "unresolved")
        self.assertEqual(c["severity"], "error")
        self.assertIn("contradictory", c["evidence"]["reason"])

    def test_reconcile_safe_conflicts_blocks_forged_protected_categories(self) -> None:
        forged_report = {
            "conflicts": [
                {
                    "conflict_id": "cnf-fake1",
                    "category": "approval-state",
                    "affected_records": [{"approved": True}, {"approved": False}],
                    "severity": "error",
                    "resolution_status": "auto-reconciled",
                    "auto_reconcilable": True,
                    "reconciliation_rule": "explicit-supersession",
                    "canonical_record": {"approved": True},
                },
                {
                    "conflict_id": "cnf-fake2",
                    "category": "memory-record",
                    "affected_records": [
                        {"category": "approved-constraint", "content": "a"},
                        {"category": "approved-constraint", "content": "b"},
                    ],
                    "severity": "error",
                    "resolution_status": "auto-reconciled",
                    "auto_reconcilable": True,
                    "reconciliation_rule": "explicit-supersession",
                    "canonical_record": {"category": "approved-constraint", "content": "b"},
                },
            ]
        }
        res = reconcile_safe_conflicts(forged_report)
        self.assertEqual(res["summary"]["reconciled_count"], 0)
        self.assertEqual(res["summary"]["deferred_count"], 2)
        self.assertEqual(res["summary"]["blocking_count"], 2)
        for item in res["deferred_for_review"]:
            self.assertEqual(item["resolution_status"], "unresolved")
            self.assertFalse(item["auto_reconcilable"])
            self.assertIsNone(item["canonical_record"])

    def test_determinism_and_secret_redaction(self) -> None:
        items = [
            {"decision_id": "d1", "topic": "k", "choice": "api_key=supersecretvalue12345"},
            {"decision_id": "d2", "topic": "k", "choice": "other"},
        ]
        r1 = detect_conflicts(decisions=items)
        r2 = detect_conflicts(decisions=list(reversed(items)))
        self.assertEqual(json.dumps(r1, sort_keys=True, allow_nan=False), json.dumps(r2, sort_keys=True, allow_nan=False))
        self.assertNotIn("supersecretvalue12345", json.dumps(r1))


if __name__ == "__main__":
    unittest.main()
