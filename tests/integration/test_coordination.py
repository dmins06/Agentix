"""Unit tests for integration.coordination (isolated in-memory manifests)."""

from __future__ import annotations

import json
import unittest

from integration.contracts import TRUST_LABEL, IntegrationError
from integration.coordination import (
    HANDOFF_REQUIRED_KEYS,
    TASK_STATUSES,
    build_worker_context,
    is_valid_transition,
    plan_failure_recovery,
    validate_status_transition,
    validate_task_manifest,
    validate_worker_handoff,
)


def _valid_manifest() -> dict:
    return {
        "max_workers": 4,
        "max_retries": 2,
        "max_context_bytes": 4096,
        "tasks": [
            {
                "task_id": "t1",
                "title": "Design contracts",
                "status": "completed",
                "depends_on": [],
                "owned_files": ["integration/contracts.py"],
                "acceptance_criteria": ["Schema locked"],
            },
            {
                "task_id": "t2",
                "title": "Implement lifecycle",
                "status": "in-progress",
                "depends_on": ["t1"],
                "owned_files": ["integration/lifecycle.py"],
                "acceptance_criteria": ["Stage order preserved"],
            },
            {
                "task_id": "t3",
                "title": "Implement coordination",
                "status": "ready",
                "depends_on": ["t1"],
                "owned_files": ["integration/coordination.py"],
                "acceptance_criteria": ["Manifest validated"],
            },
            {
                "task_id": "t4",
                "title": "Integration tests",
                "status": "planned",
                "depends_on": ["t2", "t3"],
                "owned_files": ["tests/integration/test_coordination.py"],
                "acceptance_criteria": ["All tests pass"],
            },
        ],
    }


class TestCoordination(unittest.TestCase):
    def test_valid_manifest(self) -> None:
        result = validate_task_manifest(_valid_manifest())
        self.assertTrue(result["valid"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["summary"]["task_count"], 4)
        self.assertEqual(result["summary"]["completed_count"], 1)
        topo = result["summary"]["topological_order"]
        self.assertLess(topo.index("t1"), topo.index("t2"))
        self.assertLess(topo.index("t2"), topo.index("t4"))

    def test_duplicate_task_ids_rejected(self) -> None:
        manifest = _valid_manifest()
        manifest["tasks"].append(
            {
                "task_id": "t2",
                "status": "planned",
                "depends_on": [],
                "owned_files": ["other.py"],
            }
        )
        result = validate_task_manifest(manifest)
        self.assertFalse(result["valid"])
        self.assertTrue(any("duplicate task_id: t2" in e for e in result["errors"]))

    def test_missing_dependencies_rejected(self) -> None:
        manifest = _valid_manifest()
        manifest["tasks"][1]["depends_on"] = ["t1", "missing-dep"]
        result = validate_task_manifest(manifest)
        self.assertFalse(result["valid"])
        self.assertTrue(any("missing task 'missing-dep'" in e for e in result["errors"]))

    def test_cyclic_dependencies_rejected(self) -> None:
        manifest = {
            "tasks": [
                {"task_id": "a", "status": "planned", "depends_on": ["c"], "owned_files": ["a.py"]},
                {"task_id": "b", "status": "planned", "depends_on": ["a"], "owned_files": ["b.py"]},
                {"task_id": "c", "status": "planned", "depends_on": ["b"], "owned_files": ["c.py"]},
            ]
        }
        result = validate_task_manifest(manifest)
        self.assertFalse(result["valid"])
        self.assertTrue(any("cycle" in e for e in result["errors"]))

    def test_overlapping_file_ownership_exact_and_directory_prefix(self) -> None:
        # Exact file overlap
        exact = {
            "tasks": [
                {"task_id": "a", "status": "in-progress", "depends_on": [], "owned_files": ["src/mod.py"]},
                {"task_id": "b", "status": "ready", "depends_on": [], "owned_files": ["./src/mod.py"]},
            ]
        }
        exact_res = validate_task_manifest(exact)
        self.assertFalse(exact_res["valid"])
        self.assertTrue(any("overlapping file ownership" in e for e in exact_res["errors"]))

        # Directory prefix overlap
        prefix = {
            "tasks": [
                {"task_id": "a", "status": "in-progress", "depends_on": [], "owned_files": ["src/api/"]},
                {"task_id": "b", "status": "planned", "depends_on": [], "owned_files": ["src/api/routes.py"]},
            ]
        }
        prefix_res = validate_task_manifest(prefix)
        self.assertFalse(prefix_res["valid"])
        self.assertTrue(any("overlapping file ownership" in e for e in prefix_res["errors"]))

        # Completed task does not conflict with a new active task owning the same file
        completed_ok = {
            "tasks": [
                {"task_id": "a", "status": "completed", "depends_on": [], "owned_files": ["src/api/routes.py"]},
                {"task_id": "b", "status": "in-progress", "depends_on": ["a"], "owned_files": ["src/api/routes.py"]},
            ]
        }
        self.assertTrue(validate_task_manifest(completed_ok)["valid"])

    def test_invalid_status_and_bounded_limits(self) -> None:
        bad = {
            "max_workers": 999,
            "max_retries": 99,
            "max_context_bytes": 10,
            "tasks": [
                {"task_id": "a", "status": "flying", "depends_on": [], "owned_files": ["a.py"]},
            ],
        }
        res = validate_task_manifest(bad)
        self.assertFalse(res["valid"])
        self.assertTrue(any("invalid status" in e for e in res["errors"]))
        self.assertTrue(any("max_workers" in e for e in res["errors"]))
        self.assertTrue(any("max_retries" in e for e in res["errors"]))
        self.assertTrue(any("max_context_bytes" in e for e in res["errors"]))

    def test_status_transitions(self) -> None:
        self.assertEqual(
            TASK_STATUSES,
            ("planned", "ready", "in-progress", "blocked", "review", "validated", "completed"),
        )
        # Valid step-by-step chain
        self.assertTrue(is_valid_transition("planned", "ready"))
        self.assertTrue(is_valid_transition("ready", "in-progress"))
        self.assertTrue(is_valid_transition("in-progress", "review"))
        self.assertTrue(is_valid_transition("review", "validated"))
        self.assertTrue(is_valid_transition("validated", "completed"))

        # Disallowed jumps
        jump = validate_status_transition("planned", "completed")
        self.assertFalse(jump["valid"])
        self.assertIn("disallowed transition", jump["reason"])
        self.assertFalse(is_valid_transition("completed", "in-progress"))
        self.assertFalse(is_valid_transition("ready", "validated"))

    def test_build_worker_context_compact_and_scoped(self) -> None:
        task_entry = {
            "task_id": "t2",
            "title": "Implement lifecycle",
            "description": "Preserve diminn-workflow v1.2 stage order.",
            "status": "ready",
            "role": "A04",
            "owned_files": ["integration/lifecycle.py"],
            "depends_on": ["t1"],
            "acceptance_criteria": ["All 12 stages in order"],
            "unrelated_repo_dump": "SHOULD_NOT_BE_BROADCAST_TO_WORKER",
            "secret_field": "sk-1234567890abcdefghijklmnop",
        }
        pkg = build_worker_context(
            task_entry,
            shared_constraints=["stdlib only", "no shell=True"],
            max_bytes=4096,
        )
        self.assertEqual(pkg["task_id"], "t2")
        self.assertEqual(pkg["trust"], TRUST_LABEL)
        self.assertEqual(pkg["owned_files"], ["integration/lifecycle.py"])
        self.assertEqual(pkg["dependencies"], ["t1"])
        self.assertEqual(pkg["constraints"], ["stdlib only", "no shell=True"])
        self.assertLessEqual(pkg["used_bytes"], 4096)
        serialized = json.dumps(pkg)
        self.assertNotIn("SHOULD_NOT_BE_BROADCAST_TO_WORKER", serialized)
        self.assertNotIn("sk-1234567890abcdefghijklmnop", serialized)

        # Tiny budget reports insufficient-budget cleanly
        tiny = build_worker_context(task_entry, shared_constraints=["stdlib only"], max_bytes=32)
        self.assertEqual(tiny["status"], "insufficient-budget")
        self.assertGreater(tiny["required_bytes"], 32)

        with self.assertRaises(IntegrationError):
            build_worker_context({"task_id": ""}, max_bytes=1024)

    def test_validate_worker_handoff(self) -> None:
        good = {
            "task_id": "t2",
            "completed_work": "Added lifecycle.py with all 12 stages.",
            "changed_files": ["integration/lifecycle.py"],
            "test_evidence": {"status": "passed", "passed": 5, "failed": 0},
            "blockers": [],
            "recommended_next_action": "Run checkpoint integration tests.",
        }
        self.assertTrue(validate_worker_handoff(good)["valid"])

        incomplete = {"task_id": "t2", "completed_work": "Partial"}
        res = validate_worker_handoff(incomplete)
        self.assertFalse(res["valid"])
        expected_missing = sorted(set(HANDOFF_REQUIRED_KEYS) - {"task_id", "completed_work"})
        self.assertEqual(res["missing_keys"], expected_missing)

        contradictory = dict(good)
        contradictory["test_evidence"] = {"status": "passed", "passed": 3, "failed": 1}
        bad_ev = validate_worker_handoff(contradictory)
        self.assertFalse(bad_ev["valid"])
        self.assertTrue(any("contradictory" in e for e in bad_ev["errors"]))

    def test_plan_failure_recovery_preserves_completed_and_caps_retries(self) -> None:
        manifest = _valid_manifest()

        # Under retry cap: retry only t2, preserve t1, block t4, keep t3 unaffected.
        rec1 = plan_failure_recovery(manifest, "t2", retries_used={"t2": 1}, max_retries=2)
        self.assertEqual(rec1["status"], "ok")
        self.assertEqual(rec1["action"], "retry-task")
        self.assertEqual(rec1["retry_tasks"], ["t2"])
        self.assertEqual(rec1["next_attempt"], 2)
        self.assertEqual(rec1["preserved_completed_tasks"], ["t1"])
        self.assertEqual(rec1["blocked_dependents"], ["t4"])
        self.assertEqual(rec1["unaffected_tasks"], ["t3"])
        self.assertFalse(rec1["restart_whole_workflow"])

        # At retry cap: escalate without retrying, still preserve t1.
        rec2 = plan_failure_recovery(manifest, "t2", retries_used={"t2": 2}, max_retries=2)
        self.assertEqual(rec2["status"], "blocked")
        self.assertEqual(rec2["action"], "escalate-manual-review")
        self.assertTrue(rec2["escalate"])
        self.assertEqual(rec2["retry_tasks"], [])
        self.assertEqual(rec2["preserved_completed_tasks"], ["t1"])
        self.assertEqual(rec2["blocked_dependents"], ["t4"])
        self.assertFalse(rec2["restart_whole_workflow"])

        with self.assertRaises(IntegrationError):
            plan_failure_recovery(manifest, "unknown-task")


if __name__ == "__main__":
    unittest.main()
