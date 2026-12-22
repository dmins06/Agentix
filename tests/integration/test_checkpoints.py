"""Unit tests for integration.lifecycle and integration.checkpoints (isolated temp repos)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from integration.checkpoints import (
    CHECKPOINT_SPECS,
    run_checkpoint,
    validate_test_evidence,
)
from integration.contracts import (
    CHECKPOINT_NAMES,
    TRUST_LABEL,
    WORKFLOW_STAGES,
    ApprovalPolicy,
    IntegrationError,
    dumps_deterministic,
)
from integration.lifecycle import (
    STAGE_SPECS,
    get_stage_spec,
    list_stages,
    map_stage_to_checkpoint,
    validate_stage_order,
)


class _FakeAdapter:
    """Deterministic in-memory adapter double for isolated checkpoint tests."""

    def __init__(
        self,
        repo_root: Path,
        *,
        freshness_status: str = "fresh",
        changed_paths: list[str] | None = None,
        deleted_paths: list[str] | None = None,
        drift_errors: int = 0,
        candidate_tests: list[dict[str, Any]] | None = None,
        fail_op: str | None = None,
        approval: ApprovalPolicy = ApprovalPolicy(),
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.knowledge_root = self.repo_root / "nonexistent-knowledge"
        self.freshness_status = freshness_status
        self.changed_paths = list(changed_paths or [])
        self.deleted_paths = list(deleted_paths or [])
        self.drift_errors = drift_errors
        self.candidate_tests = list(candidate_tests or [])
        self.fail_op = fail_op
        self.approval = approval
        self.calls: list[str] = []

    def _maybe_fail(self, op: str) -> None:
        self.calls.append(op)
        if self.fail_op == op:
            raise RuntimeError(f"simulated {op} failure with secret sk-1234567890abcdefghijklmnop")

    def flowmap_status(self) -> dict[str, Any]:
        self._maybe_fail("flowmap_status")
        status_map = {
            "fresh": "ok",
            "stale": "stale",
            "partially-stale": "stale",
            "missing-map": "unavailable",
            "incompatible-map": "unavailable",
            "unknown": "partial",
        }
        if self.freshness_status == "missing-map":
            return {
                "status": "ok",
                "flowmap_freshness": {"freshness_status": "missing-map"},
                "warnings": [],
                "errors": [],
                "provenance": [{"engine": "fake", "source_ref": "status", "trust": TRUST_LABEL}],
                "data": {"freshness_status": "missing-map"},
            }
        return {
            "status": status_map.get(self.freshness_status, "partial"),
            "flowmap_freshness": {
                "freshness_status": self.freshness_status,
                "snapshot_id": "snap-001",
            },
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "status", "trust": TRUST_LABEL}],
            "data": {"freshness_status": self.freshness_status},
        }

    def flowmap_state(self) -> dict[str, Any]:
        self._maybe_fail("flowmap_state")
        return {
            "status": "ok",
            "project_context": {"source_ref": ".agentix/STATE.json", "blockers": []},
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "state", "trust": TRUST_LABEL}],
            "data": {"blockers": []},
        }

    def flowmap_changes(self) -> dict[str, Any]:
        self._maybe_fail("flowmap_changes")
        return {
            "status": "ok",
            "candidate_files": sorted(set(self.changed_paths + self.deleted_paths)),
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "changes", "trust": TRUST_LABEL}],
            "data": {
                "changed_paths": list(self.changed_paths),
                "deleted_paths": list(self.deleted_paths),
            },
        }

    def flowmap_impact(self) -> dict[str, Any]:
        self._maybe_fail("flowmap_impact")
        return {
            "status": "ok",
            "candidate_files": sorted(set(self.changed_paths)),
            "impact_analysis": {
                "changed_files": list(self.changed_paths),
                "candidate_tests": list(self.candidate_tests),
            },
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "impact", "trust": TRUST_LABEL}],
            "data": {
                "changed_files": list(self.changed_paths),
                "candidate_tests": list(self.candidate_tests),
            },
        }

    def flowmap_drift(self) -> dict[str, Any]:
        self._maybe_fail("flowmap_drift")
        return {
            "status": "ok",
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "drift", "trust": TRUST_LABEL}],
            "data": {"summary": {"by_severity": {"error": self.drift_errors}}},
        }

    def flowmap_sync(self, *, mode: str = "dry-run", full: bool = False) -> dict[str, Any]:
        self._maybe_fail("flowmap_sync")
        if mode == "apply" and not self.approval.allow_map_writes:
            return {"status": "approval-required", "approval_requirements": ["allow_map_writes"]}
        return {
            "status": "ok",
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "sync", "trust": TRUST_LABEL}],
            "data": {"mode": mode, "full": full, "applied": mode == "apply"},
        }

    def handoff_preview(self, *, task_focus: str | None = None) -> dict[str, Any]:
        self._maybe_fail("handoff_preview")
        return {
            "status": "ok",
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "handoff_preview", "trust": TRUST_LABEL}],
            "data": {"task_focus": task_focus, "applied": False, "content": "# Handoff Preview\n"},
        }

    def handoff_write(self, *, task_focus: str | None = None, apply: bool = False) -> dict[str, Any]:
        self._maybe_fail("handoff_write")
        if apply and not self.approval.allow_handoff_writes:
            return {"status": "approval-required", "approval_requirements": ["allow_handoff_writes"]}
        target = self.repo_root / ".agentix" / "generated" / "GENERATED_HANDOFF.md"
        if apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# Generated Handoff\n", encoding="utf-8")
        return {
            "status": "ok",
            "warnings": [],
            "errors": [],
            "provenance": [{"engine": "fake", "source_ref": "handoff_write", "trust": TRUST_LABEL}],
            "data": {"task_focus": task_focus, "applied": apply},
        }


class TestLifecycle(unittest.TestCase):
    def test_exact_diminn_workflow_stage_order(self) -> None:
        expected = (
            "session-start",
            "define",
            "design",
            "breakdown",
            "build-mvp",
            "implement",
            "test",
            "refactor",
            "validate",
            "review",
            "commit",
            "document",
        )
        self.assertEqual(WORKFLOW_STAGES, expected)
        self.assertEqual(tuple(STAGE_SPECS.keys()), expected)
        stages = list_stages()
        self.assertEqual([s["stage"] for s in stages], list(expected))
        self.assertEqual([s["order"] for s in stages], list(range(len(expected))))

    def test_validate_stage_order(self) -> None:
        self.assertTrue(validate_stage_order(WORKFLOW_STAGES))
        self.assertTrue(validate_stage_order(["define", "design", "implement", "test", "commit"]))
        self.assertFalse(validate_stage_order(["design", "define"]))
        self.assertFalse(validate_stage_order(["define", "define"]))
        self.assertFalse(validate_stage_order(["define", "nonexistent"]))

    def test_stage_spec_and_checkpoint_mapping(self) -> None:
        for stage in WORKFLOW_STAGES:
            spec = get_stage_spec(stage)
            self.assertIn(spec["default_checkpoint"], CHECKPOINT_NAMES)
            self.assertEqual(map_stage_to_checkpoint(stage), spec["default_checkpoint"])
            for key in (
                "order",
                "inputs",
                "read_permissions",
                "write_permissions",
                "engine_operations",
                "default_checkpoint",
                "approval_required",
                "notes",
            ):
                self.assertIn(key, spec)
        # Returned copy must not mutate module-level STAGE_SPECS.
        mutated = get_stage_spec("define")
        mutated["inputs"].append("extra")
        self.assertNotIn("extra", STAGE_SPECS["define"]["inputs"])

        with self.assertRaises(IntegrationError):
            get_stage_spec("unknown-stage")
        with self.assertRaises(IntegrationError):
            map_stage_to_checkpoint("unknown-stage")


class TestCheckpoints(unittest.TestCase):
    def test_all_nine_checkpoint_specs_present(self) -> None:
        self.assertEqual(tuple(CHECKPOINT_SPECS.keys()), CHECKPOINT_NAMES)
        for name in CHECKPOINT_NAMES:
            spec = CHECKPOINT_SPECS[name]
            for key in (
                "required_inputs",
                "engine_ops",
                "read_permissions",
                "write_permissions",
                "expected_outputs",
                "failure_behavior",
                "approval_requirements",
            ):
                self.assertIn(key, spec)

    def test_unknown_checkpoint_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(IntegrationError):
                run_checkpoint("does-not-exist", Path(tmp))

    def test_clean_fresh_session_is_noop_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _FakeAdapter(root, freshness_status="fresh")
            res = run_checkpoint("session-start", root, adapter=adapter)
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["checkpoint_complete"])
            self.assertEqual(res["required_actions"], [])
            self.assertEqual(res["warnings"], [])
            self.assertEqual(res["errors"], [])
            self.assertEqual(res["approval_requirements"], [])
            self.assertEqual(res["trust"], TRUST_LABEL)
            self.assertTrue(res["dry_run"])

    def test_stale_session_with_real_temp_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, shell=False, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=root,
                shell=False,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test User"],
                cwd=root,
                shell=False,
                check=True,
            )
            tracked = root / "app.py"
            tracked.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=root, shell=False, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, shell=False, check=True)

            # Mutate file so temp git repo is dirty/stale without touching Agentix repo.
            tracked.write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

            adapter = _FakeAdapter(root, freshness_status="stale", changed_paths=["app.py"])
            res = run_checkpoint("session-start", root, adapter=adapter)
            self.assertEqual(res["status"], "stale")
            self.assertTrue(any("stale" in w for w in res["warnings"]))
            self.assertIn("app.py", res["candidate_files"])

            # pre-implement must refuse stale symbol ranges when stale.
            pre_impl = run_checkpoint(
                "pre-implement",
                root,
                task="update greet function",
                explicit_files=["app.py"],
                explicit_symbols=["greet"],
                adapter=adapter,
            )
            self.assertEqual(pre_impl["status"], "stale")
            self.assertFalse(pre_impl["checkpoint_complete"])
            self.assertGreater(pre_impl["context_allocation"]["refused_stale_count"], 0)

    def test_missing_map_session_graceful_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _FakeAdapter(root, freshness_status="missing-map")
            res = run_checkpoint("session-start", root, adapter=adapter)
            self.assertEqual(res["status"], "partial")
            self.assertTrue(any("missing-map" in w for w in res["warnings"]))
            self.assertEqual(res["errors"], [])

    def test_repeated_checkpoint_is_idempotent_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _FakeAdapter(
                root,
                freshness_status="fresh",
                changed_paths=["src/a.py"],
                candidate_tests=[{"path": "tests/test_a.py", "symbol": "test_a"}],
            )
            first = run_checkpoint(
                "session-start",
                root,
                task="implement feature alpha",
                explicit_files=["src/a.py"],
                constraints=["stdlib only"],
                adapter=adapter,
            )
            second = run_checkpoint(
                "session-start",
                root,
                task="implement feature alpha",
                explicit_files=["src/a.py"],
                constraints=["stdlib only"],
                adapter=adapter,
            )
            self.assertEqual(dumps_deterministic(first), dumps_deterministic(second))

    def test_failed_checkpoint_preserves_state_and_redacts_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / ".agentix"
            state_dir.mkdir(parents=True)
            state_file = state_dir / "STATE.json"
            original = json.dumps({"status": "ok"}, sort_keys=True)
            state_file.write_text(original, encoding="utf-8")

            adapter = _FakeAdapter(root, fail_op="flowmap_status")
            res = run_checkpoint("session-start", root, adapter=adapter)
            self.assertEqual(res["status"], "error")
            self.assertFalse(res["checkpoint_complete"])
            self.assertTrue(res["state_preserved"])
            self.assertTrue(res["blocked_actions"])
            self.assertIsNotNone(res["recovery_recommendation"])
            # Secret from simulated exception must be redacted.
            serialized = json.dumps(res)
            self.assertNotIn("sk-1234567890abcdefghijklmnop", serialized)
            self.assertIn("[REDACTED_API_KEY]", serialized)
            # Existing state file untouched.
            self.assertEqual(state_file.read_text(encoding="utf-8"), original)

    def test_approval_required_enforced_when_dry_run_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _FakeAdapter(root, freshness_status="fresh", approval=ApprovalPolicy())

            end_res = run_checkpoint(
                "session-end",
                root,
                dry_run=False,
                approval=ApprovalPolicy(allow_handoff_writes=False),
                adapter=adapter,
            )
            self.assertEqual(end_res["status"], "approval-required")
            self.assertFalse(end_res["checkpoint_complete"])
            self.assertIn("allow_handoff_writes", end_res["approval_requirements"])
            self.assertFalse(
                (root / ".agentix" / "generated" / "GENERATED_HANDOFF.md").exists()
            )

            post_res = run_checkpoint(
                "post-implement",
                root,
                dry_run=False,
                approval=ApprovalPolicy(allow_map_writes=False),
                adapter=adapter,
            )
            self.assertEqual(post_res["status"], "approval-required")
            self.assertFalse(post_res["checkpoint_complete"])
            self.assertIn("allow_map_writes", post_res["approval_requirements"])

            # With explicit approval, session-end writes handoff cleanly.
            approved_policy = ApprovalPolicy(allow_handoff_writes=True)
            approved_adapter = _FakeAdapter(root, freshness_status="fresh", approval=approved_policy)
            ok_res = run_checkpoint(
                "session-end",
                root,
                dry_run=False,
                approval=approved_policy,
                adapter=approved_adapter,
            )
            self.assertEqual(ok_res["status"], "ok")
            self.assertTrue(ok_res["checkpoint_complete"])
            self.assertTrue(
                (root / ".agentix" / "generated" / "GENERATED_HANDOFF.md").is_file()
            )

    def test_pre_commit_never_mutates_git_and_reports_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, shell=False, check=True)
            f = root / "mod.py"
            f.write_text("x = 1\n", encoding="utf-8")

            adapter = _FakeAdapter(root, freshness_status="fresh", changed_paths=["mod.py"])
            res = run_checkpoint("pre-commit", root, dry_run=False, adapter=adapter)
            self.assertEqual(res["status"], "approval-required")
            self.assertIn("allow_git_mutations", res["approval_requirements"])
            self.assertIn("git add", res["blocked_actions"])
            self.assertIn("git commit", res["blocked_actions"])
            self.assertIn("git push", res["blocked_actions"])

            # Confirm file was NOT staged and no commit exists.
            status_out = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                shell=False,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertEqual(status_out.strip(), "?? mod.py")

            # Stale map at pre-commit warns and surfaces both approvals.
            stale_adapter = _FakeAdapter(root, freshness_status="stale", changed_paths=["mod.py"])
            stale_res = run_checkpoint("pre-commit", root, adapter=stale_adapter)
            self.assertEqual(stale_res["status"], "stale")
            self.assertIn("allow_git_mutations", stale_res["approval_requirements"])
            self.assertIn("allow_map_writes", stale_res["approval_requirements"])

    def test_post_test_evidence_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = _FakeAdapter(root, freshness_status="fresh")

            # Contradictory passed with failed > 0
            contra = run_checkpoint(
                "post-test",
                root,
                test_evidence={"status": "passed", "passed": 5, "failed": 1, "skipped": 0},
                adapter=adapter,
            )
            self.assertEqual(contra["status"], "error")
            self.assertFalse(contra["checkpoint_complete"])
            self.assertTrue(contra["data"]["test_evidence_validation"]["contradictory"])
            self.assertEqual(contra["data"]["test_evidence_validation"]["evidence_status"], "invalid")

            # Contradictory passed with passed == 0
            zero_pass = validate_test_evidence({"status": "passed", "passed": 0, "failed": 0})
            self.assertFalse(zero_pass["valid"])
            self.assertTrue(zero_pass["contradictory"])

            # Unexecuted (None)
            unexec = run_checkpoint("post-test", root, test_evidence=None, adapter=adapter)
            self.assertEqual(unexec["status"], "partial")
            self.assertFalse(unexec["checkpoint_complete"])
            self.assertEqual(unexec["data"]["test_evidence_validation"]["evidence_status"], "unexecuted")

            # Skipped
            skipped = run_checkpoint(
                "post-test",
                root,
                test_evidence={"status": "skipped", "passed": 0, "failed": 0, "skipped": 3},
                adapter=adapter,
            )
            self.assertEqual(skipped["status"], "partial")
            self.assertFalse(skipped["checkpoint_complete"])
            self.assertEqual(skipped["data"]["test_evidence_validation"]["evidence_status"], "skipped")

            # Failed
            failed = run_checkpoint(
                "post-test",
                root,
                test_evidence={"status": "failed", "passed": 2, "failed": 1, "skipped": 0},
                adapter=adapter,
            )
            self.assertEqual(failed["status"], "error")
            self.assertFalse(failed["checkpoint_complete"])
            self.assertEqual(failed["data"]["test_evidence_validation"]["evidence_status"], "failed")

            # Honest passed
            passed = run_checkpoint(
                "post-test",
                root,
                test_evidence={"status": "passed", "passed": 4, "failed": 0, "skipped": 0},
                adapter=adapter,
            )
            self.assertEqual(passed["status"], "ok")
            self.assertTrue(passed["checkpoint_complete"])
            self.assertEqual(passed["data"]["test_evidence_validation"]["evidence_status"], "passed")


if __name__ == "__main__":
    unittest.main()
