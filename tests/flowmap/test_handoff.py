"""Unit tests for FlowMap state_manager.py and handoff_builder.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import flowmap_common as common
import handoff_builder
import state_manager


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _sample_freshness(
    *,
    status: str = "fresh",
    recorded_snap: str = "a" * 64,
    current_snap: str = "a" * 64,
    modified: list[str] | None = None,
    deleted: list[str] | None = None,
) -> dict[str, object]:
    mod = modified or []
    dele = deleted or []
    return {
        "freshness_status": status,
        "source_freshness": status,
        "generated_map_integrity": "valid",
        "project_state_freshness": "aligned",
        "recorded_snapshot_id": recorded_snap,
        "current_snapshot_id": current_snap,
        "recorded_head": "1" * 40,
        "current_head": "1" * 40,
        "changed_summary": {
            "added_count": 0,
            "modified_count": len(mod),
            "deleted_count": len(dele),
            "renamed_count": 0,
            "config_changes_count": 0,
            "added": [],
            "modified": mod,
            "deleted": dele,
            "renamed": [],
            "config_changes": [],
        },
        "reasons": ["test fixture"],
        "recommended_next_action": "proceed",
        "git": {"is_git_repo": False, "head": "1" * 40},
        "limitations": [],
    }


class TestStateManagerAndHandoff(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_completed_task_with_evidence_has_no_warning(self) -> None:
        snap = "a" * 64
        _write_json(
            self.root / ".agentix" / "STATE.json",
            {
                "project": "DemoRepo",
                "phase": "Phase 3",
                "git_baseline": "1" * 40,
                "constraints": ["Never overwrite manual notes"],
                "validation": state_manager.record_test_evidence(
                    "python3 -m unittest discover",
                    "passed",
                    passed=12,
                    failed=0,
                    skipped=1,
                    snapshot_id=snap,
                    timestamp="2026-12-22T12:00:00Z",
                    environment="linux-py313",
                ),
            },
        )
        _write_json(
            self.root / ".agentix" / "tasks" / "phase-3.json",
            {
                "tasks": [
                    {
                        "id": "T1-done",
                        "status": "completed",
                        "scope": "Implement parser",
                        "validation_evidence": "12/12 unit tests passed",
                        "owned_paths": ["src/parser.py"],
                    }
                ]
            },
        )
        _write_text(self.root / "src" / "parser.py", "def parse():\n    return True\n")
        _write_text(
            self.root / ".agentix" / "DECISIONS.md",
            "# Decisions\n\n## ADR-001 — Keep stdlib only\n\nDetails.\n",
        )

        state = state_manager.load_project_state(
            self.root,
            freshness=_sample_freshness(recorded_snap=snap, current_snap=snap),
        )
        self.assertEqual(state["project"], "DemoRepo")
        self.assertEqual(len(state["completed_tasks"]), 1)
        self.assertEqual(state["task_evidence_warnings"], [])
        self.assertFalse(state["test_evidence"]["stale"])
        self.assertEqual(state["test_evidence"]["status"], "passed")
        self.assertEqual(state["test_evidence"]["passed"], 12)
        self.assertEqual(state["test_evidence"]["skipped"], 1)
        self.assertIn("ADR-001 — Keep stdlib only", state["decisions_summary"])
        self.assertEqual(state["constraints"], ["Never overwrite manual notes"])

    def test_completed_task_missing_evidence_triggers_warning(self) -> None:
        _write_text(self.root / "src" / "exists.py", "x = 1\n")
        _write_json(
            self.root / ".agentix" / "tasks" / "phase-3.json",
            {
                "tasks": [
                    {
                        "id": "T2-no-ev",
                        "status": "completed",
                        "scope": "Claimed done without tests",
                        "validation_evidence": "",
                        "owned_paths": ["src/exists.py"],
                    },
                    {
                        "id": "T3-validated-none",
                        "status": "validated",
                        "scope": "Validated without evidence field",
                    },
                ]
            },
        )

        fresh = _sample_freshness()
        state = state_manager.load_project_state(self.root, freshness=fresh)
        warned_ids = {w["task_id"] for w in state["task_evidence_warnings"]}
        self.assertEqual(warned_ids, {"T2-no-ev", "T3-validated-none"})

        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("WARNING: missing validation_evidence", md)
        self.assertIn("T2-no-ev", md)
        self.assertIn("T3-validated-none", md)

    def test_pending_active_and_blocked_tasks(self) -> None:
        _write_json(
            self.root / ".agentix" / "tasks" / "tasks.json",
            {
                "tasks": [
                    {"id": "T-active", "status": "in-progress", "scope": "Work now", "owned_paths": ["src/a.py"]},
                    {"id": "T-pending", "status": "planned", "scope": "Later work"},
                    {
                        "id": "T-blocked",
                        "status": "blocked",
                        "scope": "Waiting on upstream",
                        "blockers": ["Schema freeze pending"],
                    },
                ]
            },
        )
        _write_text(self.root / "src" / "a.py", "def a():\n    pass\n")

        fresh = _sample_freshness()
        state = state_manager.load_project_state(self.root, freshness=fresh)
        self.assertEqual([t["id"] for t in state["active_tasks"]], ["T-active"])
        self.assertEqual([t["id"] for t in state["pending_tasks"]], ["T-pending"])
        self.assertEqual([t["id"] for t in state["blocked_tasks"]], ["T-blocked"])
        self.assertIn("Schema freeze pending", state["blockers"])

        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("T-active", md)
        self.assertIn("T-pending", md)
        self.assertIn("T-blocked", md)
        self.assertIn("Schema freeze pending", md)

    def test_failed_and_skipped_test_evidence_and_validation_guards(self) -> None:
        snap = "b" * 64
        failed_ev = state_manager.record_test_evidence(
            "python3 -m unittest tests/foo.py",
            "failed",
            passed=3,
            failed=2,
            skipped=1,
            snapshot_id=snap,
            timestamp="2026-12-22T12:00:00Z",
        )
        self.assertEqual(failed_ev["status"], "failed")
        self.assertEqual(failed_ev["total"], 6)
        self.assertFalse(failed_ev["stale"])

        skipped_ev = state_manager.record_test_evidence(
            "python3 -m unittest tests/gpu.py",
            "skipped",
            passed=0,
            failed=0,
            skipped=4,
            snapshot_id=snap,
        )
        self.assertEqual(skipped_ev["status"], "skipped")
        self.assertEqual(skipped_ev["skipped"], 4)

        # Reject contradictory / fabricated counts
        with self.assertRaises(common.FlowMapError):
            state_manager.record_test_evidence(
                "pytest", "passed", passed=5, failed=1, skipped=0, snapshot_id=snap
            )
        with self.assertRaises(common.FlowMapError):
            state_manager.record_test_evidence(
                "pytest", "passed", passed=0, failed=0, skipped=0, snapshot_id=snap
            )
        with self.assertRaises(common.FlowMapError):
            state_manager.record_test_evidence(
                "pytest", "failed", passed=-1, failed=1, skipped=0, snapshot_id=snap
            )
        with self.assertRaises(common.FlowMapError):
            state_manager.record_test_evidence(
                "pytest", "passed", passed=True, failed=0, skipped=0, snapshot_id=snap  # type: ignore[arg-type]
            )

        # Failed evidence surfaces recommended action to fix tests
        _write_json(self.root / ".agentix" / "STATE.json", {"project": "Demo", "validation": failed_ev})
        fresh = _sample_freshness(recorded_snap=snap, current_snap=snap)
        state = state_manager.load_project_state(self.root, freshness=fresh)
        self.assertIn("failing tests", state["recommended_next_action"].lower())
        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("Status: `failed`", md)
        self.assertIn("passed=3, failed=2, skipped=1", md)

    def test_stale_test_evidence_detection(self) -> None:
        old_snap = "1" * 64
        new_snap = "2" * 64
        ev = state_manager.record_test_evidence(
            "python3 -m unittest",
            "passed",
            passed=10,
            failed=0,
            skipped=0,
            snapshot_id=old_snap,
        )
        # Same snapshot -> fresh
        same = state_manager.evaluate_test_freshness(ev, old_snap)
        self.assertFalse(same["stale"])
        self.assertEqual(same["status"], "fresh")

        # Different snapshot -> stale
        diff = state_manager.evaluate_test_freshness(ev, new_snap)
        self.assertTrue(diff["stale"])
        self.assertEqual(diff["status"], "stale")
        self.assertIn("mismatch", diff["reason"])

        # Missing snapshot_id -> unverified & stale
        no_snap_ev = state_manager.record_test_evidence(
            "python3 -m unittest",
            "passed",
            passed=10,
            failed=0,
            skipped=0,
            snapshot_id=None,
        )
        self.assertTrue(no_snap_ev["stale"])
        unver = state_manager.evaluate_test_freshness(no_snap_ev, new_snap)
        self.assertTrue(unver["stale"])
        self.assertEqual(unver["status"], "unverified")

        _write_json(self.root / ".agentix" / "STATE.json", {"project": "Demo", "validation": ev})
        fresh = _sample_freshness(status="stale", recorded_snap=old_snap, current_snap=new_snap, modified=["src/a.py"])
        state = state_manager.load_project_state(self.root, freshness=fresh)
        self.assertTrue(state["test_evidence"]["stale"])
        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("STALE EVIDENCE", md)

    def test_interrupted_session_recovery_marker(self) -> None:
        _write_json(
            self.root / ".agentix" / "snapshots" / ".sync-in-progress.json",
            {"started_at": "2026-12-22T10:00:00Z", "mode": "incremental"},
        )
        fresh = _sample_freshness(status="unknown")
        state = state_manager.load_project_state(self.root, freshness=fresh)
        self.assertTrue(state["sync_interrupted"])
        self.assertIn("interrupted-sync-marker-present", state["limitations"])
        self.assertTrue(any("interrupted FlowMap sync" in b for b in state["blockers"]))
        self.assertIn("recover from interrupted", state["recommended_next_action"].lower())

        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("Interrupted FlowMap sync detected", md)

    def test_missing_required_state_degrades_gracefully(self) -> None:
        # Completely empty temp repo (no STATE.json, no tasks, no HANDOFF.md, no DECISIONS.md)
        fresh = _sample_freshness(status="missing-map", recorded_snap="", current_snap="c" * 64)
        state = state_manager.load_project_state(self.root, freshness=fresh)
        self.assertEqual(state["phase"], "unknown")
        self.assertIn("state-file-missing", state["limitations"])
        self.assertTrue(state["test_evidence"]["stale"])
        self.assertFalse(state["manual_handoff_exists"])

        md = handoff_builder.build_handoff(self.root, state=state, freshness=fresh)
        self.assertIn("# Generated FlowMap Handoff", md)
        self.assertIn("never creates or overwrites", md)

    def test_manual_handoff_and_decisions_preserved_and_relative_links_only(self) -> None:
        manual_handoff = "# My Human Handoff\n\nDo NOT overwrite me!\n"
        manual_decisions = "# Decisions\n\n## ADR-009 — Human decision\n"
        _write_text(self.root / ".agentix" / "HANDOFF.md", manual_handoff)
        _write_text(self.root / ".agentix" / "DECISIONS.md", manual_decisions)
        _write_text(self.root / "src" / "engine.py", "def run():\n    return 1\n")
        _write_text(self.root / "tests" / "test_engine.py", "def test_run():\n    pass\n")

        secret_token = "ghp_" + "A" * 24
        fresh = _sample_freshness(status="stale", modified=["src/engine.py"], deleted=["src/removed.py"])
        impact = {
            "impacted_files": ["src/engine.py"],
            "candidate_tests": ["tests/test_engine.py"],
            "impacted_symbols": ["src/engine.py:run"],
        }
        state = state_manager.load_project_state(self.root, freshness=fresh)
        state["constraints"] = [f"Never leak {secret_token} or file:///home/secret/path"]

        md = handoff_builder.build_handoff(
            self.root,
            state=state,
            freshness=fresh,
            impact=impact,
            task_focus="Review engine changes",
        )
        # No file:/// links anywhere
        self.assertNotIn("file:///", md)
        # Secret redacted
        self.assertNotIn(secret_token, md)
        self.assertIn("[REDACTED_GH_TOKEN]", md)
        # Valid relative links from .agentix/generated/
        self.assertIn("[Human handoff](../HANDOFF.md)", md)
        self.assertIn("[Decisions log](../DECISIONS.md)", md)
        self.assertIn("[src/engine.py](../../src/engine.py)", md)
        self.assertIn("[tests/test_engine.py](../../tests/test_engine.py)", md)
        # Deleted file is NOT rendered as a broken link
        self.assertIn("`src/removed.py` (missing or deleted)", md)
        self.assertNotIn("(../../src/removed.py)", md)
        # Formatting: single trailing newline, zero trailing whitespace
        self.assertTrue(md.endswith("\n"))
        self.assertFalse(md.endswith("\n\n"))
        for line in md.splitlines():
            self.assertEqual(line, line.rstrip(), f"trailing whitespace found in line: {line!r}")

        # Dry-run does not write anything
        dry = handoff_builder.write_handoff(self.root, md, apply=False)
        self.assertFalse(dry["applied"])
        self.assertEqual(dry["status"], "dry-run")
        gen_path = self.root / common.GENERATED_HANDOFF_REL_PATH
        self.assertFalse(gen_path.exists())

        # Apply writes ONLY GENERATED_HANDOFF.md
        written = handoff_builder.write_handoff(self.root, md, apply=True)
        self.assertTrue(written["applied"])
        self.assertEqual(written["status"], "written")
        self.assertEqual(gen_path.read_text(encoding="utf-8"), md)

        # Manual HANDOFF.md and DECISIONS.md untouched!
        self.assertEqual((self.root / ".agentix" / "HANDOFF.md").read_text(encoding="utf-8"), manual_handoff)
        self.assertEqual((self.root / ".agentix" / "DECISIONS.md").read_text(encoding="utf-8"), manual_decisions)

        # Deterministic output on repeated build
        md2 = handoff_builder.build_handoff(
            self.root,
            state=state,
            freshness=fresh,
            impact=impact,
            task_focus="Review engine changes",
        )
        self.assertEqual(md, md2)

    def test_cli_dry_run_and_apply(self) -> None:
        _write_text(self.root / ".agentix" / "HANDOFF.md", "human notes\n")
        rc = handoff_builder.main(["--root", str(self.root), "--dry-run", "--format", "json"])
        self.assertEqual(rc, 0)
        self.assertFalse((self.root / common.GENERATED_HANDOFF_REL_PATH).exists())

        rc_apply = handoff_builder.main(["--root", str(self.root), "--apply", "--format", "text"])
        self.assertEqual(rc_apply, 0)
        self.assertTrue((self.root / common.GENERATED_HANDOFF_REL_PATH).exists())
        self.assertEqual((self.root / ".agentix" / "HANDOFF.md").read_text(encoding="utf-8"), "human notes\n")


if __name__ == "__main__":
    unittest.main()
