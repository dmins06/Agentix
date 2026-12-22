"""Unit tests for integration.recovery.snapshot_memory."""

from __future__ import annotations

import json
import unittest

from integration.recovery.contracts import SNAPSHOT_MEMORY_STATES, TEST_FRESHNESS_STATES
from integration.recovery.snapshot_memory import (
    classify_test_freshness,
    evaluate_memory_freshness,
    recover_source_ranges,
)


class TestEvaluateMemoryFreshness(unittest.TestCase):
    def test_head_unchanged_but_source_changed_invalidates_only_affected(self) -> None:
        prev = {
            "snapshot_id": "snap-1",
            "git_head": "abc123",
            "files": {"src/a.py": "fp-a1", "src/b.py": "fp-b1"},
        }
        curr = {
            "snapshot_id": "snap-1",
            "git_head": "abc123",
            "files": {"src/a.py": "fp-a2", "src/b.py": "fp-b1"},
        }
        records = [
            {"record_id": "rec-a", "source_snapshot_id": "snap-1", "source_refs": [{"path": "src/a.py"}]},
            {"record_id": "rec-b", "source_snapshot_id": "snap-1", "source_refs": [{"path": "src/b.py"}]},
        ]
        res = evaluate_memory_freshness(records, previous_snapshot=prev, current_snapshot=curr)
        self.assertEqual(res["overall_status"], "partially-stale")
        self.assertEqual(res["stale_record_ids"], ["rec-a"])
        self.assertEqual(res["current_record_ids"], ["rec-b"])
        self.assertEqual(res["changed_files"], ["src/a.py"])
        by_id = {r["record_id"]: r for r in res["records"]}
        self.assertEqual(by_id["rec-a"]["state"], "stale")
        self.assertEqual(by_id["rec-b"]["state"], "current")

    def test_head_changed_but_relevant_source_unchanged_stays_current(self) -> None:
        prev = {
            "snapshot_id": "snap-1",
            "git_head": "commit-old",
            "files": {"src/core.py": "fp-core-1", "docs/notes.md": "fp-notes-1"},
        }
        curr = {
            "snapshot_id": "snap-2",
            "git_head": "commit-new",
            "files": {"src/core.py": "fp-core-1", "docs/notes.md": "fp-notes-2"},
        }
        records = [
            {"record_id": "rec-core", "source_snapshot_id": "snap-1", "source_refs": [{"path": "src/core.py"}]},
        ]
        res = evaluate_memory_freshness(records, previous_snapshot=prev, current_snapshot=curr)
        self.assertEqual(res["overall_status"], "current")
        self.assertEqual(res["current_record_ids"], ["rec-core"])
        self.assertEqual(res["stale_record_ids"], [])
        self.assertTrue(any("unchanged" in msg for msg in res["records"][0]["reasons"]))

    def test_selective_invalidation_partial_and_unrelated_edit(self) -> None:
        prev = {"snapshot_id": "s1", "files": {"src/x.py": "1", "src/y.py": "2", "src/z.py": "3"}}
        curr = {"snapshot_id": "s2", "files": {"src/x.py": "1-new", "src/y.py": "2", "src/z.py": "3"}}
        records = [
            {"record_id": "r-single", "source_snapshot_id": "s1", "source_refs": [{"path": "src/x.py"}]},
            {
                "record_id": "r-multi",
                "source_snapshot_id": "s1",
                "source_refs": [{"path": "src/x.py"}, {"path": "src/y.py"}],
            },
            {"record_id": "r-unrelated", "source_snapshot_id": "s1", "source_refs": [{"path": "src/z.py"}]},
        ]
        res = evaluate_memory_freshness(
            records,
            previous_snapshot=prev,
            current_snapshot=curr,
            changed_files=["src/x.py"],
        )
        by_id = {r["record_id"]: r for r in res["records"]}
        self.assertEqual(by_id["r-single"]["state"], "stale")
        self.assertEqual(by_id["r-multi"]["state"], "partially-stale")
        self.assertEqual(by_id["r-multi"]["affected_paths"], ["src/x.py"])
        self.assertEqual(by_id["r-multi"]["unchanged_paths"], ["src/y.py"])
        self.assertEqual(by_id["r-unrelated"]["state"], "current")
        self.assertEqual(res["current_record_ids"], ["r-unrelated"])
        self.assertEqual(res["stale_record_ids"], ["r-multi", "r-single"])
        self.assertEqual(res["partially_stale_record_ids"], ["r-multi"])
        self.assertEqual(set(res["counts_by_state"].keys()), SNAPSHOT_MEMORY_STATES)

    def test_dependency_change_propagates_selectively_and_handles_cycles(self) -> None:
        dep_graph = {
            "depends_on": {
                "src/api.py": ["src/service.py"],
                "src/service.py": ["src/model.py"],
                "src/model.py": ["src/service.py"],  # cycle
                "src/independent.py": ["src/util.py"],
            }
        }
        prev = {"snapshot_id": "s1"}
        curr = {"snapshot_id": "s2"}
        records = [
            {"record_id": "r-api", "source_snapshot_id": "s1", "source_refs": [{"path": "src/api.py"}]},
            {"record_id": "r-svc", "source_snapshot_id": "s1", "source_refs": [{"path": "src/service.py"}]},
            {"record_id": "r-indep", "source_snapshot_id": "s1", "source_refs": [{"path": "src/independent.py"}]},
        ]
        res = evaluate_memory_freshness(
            records,
            previous_snapshot=prev,
            current_snapshot=curr,
            changed_files=["src/model.py"],
            dependency_graph=dep_graph,
        )
        by_id = {r["record_id"]: r for r in res["records"]}
        self.assertEqual(by_id["r-api"]["state"], "stale")
        self.assertEqual(by_id["r-svc"]["state"], "stale")
        self.assertEqual(by_id["r-indep"]["state"], "current")
        self.assertEqual(res["dependency_impact"]["src/api.py"], ["src/model.py"])
        self.assertEqual(res["dependency_impact"]["src/service.py"], ["src/model.py"])
        self.assertNotIn("src/independent.py", res["dependency_impact"])

    def test_deleted_and_renamed_files_and_superseded(self) -> None:
        prev = {"snapshot_id": "s1", "files": {"src/old.py": "h1", "src/gone.py": "h2", "src/ok.py": "h3"}}
        curr = {"snapshot_id": "s2", "files": {"src/new.py": "h1", "src/ok.py": "h3"}}
        records = [
            {"record_id": "r-gone", "source_snapshot_id": "s1", "source_refs": [{"path": "src/gone.py"}]},
            {"record_id": "r-old", "source_snapshot_id": "s1", "source_refs": [{"path": "src/old.py"}]},
            {
                "record_id": "r-sup",
                "source_snapshot_id": "s1",
                "source_refs": [{"path": "src/ok.py"}],
                "superseded_by": "r-ok",
            },
            {"record_id": "r-ok", "source_snapshot_id": "s2", "source_refs": [{"path": "src/ok.py"}]},
        ]
        res = evaluate_memory_freshness(
            records,
            previous_snapshot=prev,
            current_snapshot=curr,
            deleted_files=["src/gone.py"],
            renamed_files=[{"from": "src/old.py", "to": "src/new.py"}],
        )
        by_id = {r["record_id"]: r for r in res["records"]}
        self.assertEqual(by_id["r-gone"]["state"], "stale")
        self.assertEqual(by_id["r-old"]["state"], "stale")
        self.assertEqual(by_id["r-sup"]["state"], "superseded")
        self.assertEqual(by_id["r-ok"]["state"], "current")
        self.assertEqual(res["superseded_record_ids"], ["r-sup"])

    def test_missing_snapshot_or_provenance_is_unverifiable(self) -> None:
        records = [
            {"record_id": "r-no-snap", "source_refs": [{"path": "src/a.py"}]},
            {"record_id": "r-no-files", "source_snapshot_id": "s1"},
            {"record_id": "r-good", "source_snapshot_id": "s1", "source_refs": [{"path": "src/a.py"}]},
        ]
        res_no_curr = evaluate_memory_freshness(records, previous_snapshot=None, current_snapshot=None)
        self.assertEqual(res_no_curr["overall_status"], "unverifiable")
        self.assertEqual(res_no_curr["current_record_ids"], [])
        self.assertEqual(res_no_curr["unverifiable_record_ids"], ["r-good", "r-no-files", "r-no-snap"])

        res_with_curr = evaluate_memory_freshness(
            records,
            previous_snapshot=None,
            current_snapshot={"snapshot_id": "s1", "files": {"src/a.py": "h1"}},
        )
        by_id = {r["record_id"]: r for r in res_with_curr["records"]}
        self.assertEqual(by_id["r-no-snap"]["state"], "unverifiable")
        self.assertEqual(by_id["r-no-files"]["state"], "unverifiable")
        self.assertEqual(by_id["r-good"]["state"], "current")


class TestRecoverSourceRanges(unittest.TestCase):
    def test_renamed_symbol_and_shifted_range_recovery(self) -> None:
        refs = [
            {"path": "src/legacy.py", "symbol": "compute", "start_line": 10, "end_line": 25},
            {"path": "src/stable.py", "symbol": "helper", "start_line": 5, "end_line": 12},
            {"path": "src/deleted.py", "symbol": "gone_fn", "start_line": 1, "end_line": 8},
            {"path": "src/stable.py", "symbol": "missing_sym", "start_line": 20, "end_line": 30},
            {"path": "src/stable.py", "start_line": 1, "end_line": 10},  # no symbol, no fp
        ]
        symbol_map = {
            "files": {
                "src/modern.py": {"symbols": {"compute": {"start_line": 42, "end_line": 60}}},
                "src/stable.py": {"symbols": [{"name": "helper", "start_line": 5, "end_line": 12}]},
            }
        }
        res = recover_source_ranges(refs, symbol_map, renamed_map={"src/legacy.py": "src/modern.py"})
        self.assertEqual(res["counts"], {"updated": 1, "unchanged": 1, "unresolved": 3})

        upd = res["updated"][0]
        self.assertEqual(upd["previous_path"], "src/legacy.py")
        self.assertEqual(upd["path"], "src/modern.py")
        self.assertEqual(upd["symbol"], "compute")
        self.assertEqual((upd["start_line"], upd["end_line"]), (42, 60))
        self.assertTrue(upd["renamed"])

        self.assertEqual(res["unchanged"][0]["path"], "src/stable.py")
        reasons = {r["reason"] for r in res["unresolved"]}
        self.assertEqual(reasons, {"file_not_found", "symbol_not_found", "no_symbol_for_range_verification"})

    def test_missing_symbol_map_and_rename_cycle_unresolved(self) -> None:
        refs = [{"path": "src/a.py", "symbol": "fn", "start_line": 1, "end_line": 5}]
        res_none = recover_source_ranges(refs, None)
        self.assertEqual(res_none["counts"], {"updated": 0, "unchanged": 0, "unresolved": 1})
        self.assertEqual(res_none["unresolved"][0]["reason"], "symbol_map_missing")

        res_cycle = recover_source_ranges(
            refs,
            {"files": {"src/a.py": {"symbols": {"fn": {"start_line": 1, "end_line": 5}}}}},
            renamed_map={"src/a.py": "src/b.py", "src/b.py": "src/a.py"},
        )
        self.assertEqual(res_cycle["counts"]["unresolved"], 1)
        self.assertEqual(res_cycle["unresolved"][0]["reason"], "rename_cycle")


class TestClassifyTestFreshness(unittest.TestCase):
    def test_all_seven_states_covered(self) -> None:
        seen_states: set[str] = set()

        cases = [
            (
                {"status": "passed", "passed": 10, "failed": 0, "errors": 0, "snapshot_id": "s2"},
                "s2",
                (),
                "passed-current",
            ),
            (
                {"status": "passed", "passed": 10, "failed": 0, "errors": 0, "snapshot_id": "s1"},
                "s2",
                (),
                "passed-previous",
            ),
            (
                {
                    "status": "passed",
                    "passed": 10,
                    "failed": 0,
                    "errors": 0,
                    "snapshot_id": "s2",
                    "test_paths": ["tests/test_core.py"],
                },
                "s2",
                ["tests/test_core.py"],
                "potentially-affected",
            ),
            (
                {"status": "failed", "passed": 8, "failed": 2, "errors": 0, "snapshot_id": "s2"},
                "s2",
                (),
                "failed",
            ),
            (
                {"status": "skipped", "skipped": 3, "snapshot_id": "s2"},
                "s2",
                (),
                "skipped",
            ),
            (
                {"status": "not-executed", "snapshot_id": "s2"},
                "s2",
                (),
                "not-executed",
            ),
            (
                None,
                "s2",
                (),
                "unknown",
            ),
        ]

        for evidence, curr_snap, affected, expected in cases:
            out = classify_test_freshness(
                evidence,
                current_snapshot_id=curr_snap,
                affected_test_paths=affected,
            )
            self.assertEqual(out["state"], expected)
            seen_states.add(out["state"])

        self.assertEqual(seen_states, TEST_FRESHNESS_STATES)

    def test_contradictory_pass_claim_flagged_invalid_unknown(self) -> None:
        bad_cases = [
            {"status": "passed", "passed": 5, "failed": 1, "errors": 0, "snapshot_id": "s2"},
            {"status": "passed", "passed": 5, "failed": 0, "errors": 2, "snapshot_id": "s2"},
            {"status": "passed", "passed": 0, "failed": 0, "errors": 0, "snapshot_id": "s2"},
        ]
        for ev in bad_cases:
            out = classify_test_freshness(ev, current_snapshot_id="s2")
            self.assertEqual(out["state"], "unknown")
            self.assertFalse(out["valid"])
            self.assertTrue(out["invalid"])
            self.assertIn("contradictory", out["reason"])

    def test_outputs_are_strict_json_serializable(self) -> None:
        res = evaluate_memory_freshness(
            [{"record_id": "r1", "source_snapshot_id": "s1", "source_refs": [{"path": "a.py"}]}],
            previous_snapshot={"snapshot_id": "s1", "files": {"a.py": "h1"}},
            current_snapshot={"snapshot_id": "s1", "files": {"a.py": "h1"}},
        )
        encoded = json.dumps(res, sort_keys=True, allow_nan=False)
        self.assertIsInstance(encoded, str)


if __name__ == "__main__":
    unittest.main()
