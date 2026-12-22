"""Isolated unit tests for detect_drift.py (strictly read-only)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import detect_drift
import flowmap_common as common
import sync_flowmap


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        shell=False,
        timeout=15,
    )
    return proc.stdout.strip()


def _write(repo: Path, rel: str, content: str) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _make_repo(repo: Path) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Drift Test")
    _write(repo, "pkg/__init__.py", "")
    _write(repo, "pkg/alpha.py", "def alpha() -> int:\n    return 1\n")
    _write(repo, "pkg/beta.py", "from pkg.alpha import alpha\n\ndef beta() -> int:\n    return alpha()\n")
    _write(repo, ".agentix/flows/main.mmd", "flowchart TD\nA[Alpha]\nB[Beta]\nA --> B\n")
    _write(repo, ".agentix/ARCHITECTURE.mmd", "flowchart TD\nA[Alpha]\nB[Beta]\nA --> B\n")
    _write(repo, ".agentix/INDEX.md", "# Index\n\n- [Architecture](ARCHITECTURE.mmd)\n")
    _write(
        repo,
        ".agentix/FILE_MAP.json",
        json.dumps({
            "schema_version": 1,
            "project": "DriftDemo",
            "modules": [
                {"id": "pkg", "summary": "Pkg", "paths": ["pkg/__init__.py", "pkg/alpha.py", "pkg/beta.py"], "depends_on": []},
            ],
            "flows": [
                {"id": "main", "path": ".agentix/flows/main.mmd", "modules": ["pkg"]},
            ],
        }, indent=2) + "\n",
    )
    _write(repo, ".agentix/STATE.json", json.dumps({
        "schema_version": 1,
        "project": "DriftDemo",
        "phase": "phase-3",
        "review_scope": "pkg",
        "implemented": ["pkg"],
        "planned": [],
        "git_baseline": None,
        "freshness": "unverified",
        "updated_at": "2026-12-22",
        "validation": {"status": "not-run", "commands": [], "limitations": []},
    }, indent=2) + "\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")

    # Align STATE.json git_baseline with HEAD so baseline repo is clean.
    state = common.read_json_strict(repo / ".agentix/STATE.json")
    state["git_baseline"] = head
    _write(repo, ".agentix/STATE.json", common.dumps_deterministic(state))
    sync_flowmap.sync_flowmap(repo, mode="apply")
    return head


class TestDetectDrift(unittest.TestCase):
    def test_clean_baseline_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            before_files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file())
            report = detect_drift.detect_drift(repo)
            after_files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file())

            self.assertEqual(report["status"], "clean")
            self.assertEqual(report["findings"], [])
            self.assertEqual(report["summary"]["total"], 0)
            self.assertTrue(report["human_artifacts_preserved"])
            self.assertEqual(before_files, after_files)
            self.assertTrue(report["limitations"])

    def test_missing_baseline_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _write(repo, "pkg/a.py", "def f():\n    return 1\n")
            report = detect_drift.detect_drift(repo)
            self.assertEqual(report["status"], "missing-baseline")
            snap_findings = [f for f in report["findings"] if f["category"] == "snapshot"]
            self.assertTrue(any(f["auto_fix_eligible"] for f in snap_findings))

    def test_file_map_missing_refs_invalid_flow_and_unmapped_unit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            _write(repo, "extra_pkg/mod.py", "X = 1\n")
            fmap = common.read_json_strict(repo / ".agentix/FILE_MAP.json")
            fmap["modules"][0]["paths"].append("pkg/nonexistent.py")
            fmap["flows"].append({"id": "bad", "path": ".agentix/flows/missing.mmd", "modules": ["pkg"]})
            _write(repo, ".agentix/FILE_MAP.json", common.dumps_deterministic(fmap))
            sync_flowmap.sync_flowmap(repo, mode="apply")

            report = detect_drift.detect_drift(repo)
            self.assertEqual(report["status"], "drift-detected")
            fmap_findings = [f for f in report["findings"] if f["artifact"] == ".agentix/FILE_MAP.json"]
            self.assertTrue(any(f["category"] == "reference" and f["severity"] == "error" and "nonexistent" in f["evidence"] for f in fmap_findings))
            self.assertTrue(any(f["category"] == "reference" and f["severity"] == "error" and "missing.mmd" in f["evidence"] for f in fmap_findings))
            self.assertTrue(any(f["category"] == "structural" and f["severity"] == "informational" and "extra_pkg" in f["message"] for f in fmap_findings))
            # Human-authored FILE_MAP findings must never be auto-fix eligible.
            self.assertTrue(all(f["auto_fix_eligible"] is False for f in fmap_findings))

    def test_index_broken_link_and_arch_mermaid_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            _write(repo, ".agentix/INDEX.md", "# Index\n\n- [Missing](DOES_NOT_EXIST.md)\n")
            _write(repo, ".agentix/ARCHITECTURE.mmd", "graph LR\nA[bad[nested]]\n")
            sync_flowmap.sync_flowmap(repo, mode="apply")

            report = detect_drift.detect_drift(repo)
            idx = [f for f in report["findings"] if f["artifact"] == ".agentix/INDEX.md"]
            arch = [f for f in report["findings"] if f["artifact"] == ".agentix/ARCHITECTURE.mmd"]
            self.assertTrue(any(f["category"] == "reference" and f["severity"] == "error" for f in idx))
            self.assertTrue(any(f["category"] == "structural" and f["severity"] == "warning" for f in arch))
            self.assertTrue(all(not f["auto_fix_eligible"] for f in idx + arch))

    def test_state_git_baseline_and_passed_without_snapshot_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            state = common.read_json_strict(repo / ".agentix/STATE.json")
            state["git_baseline"] = "0" * 40
            state["validation"] = {"status": "passed", "commands": ["python3 -m unittest"], "limitations": []}
            _write(repo, ".agentix/STATE.json", common.dumps_deterministic(state))
            sync_flowmap.sync_flowmap(repo, mode="apply")

            report = detect_drift.detect_drift(repo)
            st = [f for f in report["findings"] if f["artifact"] == ".agentix/STATE.json"]
            self.assertTrue(any(f["category"] == "state" and f["severity"] == "warning" for f in st))
            self.assertTrue(any(f["category"] == "state" and f["severity"] == "informational" for f in st))
            self.assertTrue(all(not f["auto_fix_eligible"] for f in st))

    def test_symbol_ranges_and_parse_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            _write(repo, "pkg/broken.py", "def oops(:\n    pass\n")
            sync_flowmap.sync_flowmap(repo, mode="apply")

            # Inject invalid symbol ranges in memory via symbol_map argument.
            sym_map = common.read_json_strict(repo / common.SYMBOL_MAP_REL_PATH)
            sym_map["files"]["pkg/alpha.py"]["symbols"].append({
                "symbol_id": "bad1",
                "qualified_name": "alpha.inverted",
                "name": "inverted",
                "kind": "function",
                "path": "pkg/alpha.py",
                "parent": None,
                "start_line": 5,
                "end_line": 2,
                "signature": "def inverted()",
                "decorators": [],
                "visibility": "public",
                "source_sha256": "0" * 64,
            })
            sym_map["files"]["pkg/alpha.py"]["symbols"].append({
                "symbol_id": "bad2",
                "qualified_name": "alpha.overflow",
                "name": "overflow",
                "kind": "function",
                "path": "pkg/alpha.py",
                "parent": None,
                "start_line": 1,
                "end_line": 99,
                "signature": "def overflow()",
                "decorators": [],
                "visibility": "public",
                "source_sha256": "0" * 64,
            })

            report = detect_drift.detect_drift(repo, symbol_map=sym_map)
            sym_findings = [f for f in report["findings"] if f["category"] == "symbol"]
            self.assertTrue(any(f["severity"] == "warning" and "parse error" in f["message"].lower() for f in sym_findings))
            self.assertTrue(any(f["severity"] == "error" and "invalid line range" in f["message"] and f["auto_fix_eligible"] for f in sym_findings))
            self.assertTrue(any(f["severity"] == "error" and "exceeds actual file length" in f["message"] and f["auto_fix_eligible"] for f in sym_findings))

    def test_dependency_unresolved_and_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            _write(repo, "pkg/alpha.py", "from pkg.beta import beta\nfrom .nonexistent_mod import nope\n\ndef alpha() -> int:\n    return 1\n")
            sync_flowmap.sync_flowmap(repo, mode="apply")

            report = detect_drift.detect_drift(repo)
            dep_findings = [f for f in report["findings"] if f["category"] == "dependency"]
            self.assertTrue(any(f["severity"] == "warning" and "Unresolved import" in f["message"] for f in dep_findings))
            self.assertTrue(any(f["severity"] == "informational" and "Circular import" in f["message"] for f in dep_findings))

    def test_stale_snapshot_tampered_artifact_and_bad_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)

            # Tamper with generated artifact.
            _write(repo, common.OBSERVED_ARCH_REL_PATH, "flowchart TD\nX[Tampered]\nY[Node]\nX --> Y\n")
            # Modify source file to make snapshot stale.
            _write(repo, "pkg/alpha.py", "def alpha() -> int:\n    return 999\n")

            report = detect_drift.detect_drift(repo)
            snap_findings = [f for f in report["findings"] if f["category"] == "snapshot"]
            self.assertTrue(any("source_snapshot_id" in f["message"] and f["auto_fix_eligible"] for f in snap_findings))
            self.assertTrue(any("SHA-256" in f["message"] and f["auto_fix_eligible"] for f in snap_findings))

            # Incompatible schema_version.
            bad_snap = common.read_json_strict(repo / common.SNAPSHOT_REL_PATH)
            bad_snap["schema_version"] = 2
            report2 = detect_drift.detect_drift(repo, snapshot=bad_snap)
            self.assertTrue(any(f["category"] == "snapshot" and f["severity"] == "error" and f["auto_fix_eligible"] for f in report2["findings"]))

    def test_cli_json_and_text_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            out1 = io.StringIO()
            with contextlib.redirect_stdout(out1):
                rc = detect_drift.main(["--root", str(repo), "--format", "text"])
            self.assertEqual(rc, 0)
            self.assertIn("status: clean", out1.getvalue())

            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                rc2 = detect_drift.main(["--root", str(repo), "--format", "json"])
            self.assertEqual(rc2, 0)
            parsed = json.loads(out2.getvalue())
            self.assertEqual(parsed["status"], "clean")


if __name__ == "__main__":
    unittest.main()
