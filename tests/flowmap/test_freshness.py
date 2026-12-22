"""Unit tests for FlowMap read-only freshness checking (Milestone 3.1)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from change_detector import inspect_git
from check_freshness import check_freshness, main as freshness_main
from file_fingerprint import compute_source_snapshot_id, scan_repository
from flowmap_common import (
    DEPENDENCY_GRAPH_REL_PATH,
    FlowMapLimits,
    GENERATOR_VERSION,
    OBSERVED_ARCH_REL_PATH,
    SCHEMA_VERSION,
    SNAPSHOT_REL_PATH,
    SYMBOL_MAP_REL_PATH,
    atomic_write_text,
    dumps_deterministic,
    repository_id,
    sha256_text,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, *, initial_commit: bool = True) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "FlowMap Test")
    _git(repo, "config", "user.email", "flowmap-test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    if initial_commit:
        (repo / "src").mkdir(parents=True, exist_ok=True)
        (repo / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
        (repo / "src" / "util.py").write_text("VALUE = 42\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "initial commit")


def _write_snapshot(repo: Path, *, override_artifacts: dict | None = None) -> dict:
    """Write a valid Snapshot v1 and generated artifacts matching current repo state."""
    scan = scan_repository(repo, include_generated=False)
    snap_id = compute_source_snapshot_id(scan["fingerprints"])
    git_info = inspect_git(repo)

    artifacts: dict[str, dict] = {}
    if override_artifacts is None:
        symbol_map = dumps_deterministic({"schema_version": 1, "symbols": []})
        dep_graph = dumps_deterministic({"schema_version": 1, "nodes": [], "edges": []})
        arch_mmd = "flowchart TD\nA[App]\n"
        artifacts["symbol_map"] = atomic_write_text(repo, SYMBOL_MAP_REL_PATH, symbol_map)
        artifacts["dependency_graph"] = atomic_write_text(repo, DEPENDENCY_GRAPH_REL_PATH, dep_graph)
        artifacts["observed_architecture"] = atomic_write_text(repo, OBSERVED_ARCH_REL_PATH, arch_mmd)
    else:
        artifacts = override_artifacts

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "repository_id": repository_id(repo),
        "source_snapshot_id": snap_id,
        "generated_at": "2026-12-22T00:00:00Z",
        "generation_status": "complete",
        "sync_mode": "full",
        "git": {
            "is_git_repo": git_info["is_git_repo"],
            "head": git_info["head"],
            "branch": git_info["branch"],
            "detached": git_info["detached"],
            "unborn": git_info["unborn"],
            "dirty": git_info["dirty"],
        },
        "file_fingerprints": scan["fingerprints"],
        "excluded_summary": scan["excluded_summary"],
        "artifacts": artifacts,
        "capabilities": git_info["capabilities"],
        "limitations": git_info["limitations"],
        "stats": {
            "files_enumerated": scan["files_enumerated"],
            "files_hashed": scan["files_hashed"],
            "bytes_read": scan["bytes_read"],
            "truncated": scan["truncated"],
        },
    }
    atomic_write_text(repo, SNAPSHOT_REL_PATH, dumps_deterministic(snapshot))
    return snapshot


def _tree_signature(root: Path) -> list[tuple[str, str]]:
    """Capture sorted (rel_path, sha256) of all files outside .git for read-only assertions."""
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel == ".git" or rel.startswith(".git/"):
            continue
        if path.is_file() and not path.is_symlink():
            entries.append((rel, sha256_text(path.read_text(encoding="utf-8", errors="surrogateescape"))))
    return entries


class TestFreshness(unittest.TestCase):
    def test_clean_repo_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "sample-repo"
            repo.mkdir()
            _init_git_repo(repo)
            snap = _write_snapshot(repo)

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "fresh")
            self.assertEqual(report["source_freshness"], "fresh")
            self.assertEqual(report["generated_map_integrity"], "valid")
            self.assertEqual(report["recorded_head"], snap["git"]["head"])
            self.assertEqual(report["current_head"], snap["git"]["head"])
            self.assertEqual(report["recorded_snapshot_id"], report["current_snapshot_id"])
            self.assertEqual(report["missing_artifacts"], [])
            self.assertEqual(report["artifact_mismatches"], [])
            self.assertFalse(report["git"]["dirty"])
            self.assertEqual(report["git"]["git_root"], ".")
            self.assertNotIn(str(repo.resolve()), dumps_deterministic(report))

    def test_dirty_working_tree_matching_snapshot_is_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "dirty-fresh"
            repo.mkdir()
            _init_git_repo(repo)
            (repo / "src" / "app.py").write_text("def run():\n    return 99\n", encoding="utf-8")
            _write_snapshot(repo)

            report = check_freshness(repo)
            self.assertTrue(report["git"]["dirty"])
            self.assertEqual(report["freshness_status"], "fresh")
            self.assertEqual(report["source_freshness"], "fresh")
            self.assertTrue(any("uncommitted" in r.lower() for r in report["reasons"]))

    def test_staged_change_is_stale_head_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "staged"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            (repo / "src" / "app.py").write_text("def run():\n    return 2\n", encoding="utf-8")
            _git(repo, "add", "src/app.py")

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "stale")
            self.assertEqual(report["source_freshness"], "stale")
            self.assertEqual(report["changed_summary"]["modified"], ["src/app.py"])
            self.assertTrue(any("HEAD unchanged but file contents changed" in r for r in report["reasons"]))

    def test_unstaged_change_is_stale_head_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "unstaged"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            (repo / "src" / "util.py").write_text("VALUE = 100\n", encoding="utf-8")

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "stale")
            self.assertEqual(report["changed_summary"]["modified"], ["src/util.py"])
            self.assertTrue(any("HEAD unchanged but file contents changed" in r for r in report["reasons"]))

    def test_untracked_file_is_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "untracked"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            (repo / "src" / "new_mod.py").write_text("X = 1\n", encoding="utf-8")

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "stale")
            self.assertEqual(report["changed_summary"]["added"], ["src/new_mod.py"])

    def test_deleted_file_is_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "deleted"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            (repo / "src" / "util.py").unlink()

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "stale")
            self.assertEqual(report["changed_summary"]["deleted"], ["src/util.py"])

    def test_renamed_file_is_stale_and_inferred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "renamed"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            _git(repo, "mv", "src/util.py", "src/constants.py")

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "stale")
            self.assertEqual(report["changed_summary"]["renamed_count"], 1)
            ren = report["changed_summary"]["renamed"][0]
            self.assertEqual(ren["from"], "src/util.py")
            self.assertEqual(ren["to"], "src/constants.py")

    def test_detached_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "detached"
            repo.mkdir()
            _init_git_repo(repo)
            head = _git(repo, "rev-parse", "HEAD")
            _git(repo, "checkout", "--detach", head)
            _write_snapshot(repo)

            report = check_freshness(repo)
            self.assertTrue(report["git"]["detached"])
            self.assertIsNone(report["git"]["branch"])
            self.assertEqual(report["git"]["head"], head)
            self.assertEqual(report["freshness_status"], "fresh")

            (repo / "src" / "app.py").write_text("def run():\n    return 5\n", encoding="utf-8")
            stale_report = check_freshness(repo)
            self.assertEqual(stale_report["freshness_status"], "stale")
            self.assertTrue(stale_report["git"]["detached"])

    def test_unborn_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "unborn"
            repo.mkdir()
            _init_git_repo(repo, initial_commit=False)
            (repo / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            _write_snapshot(repo)

            report = check_freshness(repo)
            self.assertTrue(report["git"]["is_git_repo"])
            self.assertTrue(report["git"]["unborn"])
            self.assertIsNone(report["git"]["head"])
            self.assertEqual(report["freshness_status"], "fresh")

            (repo / "hello.py").write_text("print('bye')\n", encoding="utf-8")
            stale = check_freshness(repo)
            self.assertEqual(stale["freshness_status"], "stale")
            self.assertTrue(any("HEAD unchanged but file contents changed" in r for r in stale["reasons"]))

    def test_missing_git_metadata_filesystem_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "non-git"
            repo.mkdir()
            (repo / "main.py").write_text("def main():\n    pass\n", encoding="utf-8")
            _write_snapshot(repo)

            report = check_freshness(repo)
            self.assertFalse(report["git"]["is_git_repo"])
            self.assertIsNone(report["git"]["head"])
            self.assertEqual(report["freshness_status"], "fresh")

            (repo / "main.py").write_text("def main():\n    return 1\n", encoding="utf-8")
            stale = check_freshness(repo)
            self.assertEqual(stale["freshness_status"], "stale")

            # Also simulate deleted .git directory.
            repo2 = Path(tmp) / "deleted-git"
            repo2.mkdir()
            _init_git_repo(repo2)
            _write_snapshot(repo2)
            shutil.rmtree(repo2 / ".git")
            report2 = check_freshness(repo2)
            self.assertFalse(report2["git"]["is_git_repo"])
            self.assertEqual(report2["freshness_status"], "fresh")

    def test_missing_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "no-map"
            repo.mkdir()
            _init_git_repo(repo)

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "missing-map")
            self.assertEqual(report["source_freshness"], "missing")
            self.assertEqual(report["generated_map_integrity"], "missing")
            self.assertIsNone(report["recorded_snapshot_id"])
            self.assertIsNotNone(report["current_snapshot_id"])
            self.assertIn(SNAPSHOT_REL_PATH, report["missing_artifacts"])

    def test_invalid_and_incompatible_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "bad-snap"
            repo.mkdir()
            _init_git_repo(repo)

            # Corrupt JSON
            atomic_write_text(repo, SNAPSHOT_REL_PATH, "{not valid json\n")
            self.assertEqual(check_freshness(repo)["freshness_status"], "incompatible-map")

            # Duplicate JSON key rejected strictly
            atomic_write_text(repo, SNAPSHOT_REL_PATH, '{"schema_version": 1, "schema_version": 1}\n')
            self.assertEqual(check_freshness(repo)["freshness_status"], "incompatible-map")

            # Wrong schema version
            snap = _write_snapshot(repo)
            snap["schema_version"] = 99
            atomic_write_text(repo, SNAPSHOT_REL_PATH, dumps_deterministic(snap))
            bad_ver = check_freshness(repo)
            self.assertEqual(bad_ver["freshness_status"], "incompatible-map")
            self.assertTrue(any("schema_version" in r for r in bad_ver["reasons"]))

            # Missing required field
            del snap["artifacts"]
            snap["schema_version"] = 1
            atomic_write_text(repo, SNAPSHOT_REL_PATH, dumps_deterministic(snap))
            self.assertEqual(check_freshness(repo)["freshness_status"], "incompatible-map")

    def test_head_changed_but_source_content_unchanged_is_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "head-moved"
            repo.mkdir()
            _init_git_repo(repo)
            old_head = _git(repo, "rev-parse", "HEAD")
            _write_snapshot(repo)

            _git(repo, "commit", "--allow-empty", "-m", "empty bump")
            new_head = _git(repo, "rev-parse", "HEAD")
            self.assertNotEqual(old_head, new_head)

            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "fresh")
            self.assertEqual(report["recorded_head"], old_head)
            self.assertEqual(report["current_head"], new_head)
            self.assertEqual(report["recorded_snapshot_id"], report["current_snapshot_id"])
            self.assertTrue(any("HEAD changed" in r and "matches" in r for r in report["reasons"]))

    def test_artifact_tampered_and_missing_are_partially_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "tampered"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            # Tamper with artifact
            (repo / SYMBOL_MAP_REL_PATH).write_text('{"schema_version": 1, "symbols": ["hacked"]}\n', encoding="utf-8")
            report = check_freshness(repo)
            self.assertEqual(report["freshness_status"], "partially-stale")
            self.assertEqual(report["source_freshness"], "fresh")
            self.assertEqual(report["generated_map_integrity"], "tampered")
            self.assertIn(SYMBOL_MAP_REL_PATH, report["artifact_mismatches"])

            # Delete artifact
            (repo / SYMBOL_MAP_REL_PATH).unlink()
            missing_report = check_freshness(repo)
            self.assertEqual(missing_report["freshness_status"], "partially-stale")
            self.assertEqual(missing_report["generated_map_integrity"], "missing")
            self.assertIn(SYMBOL_MAP_REL_PATH, missing_report["missing_artifacts"])

    def test_read_only_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "ro-check"
            repo.mkdir()
            _init_git_repo(repo)

            # Missing map check must not create .agentix/
            before_missing = _tree_signature(repo)
            res_missing = check_freshness(repo)
            after_missing = _tree_signature(repo)
            self.assertEqual(res_missing["freshness_status"], "missing-map")
            self.assertEqual(before_missing, after_missing)
            self.assertFalse((repo / ".agentix").exists())

            # Fresh check must not mutate anything
            _write_snapshot(repo)
            before_fresh = _tree_signature(repo)
            res_fresh = check_freshness(repo)
            after_fresh = _tree_signature(repo)
            self.assertEqual(res_fresh["freshness_status"], "fresh")
            self.assertEqual(before_fresh, after_fresh)

            # Stale check must not mutate anything
            (repo / "src" / "app.py").write_text("changed = True\n", encoding="utf-8")
            before_stale = _tree_signature(repo)
            res_stale = check_freshness(repo)
            after_stale = _tree_signature(repo)
            self.assertEqual(res_stale["freshness_status"], "stale")
            self.assertEqual(before_stale, after_stale)

    def test_truncated_scan_and_missing_root_return_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "truncated"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            report = check_freshness(repo, limits=FlowMapLimits(max_files=1))
            self.assertEqual(report["freshness_status"], "unknown")
            self.assertEqual(report["source_freshness"], "unknown")

            nonexistent = Path(tmp) / "does-not-exist"
            missing_root = check_freshness(nonexistent)
            self.assertEqual(missing_root["freshness_status"], "unknown")

    def test_project_state_freshness_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "state-check"
            repo.mkdir()
            _init_git_repo(repo)
            head = _git(repo, "rev-parse", "HEAD")
            _write_snapshot(repo)

            self.assertEqual(check_freshness(repo)["project_state_freshness"], "missing")

            state_path = repo / ".agentix" / "STATE.json"
            state_path.write_text(dumps_deterministic({"git_baseline": None}), encoding="utf-8")
            self.assertEqual(check_freshness(repo)["project_state_freshness"], "unverified")

            state_path.write_text(dumps_deterministic({"git_baseline": head}), encoding="utf-8")
            self.assertEqual(check_freshness(repo)["project_state_freshness"], "aligned")

            state_path.write_text(dumps_deterministic({"git_baseline": "0" * 40}), encoding="utf-8")
            self.assertEqual(check_freshness(repo)["project_state_freshness"], "drifted")

            state_path.write_text("{bad json", encoding="utf-8")
            self.assertEqual(check_freshness(repo)["project_state_freshness"], "invalid")

    def test_cli_json_and_text_and_direct_script_invocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "cli-repo"
            repo.mkdir()
            _init_git_repo(repo)
            _write_snapshot(repo)

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = freshness_main(["--root", str(repo), "--format", "json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["freshness_status"], "fresh")

            buf_text = io.StringIO()
            with redirect_stdout(buf_text):
                rc_text = freshness_main(["--root", str(repo), "--format", "text"])
            self.assertEqual(rc_text, 0)
            self.assertIn("FlowMap Freshness: fresh", buf_text.getvalue())

            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_freshness.py"), "--root", str(repo), "--format", "json"],
                capture_output=True,
                text=True,
                check=True,
                shell=False,
            )
            direct_parsed = json.loads(proc.stdout)
            self.assertEqual(direct_parsed["freshness_status"], "fresh")


if __name__ == "__main__":
    unittest.main()
