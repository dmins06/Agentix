"""Isolated unit and integration tests for sync_flowmap.py (Milestone 3.6 cases)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "skills" / "agentix-flowmap" / "scripts"
VAL_DIR = ROOT / "scripts"
for _p in (str(SCRIPTS_DIR), str(VAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import flowmap_common as common
import sync_flowmap
import validate_scaffold


HUMAN_FILES = {
    ".agentix/INDEX.md": "# Project Index\n\n- [Context](PROJECT_CONTEXT.md)\n",
    ".agentix/PROJECT_CONTEXT.md": "# Project Context\n\nHuman-curated context.\n",
    ".agentix/ARCHITECTURE.mmd": "flowchart TD\nA[Core]\nB[Util]\nA --> B\n",
    ".agentix/FILE_MAP.json": json.dumps({
        "schema_version": 1,
        "project": "Demo",
        "modules": [
            {"id": "pkg", "summary": "Demo package", "paths": ["pkg/__init__.py", "pkg/core.py", "pkg/util.py"], "depends_on": []},
        ],
        "flows": [],
    }, indent=2) + "\n",
    ".agentix/STATE.json": json.dumps({
        "schema_version": 1,
        "project": "Demo",
        "phase": "phase-3",
        "review_scope": "core",
        "implemented": ["pkg"],
        "planned": [],
        "git_baseline": None,
        "freshness": "unverified",
        "updated_at": "2026-12-22",
        "validation": {"status": "not-run", "commands": [], "limitations": []},
    }, indent=2) + "\n",
    ".agentix/DECISIONS.md": "# Decisions\n\n## ADR-001\nKeep stdlib only.\n",
    ".agentix/HANDOFF.md": "# Human Handoff\n\nDo not overwrite me.\n",
}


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


def _init_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "FlowMap Test")
    _write(repo, "pkg/__init__.py", "from .core import run\n")
    _write(
        repo,
        "pkg/util.py",
        "def helper(value: int) -> int:\n    return value + 1\n",
    )
    _write(
        repo,
        "pkg/core.py",
        "from pkg.util import helper\n\ndef run(x: int) -> int:\n    return helper(x) * 2\n",
    )
    _write(
        repo,
        "tests/test_core.py",
        "from pkg.core import run\n\ndef test_run():\n    assert run(1) == 4\n",
    )
    for rel, content in HUMAN_FILES.items():
        _write(repo, rel, content)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")


def _write(repo: Path, rel: str, content: str) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _snapshot_human_contents(repo: Path) -> dict[str, str]:
    return {rel: (repo / rel).read_text(encoding="utf-8") for rel in HUMAN_FILES}


def _normalize_symbol_map(data: dict) -> dict:
    out = copy.deepcopy(data)
    out.pop("analysis_mode", None)
    stats = out.get("stats", {})
    for key in ("files_parsed", "files_reused", "files_deleted", "bytes_read"):
        stats.pop(key, None)
    return out


def _normalize_snapshot(data: dict) -> dict:
    out = copy.deepcopy(data)
    out.pop("generated_at", None)
    out.pop("sync_mode", None)
    stats = out.get("stats", {})
    for key in ("files_parsed", "files_reused", "files_deleted", "bytes_read"):
        stats.pop(key, None)
    return out


def _strip_mtimes(fps: dict) -> dict:
    return {
        path: {k: v for k, v in meta.items() if k != "mtime_ns"}
        for path, meta in sorted(fps.items())
    }


class TestSyncFlowMap(unittest.TestCase):
    def _new_repo(self) -> tempfile.TemporaryDirectory[str]:
        tmp = tempfile.TemporaryDirectory()
        _init_repo(Path(tmp.name))
        return tmp

    def test_01_first_full_rebuild_and_validation(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            human_before = _snapshot_human_contents(repo)

            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "full")
            self.assertEqual(res["fallback_reason"], "missing-snapshot")
            self.assertTrue(res["validation"]["ok"])
            self.assertTrue(res["snapshot_written"])
            self.assertFalse((repo / common.RECOVERY_MARKER_REL_PATH).exists())

            for rel in (
                common.SNAPSHOT_REL_PATH,
                common.SYMBOL_MAP_REL_PATH,
                common.DEPENDENCY_GRAPH_REL_PATH,
                common.OBSERVED_ARCH_REL_PATH,
                common.GENERATED_HANDOFF_REL_PATH,
            ):
                self.assertTrue((repo / rel).is_file(), f"missing {rel}")

            # Snapshot excludes itself from artifacts and matches exact hashes.
            snap = common.read_json_strict(repo / common.SNAPSHOT_REL_PATH)
            self.assertEqual(snap["schema_version"], 1)
            for art_meta in snap["artifacts"].values():
                self.assertNotEqual(art_meta["path"], common.SNAPSHOT_REL_PATH)
                raw = (repo / art_meta["path"]).read_bytes()
                self.assertEqual(art_meta["bytes"], len(raw))
                self.assertEqual(art_meta["sha256"], common.sha256_bytes(raw))

            # Observed Mermaid strictly passes validate_scaffold.diagram_errors().
            mmd = (repo / common.OBSERVED_ARCH_REL_PATH).read_text(encoding="utf-8")
            self.assertEqual(validate_scaffold.diagram_errors(mmd), [])

            # No absolute machine path leaked into portable artifacts.
            repo_str = str(repo.resolve())
            for rel in (
                common.SNAPSHOT_REL_PATH,
                common.SYMBOL_MAP_REL_PATH,
                common.DEPENDENCY_GRAPH_REL_PATH,
                common.OBSERVED_ARCH_REL_PATH,
                common.GENERATED_HANDOFF_REL_PATH,
            ):
                self.assertNotIn(repo_str, (repo / rel).read_text(encoding="utf-8"))

            # Human-authored maps untouched.
            self.assertEqual(_snapshot_human_contents(repo), human_before)

    def test_02_noop_incremental_skips_reparse(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            first = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(first["status"], "synced")
            snap_before = (repo / common.SNAPSHOT_REL_PATH).read_text(encoding="utf-8")

            second = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(second["status"], "up-to-date")
            self.assertEqual(second["sync_mode"], "incremental")
            self.assertEqual(second["files_parsed"], 0)
            self.assertGreater(second["files_reused"], 0)
            self.assertEqual(second["bytes_read"], 0)
            self.assertFalse(second["snapshot_written"])
            self.assertEqual(second["artifacts_written"], [])
            self.assertEqual((repo / common.SNAPSHOT_REL_PATH).read_text(encoding="utf-8"), snap_before)

            # CLI --check exits 0 when up to date.
            with contextlib.redirect_stdout(io.StringIO()):
                rc = sync_flowmap.main(["--root", str(repo), "--check", "--format", "text"])
            self.assertEqual(rc, 0)

    def test_03_single_file_modification_incremental(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")

            _write(repo, "pkg/util.py", "def helper(value: int) -> int:\n    return value + 10\n\ndef extra() -> int:\n    return 42\n")
            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "incremental")
            self.assertEqual(res["files_parsed"], 1)
            self.assertGreater(res["files_reused"], 1)
            self.assertIn("pkg/util.py", res["changes_summary"]["modified"])

            sym_map = common.read_json_strict(repo / common.SYMBOL_MAP_REL_PATH)
            names = [s["name"] for s in sym_map["files"]["pkg/util.py"]["symbols"]]
            self.assertIn("extra", names)

    def test_04_multi_file_modification_incremental(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")

            _write(repo, "pkg/util.py", "def helper(value: int) -> int:\n    return value + 2\n")
            _write(repo, "pkg/core.py", "from pkg.util import helper\n\ndef run(x: int) -> int:\n    return helper(x) * 3\n")
            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "incremental")
            self.assertEqual(res["files_parsed"], 2)
            self.assertEqual(sorted(res["changes_summary"]["modified"]), ["pkg/core.py", "pkg/util.py"])

    def test_05_file_deletion_incremental(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            _write(repo, "pkg/temp_mod.py", "def ephemeral() -> str:\n    return 'bye'\n")
            sync_flowmap.sync_flowmap(repo, mode="apply")

            (repo / "pkg/temp_mod.py").unlink()
            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "incremental")
            self.assertIn("pkg/temp_mod.py", res["changes_summary"]["deleted"])

            sym_map = common.read_json_strict(repo / common.SYMBOL_MAP_REL_PATH)
            self.assertNotIn("pkg/temp_mod.py", sym_map["files"])
            graph = common.read_json_strict(repo / common.DEPENDENCY_GRAPH_REL_PATH)
            self.assertNotIn("pkg/temp_mod.py", graph["nodes"])

    def test_06_file_rename_incremental(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")

            _git(repo, "mv", "pkg/util.py", "pkg/helpers.py")
            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "incremental")

            sym_map = common.read_json_strict(repo / common.SYMBOL_MAP_REL_PATH)
            self.assertNotIn("pkg/util.py", sym_map["files"])
            self.assertIn("pkg/helpers.py", sym_map["files"])
            # Importer core.py should be reparsed due to structural python change.
            core_imports = sym_map["files"]["pkg/core.py"]["imports"]
            self.assertTrue(any(imp["resolution"] == "unresolved" for imp in core_imports))

    def test_07_changed_import_relationships(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            _write(repo, "pkg/math_ops.py", "def scale(x: int) -> int:\n    return x * 5\n")
            sync_flowmap.sync_flowmap(repo, mode="apply")

            _write(
                repo,
                "pkg/core.py",
                "from pkg.math_ops import scale\n\ndef run(x: int) -> int:\n    return scale(x)\n",
            )
            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "incremental")

            graph = common.read_json_strict(repo / common.DEPENDENCY_GRAPH_REL_PATH)
            import_targets = {
                e["target"]
                for e in graph["edges"]
                if e["source"] == "pkg/core.py" and e["relation"] == "imports"
            }
            self.assertIn("pkg/math_ops.py", import_targets)
            self.assertNotIn("pkg/util.py", import_targets)

    def test_08_interrupted_update_recovery_marker_forces_full(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")
            _write(repo, common.RECOVERY_MARKER_REL_PATH, '{"status":"interrupted"}\n')

            # dry-run detects marker without deleting it.
            dry = sync_flowmap.sync_flowmap(repo, mode="dry-run")
            self.assertTrue(dry["recovery_needed"])
            self.assertEqual(dry["sync_mode"], "full")
            self.assertEqual(dry["fallback_reason"], "recovery-marker-detected")
            self.assertTrue((repo / common.RECOVERY_MARKER_REL_PATH).exists())

            # apply recovers with full rebuild and removes marker cleanly.
            applied = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(applied["status"], "synced")
            self.assertTrue(applied["recovery_needed"])
            self.assertEqual(applied["sync_mode"], "full")
            self.assertFalse((repo / common.RECOVERY_MARKER_REL_PATH).exists())

    def test_09_invalid_corrupt_snapshot_fallback_to_full(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")
            _write(repo, common.SNAPSHOT_REL_PATH, "{corrupt json")

            res = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res["status"], "synced")
            self.assertEqual(res["sync_mode"], "full")
            self.assertEqual(res["fallback_reason"], "corrupt-snapshot")

            # Incompatible schema_version also falls back to full.
            bad_snap = common.read_json_strict(repo / common.SNAPSHOT_REL_PATH)
            bad_snap["schema_version"] = 99
            _write(repo, common.SNAPSHOT_REL_PATH, common.dumps_deterministic(bad_snap))
            res2 = sync_flowmap.sync_flowmap(repo, mode="apply")
            self.assertEqual(res2["status"], "synced")
            self.assertEqual(res2["sync_mode"], "full")
            self.assertEqual(res2["fallback_reason"], "invalid-snapshot-schema")

    def test_10_concurrent_source_modification_abort_and_retry(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            sync_flowmap.sync_flowmap(repo, mode="apply")
            orig_snap = (repo / common.SNAPSHOT_REL_PATH).read_text(encoding="utf-8")

            # Trigger mutation on initial sync so apply enters commit path.
            _write(repo, "pkg/util.py", "def helper(value: int) -> int:\n    return value + 9\n")

            counter = {"n": 0}

            def always_mutate() -> None:
                counter["n"] += 1
                _write(repo, "pkg/race.py", f"RACE_VALUE = {counter['n']}\n")

            limits = common.FlowMapLimits(max_sync_retries=2)
            aborted = sync_flowmap.sync_flowmap(
                repo,
                mode="apply",
                limits=limits,
                _pre_commit_hook=always_mutate,
            )
            self.assertEqual(aborted["status"], "concurrent-modification-aborted")
            self.assertEqual(aborted["retries_used"], 2)
            self.assertFalse(aborted["snapshot_written"])
            self.assertEqual((repo / common.SNAPSHOT_REL_PATH).read_text(encoding="utf-8"), orig_snap)
            self.assertFalse((repo / common.RECOVERY_MARKER_REL_PATH).exists())

            # Retry success when mutation happens only once.
            once = {"done": False}

            def mutate_once() -> None:
                if not once["done"]:
                    once["done"] = True
                    _write(repo, "pkg/race_ok.py", "OK_VALUE = 1\n")

            recovered = sync_flowmap.sync_flowmap(
                repo,
                mode="apply",
                limits=limits,
                _pre_commit_hook=mutate_once,
            )
            self.assertEqual(recovered["status"], "synced")
            self.assertEqual(recovered["retries_used"], 1)
            self.assertTrue(recovered["snapshot_written"])

    def test_11_incremental_vs_full_semantic_equivalence_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as inc_tmp, tempfile.TemporaryDirectory() as full_tmp:
            inc_repo = Path(inc_tmp)
            full_repo = Path(full_tmp)
            _init_repo(inc_repo)
            _init_repo(full_repo)

            # Baseline on incremental repo.
            sync_flowmap.sync_flowmap(inc_repo, mode="apply")

            # Apply identical sequence: add + modify + rename + delete + import change.
            for repo in (inc_repo, full_repo):
                _write(repo, "pkg/added.py", "def added_fn() -> int:\n    return 7\n")
                _write(repo, "pkg/util.py", "def helper(value: int) -> int:\n    return value + 99\n")
                _git(repo, "mv", "pkg/util.py", "pkg/utils_v2.py")
                _write(
                    repo,
                    "pkg/core.py",
                    "from pkg.added import added_fn\nfrom pkg.utils_v2 import helper\n\n"
                    "def run(x: int) -> int:\n    return helper(x) + added_fn()\n",
                )
                _write(repo, "pkg/obsolete.py", "X = 1\n")
            sync_flowmap.sync_flowmap(inc_repo, mode="apply")
            for repo in (inc_repo, full_repo):
                (repo / "pkg/obsolete.py").unlink()

            inc_res = sync_flowmap.sync_flowmap(inc_repo, mode="apply")
            full_res = sync_flowmap.sync_flowmap(full_repo, mode="apply", full=True)

            self.assertEqual(inc_res["sync_mode"], "incremental")
            self.assertEqual(full_res["sync_mode"], "full")

            inc_sym = _normalize_symbol_map(common.read_json_strict(inc_repo / common.SYMBOL_MAP_REL_PATH))
            full_sym = _normalize_symbol_map(common.read_json_strict(full_repo / common.SYMBOL_MAP_REL_PATH))
            self.assertEqual(inc_sym, full_sym)

            inc_graph = common.read_json_strict(inc_repo / common.DEPENDENCY_GRAPH_REL_PATH)
            full_graph = common.read_json_strict(full_repo / common.DEPENDENCY_GRAPH_REL_PATH)
            self.assertEqual(inc_graph, full_graph)

            inc_mmd = (inc_repo / common.OBSERVED_ARCH_REL_PATH).read_text(encoding="utf-8")
            full_mmd = (full_repo / common.OBSERVED_ARCH_REL_PATH).read_text(encoding="utf-8")
            self.assertEqual(inc_mmd, full_mmd)

            inc_snap = _normalize_snapshot(common.read_json_strict(inc_repo / common.SNAPSHOT_REL_PATH))
            full_snap = _normalize_snapshot(common.read_json_strict(full_repo / common.SNAPSHOT_REL_PATH))
            # Compare deterministic structural snapshot fields directly.
            self.assertEqual(inc_snap["source_snapshot_id"], full_snap["source_snapshot_id"])
            self.assertEqual(_strip_mtimes(inc_snap["file_fingerprints"]), _strip_mtimes(full_snap["file_fingerprints"]))
            self.assertEqual(
                {k: v for k, v in inc_snap["excluded_summary"].items() if k != "generated-artifact"},
                {k: v for k, v in full_snap["excluded_summary"].items() if k != "generated-artifact"},
            )
            self.assertEqual(inc_snap["capabilities"], full_snap["capabilities"])
            self.assertEqual(inc_snap["stats"], full_snap["stats"])

            # Determinism across repeated dry-run full rebuilds.
            d1 = sync_flowmap.sync_flowmap(full_repo, mode="dry-run", full=True)
            d2 = sync_flowmap.sync_flowmap(full_repo, mode="dry-run", full=True)
            self.assertEqual(d1["change_plan"], d2["change_plan"])
            self.assertEqual(d1["source_snapshot_id"], d2["source_snapshot_id"])

    def test_12_dry_run_and_check_write_zero_files_and_preserve_human_maps(self) -> None:
        with self._new_repo() as tmp:
            repo = Path(tmp)
            human_before = _snapshot_human_contents(repo)

            dry = sync_flowmap.sync_flowmap(repo, mode="dry-run")
            self.assertEqual(dry["status"], "planned")
            self.assertEqual(dry["artifacts_written"], [])
            self.assertFalse(dry["snapshot_written"])
            self.assertFalse((repo / ".agentix" / "snapshots").exists())
            self.assertFalse((repo / ".agentix" / "generated").exists())

            chk = sync_flowmap.sync_flowmap(repo, mode="check")
            self.assertEqual(chk["status"], "planned")
            self.assertFalse((repo / ".agentix" / "snapshots").exists())
            self.assertFalse((repo / ".agentix" / "generated").exists())

            # CLI --check returns exit code 1 when out of date.
            with contextlib.redirect_stdout(io.StringIO()):
                rc = sync_flowmap.main(["--root", str(repo), "--check", "--format", "json"])
            self.assertEqual(rc, 1)

            self.assertEqual(_snapshot_human_contents(repo), human_before)


if __name__ == "__main__":
    unittest.main()
