"""Unit tests for Agentix FlowMap impact_analyzer.py."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dependency_graph as dg
import flowmap_common as common
import impact_analyzer as ia
import symbol_mapper as sm


def _build_repo(base: Path, files: dict[str, str]) -> dict:
    for rel_path, content in files.items():
        target = base / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    fps = sm._scan_repo_fingerprints(base)
    return sm.map_symbols(base, fps)


def _empty_changes(**overrides) -> dict:
    data = {
        "changed_paths": [],
        "deleted_paths": [],
        "renamed": [],
        "config_changes": [],
        "since_snapshot": {
            "added": [],
            "modified": [],
            "deleted": [],
            "renamed_inferred": [],
        },
    }
    data.update(overrides)
    return data


def _assert_report_shape(tc: unittest.TestCase, report: dict) -> None:
    expected = {
        "changed_files",
        "deleted_files",
        "renamed_files",
        "config_changes",
        "changed_symbols",
        "direct_impact",
        "transitive_impact",
        "candidate_tests",
        "candidate_docs",
        "unresolved_relationships",
        "confidence_summary",
        "recommended_next_action",
        "limitations",
    }
    tc.assertEqual(set(report.keys()), expected)
    tc.assertEqual(
        set(report["changed_symbols"].keys()),
        {
            "added",
            "removed",
            "modified",
            "renamed",
            "signature_changes",
            "inheritance_changes",
            "export_changes",
            "import_changes",
        },
    )
    tc.assertEqual(
        set(report["confidence_summary"].keys()),
        {"confirmed", "likely", "possible", "unknown"},
    )
    tc.assertIsInstance(report["recommended_next_action"], str)
    tc.assertTrue(report["recommended_next_action"])
    tc.assertIsInstance(report["limitations"], list)
    tc.assertTrue(report["limitations"])
    # Strict JSON determinism check.
    serialized = common.dumps_deterministic(report)
    tc.assertEqual(json.loads(serialized), report)


class TestImpactAnalyzer(unittest.TestCase):
    def test_changed_function_signature_inheritance_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev_files = {
                "pkg/__init__.py": "",
                "pkg/base.py": (
                    "__all__ = ['compute', 'Worker']\n"
                    "\n"
                    "class ParentA:\n"
                    "    pass\n"
                    "\n"
                    "class ParentB:\n"
                    "    pass\n"
                    "\n"
                    "class Worker(ParentA):\n"
                    "    pass\n"
                    "\n"
                    "def compute(x: int) -> int:\n"
                    "    return x + 1\n"
                    "\n"
                    "def helper() -> int:\n"
                    "    return 1\n"
                ),
                "pkg/mid.py": "from pkg.base import compute\n\ndef run_mid(x: int) -> int:\n    return compute(x)\n",
                "pkg/top.py": "from pkg.mid import run_mid\n\ndef run_top(x: int) -> int:\n    return run_mid(x)\n",
                "tests/test_mid.py": "from pkg.mid import run_mid\n\ndef test_mid():\n    assert run_mid(1) == 2\n",
                "tests/test_top.py": "from pkg.top import run_top\n\ndef test_top():\n    assert run_top(1) == 2\n",
                "tests/test_base.py": "def test_naming_convention():\n    assert True\n",
                "docs/base.md": "# Base\n\nRef [base](../pkg/base.py).\n",
            }
            prev_sym = _build_repo(base, prev_files)

            # Mutate base.py: change compute signature, Worker inheritance, helper body, __all__ exports, and imports.
            (base / "pkg/base.py").write_text(
                "import json\n"
                "\n"
                "__all__ = ['compute', 'helper']\n"
                "\n"
                "class ParentA:\n"
                "    pass\n"
                "\n"
                "class ParentB:\n"
                "    pass\n"
                "\n"
                "class Worker(ParentB):\n"
                "    pass\n"
                "\n"
                "def compute(x: int, scale: int = 1) -> int:\n"
                "    return x * scale\n"
                "\n"
                "def helper() -> int:\n"
                "    y = 2\n"
                "    return y\n",
                encoding="utf-8",
            )
            curr_sym = sm.map_symbols(base, sm._scan_repo_fingerprints(base))
            graph = dg.build_dependency_graph(curr_sym)
            changes = _empty_changes(changed_paths=["pkg/base.py"])

            report = ia.analyze_impact(prev_sym, curr_sym, graph, changes)
            _assert_report_shape(self, report)

            cs = report["changed_symbols"]
            self.assertIn("compute", [s["qualified_name"] for s in cs["signature_changes"]])
            self.assertEqual([s["qualified_name"] for s in cs["inheritance_changes"]], ["Worker"])
            mod_names = {s["qualified_name"]: s["reason"] for s in cs["modified"]}
            self.assertIn("compute", mod_names)
            self.assertIn("Worker", mod_names)
            self.assertEqual(mod_names["helper"], "implementation-changed")

            self.assertEqual(cs["export_changes"], [{"path": "pkg/base.py", "added": ["helper"], "removed": ["Worker"]}])
            self.assertEqual(cs["import_changes"], [{"path": "pkg/base.py", "added": ["import json"], "removed": []}])

            direct_ids = {item["node_id"] for item in report["direct_impact"]}
            self.assertIn("pkg/mid.py", direct_ids)
            self.assertIn("docs/base.md", direct_ids)

            trans_ids = {item["node_id"]: item for item in report["transitive_impact"]}
            self.assertIn("pkg/top.py", trans_ids)
            self.assertEqual(trans_ids["pkg/top.py"]["depth"], 2)
            self.assertEqual(trans_ids["pkg/top.py"]["confidence"], "likely")
            self.assertIn("tests/test_mid.py", trans_ids)

            tests_by_path = {t["path"]: t["confidence"] for t in report["candidate_tests"]}
            self.assertEqual(tests_by_path["tests/test_base.py"], "possible")
            self.assertEqual(tests_by_path["tests/test_mid.py"], "likely")
            self.assertEqual(tests_by_path["tests/test_top.py"], "likely")

            docs_by_path = {d["path"]: d["confidence"] for d in report["candidate_docs"]}
            self.assertEqual(docs_by_path["docs/base.md"], "likely")

    def test_confirmed_direct_test_and_indirect_impact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev_sym = _build_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/leaf.py": "def val(): return 1\n",
                    "pkg/caller.py": "from pkg.leaf import val\n",
                    "tests/test_leaf.py": "from pkg.leaf import val\n\ndef test_val(): assert val() == 1\n",
                    "tests/test_caller.py": "from pkg.caller import val\n\ndef test_c(): assert val() == 1\n",
                },
            )
            (base / "pkg/leaf.py").write_text("def val():\n    return 2\n", encoding="utf-8")
            curr_sym = sm.map_symbols(base, sm._scan_repo_fingerprints(base))
            graph = dg.build_dependency_graph(curr_sym)
            report = ia.analyze_impact(prev_sym, curr_sym, graph, _empty_changes(changed_paths=["pkg/leaf.py"]))
            _assert_report_shape(self, report)

            tests_by_path = {t["path"]: t["confidence"] for t in report["candidate_tests"]}
            self.assertEqual(tests_by_path["tests/test_leaf.py"], "confirmed")
            self.assertEqual(tests_by_path["tests/test_caller.py"], "likely")

    def test_removed_module_and_unresolved_impact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev_sym = _build_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/obsolete.py": "def old_fn() -> int:\n    return 42\n",
                    "pkg/consumer.py": "from pkg.obsolete import old_fn\n",
                },
            )
            (base / "pkg/obsolete.py").unlink()
            curr_sym = sm.map_symbols(base, sm._scan_repo_fingerprints(base))
            graph = dg.build_dependency_graph(curr_sym)
            changes = _empty_changes(deleted_paths=["pkg/obsolete.py"])

            report = ia.analyze_impact(prev_sym, curr_sym, graph, changes)
            _assert_report_shape(self, report)

            self.assertEqual(report["deleted_files"], ["pkg/obsolete.py"])
            removed_names = [s["qualified_name"] for s in report["changed_symbols"]["removed"]]
            self.assertIn("old_fn", removed_names)
            self.assertTrue(len(report["unresolved_relationships"]) >= 1)
            self.assertGreaterEqual(report["confidence_summary"]["unknown"], 1)
            self.assertIn("full regression gate", report["recommended_next_action"].lower())

    def test_config_change_impact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev_sym = _build_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/config.json": '{"timeout": 5}\n',
                    "pkg/worker.py": "def run(): return True\n",
                    "tests/test_worker.py": "from pkg.worker import run\n",
                },
            )
            file_map = {
                "schema_version": 1,
                "project": "Demo",
                "modules": [
                    {
                        "id": "worker",
                        "summary": "Worker module",
                        "paths": ["pkg/config.json", "pkg/worker.py"],
                        "depends_on": [],
                    }
                ],
                "flows": [],
            }
            (base / "pkg/config.json").write_text('{"timeout": 10, "retries": 2}\n', encoding="utf-8")
            curr_sym = sm.map_symbols(base, sm._scan_repo_fingerprints(base))
            graph = dg.build_dependency_graph(curr_sym, file_map=file_map)
            changes = _empty_changes(
                changed_paths=["pkg/config.json"],
                config_changes=["pkg/config.json"],
            )
            report = ia.analyze_impact(prev_sym, curr_sym, graph, changes, current_file_map=file_map)
            _assert_report_shape(self, report)

            self.assertEqual(report["config_changes"], ["pkg/config.json"])
            direct_ids = {item["node_id"] for item in report["direct_impact"]}
            self.assertIn("module:worker", direct_ids)
            self.assertIn("full regression gate", report["recommended_next_action"].lower())

    def test_renamed_symbol_inference_by_file_rename_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prev_sym = _build_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/old_mod.py": "def stable_fn(x: int) -> int:\n    return x\n",
                    "pkg/same.py": "def alpha(a: int, b: str) -> bool:\n    return bool(a and b)\n",
                },
            )
            # 1) File rename old_mod.py -> new_mod.py with same function.
            (base / "pkg/old_mod.py").unlink()
            (base / "pkg/new_mod.py").write_text("def stable_fn(x: int) -> int:\n    return x\n", encoding="utf-8")
            # 2) Same-file function rename preserving normalized signature.
            (base / "pkg/same.py").write_text("def beta(a: int, b: str) -> bool:\n    return bool(a and b)\n", encoding="utf-8")

            curr_sym = sm.map_symbols(base, sm._scan_repo_fingerprints(base))
            # Force exact source_sha256 match on a synthetic pair to test hash-based rename inference directly.
            prev_hash_sym = copy.deepcopy(prev_sym)
            curr_hash_sym = copy.deepcopy(curr_sym)
            for s in prev_hash_sym["files"]["pkg/old_mod.py"]["symbols"]:
                if s["name"] == "stable_fn":
                    s["source_sha256"] = "a" * 64
            for s in curr_hash_sym["files"]["pkg/new_mod.py"]["symbols"]:
                if s["name"] == "stable_fn":
                    s["source_sha256"] = "a" * 64

            graph = dg.build_dependency_graph(curr_hash_sym)
            changes = _empty_changes(
                changed_paths=["pkg/new_mod.py", "pkg/same.py"],
                deleted_paths=["pkg/old_mod.py"],
                renamed=[{"from": "pkg/old_mod.py", "to": "pkg/new_mod.py", "status": "R"}],
            )
            report = ia.analyze_impact(prev_hash_sym, curr_hash_sym, graph, changes)
            _assert_report_shape(self, report)

            renames = {(r["from_name"], r["to_name"]): r for r in report["changed_symbols"]["renamed"]}
            self.assertIn(("stable_fn", "stable_fn"), renames)
            self.assertEqual(renames[("stable_fn", "stable_fn")]["confidence"], "likely")
            self.assertIn(("alpha", "beta"), renames)
            self.assertEqual(renames[("alpha", "beta")]["confidence"], "possible")

            # Also verify rename pairing inside a renamed file WITHOUT identical hashes.
            graph2 = dg.build_dependency_graph(curr_sym)
            report2 = ia.analyze_impact(prev_sym, curr_sym, graph2, changes)
            renames2 = {(r["from_name"], r["to_name"]): r for r in report2["changed_symbols"]["renamed"]}
            self.assertIn(("stable_fn", "stable_fn"), renames2)
            self.assertEqual(renames2[("stable_fn", "stable_fn")]["evidence"], "renamed file with matching qualified_name and kind")

    def test_no_previous_baseline_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            curr_sym = _build_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/app.py": "def main():\n    return 0\n",
                },
            )
            graph = dg.build_dependency_graph(curr_sym)
            report = ia.analyze_impact(None, curr_sym, graph, _empty_changes(changed_paths=["pkg/app.py"]))
            _assert_report_shape(self, report)
            self.assertTrue(any("baseline" in lim.lower() for lim in report["limitations"]))

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = ia.main(["--root", str(base), "--format", "json"])
            self.assertEqual(rc, 0)
            _assert_report_shape(self, json.loads(buf_json.getvalue()))

            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc = ia.main(["--root", str(base), "--format", "text"])
            self.assertEqual(rc, 0)
            self.assertIn("next_action:", buf_txt.getvalue())


if __name__ == "__main__":
    unittest.main()
