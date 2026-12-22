"""Unit tests for Agentix FlowMap dependency_graph.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "skills" / "agentix-flowmap" / "scripts"
REPO_SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(SCRIPTS_DIR), str(REPO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dependency_graph as dg
import flowmap_common as common
import symbol_mapper as sm
import validate_scaffold


def _build_fixture_repo(base: Path, files: dict[str, str]) -> dict:
    for rel_path, content in files.items():
        target = base / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    fps = sm._scan_repo_fingerprints(base)
    return sm.map_symbols(base, fps)


def _assert_dependency_graph_schema(tc: unittest.TestCase, graph: dict) -> None:
    expected_top = {
        "schema_version",
        "generator_version",
        "source_snapshot_id",
        "nodes",
        "edges",
        "cycles",
        "unresolved_dependencies",
        "stats",
    }
    tc.assertEqual(set(graph.keys()), expected_top)
    tc.assertEqual(graph["schema_version"], 1)
    tc.assertIsInstance(graph["generator_version"], str)
    tc.assertTrue(graph["generator_version"])
    tc.assertIsInstance(graph["nodes"], dict)
    tc.assertIsInstance(graph["edges"], list)
    tc.assertIsInstance(graph["cycles"], list)
    tc.assertIsInstance(graph["unresolved_dependencies"], list)
    tc.assertIsInstance(graph["stats"], dict)

    valid_kinds = {"file", "module", "symbol", "test", "config", "doc", "flowmap"}
    valid_rels = {"imports", "defines", "contains", "references", "tests", "configures", "documents"}
    valid_confs = {"confirmed", "likely", "possible", "unresolved"}

    for nid, node in graph["nodes"].items():
        tc.assertEqual(node["id"], nid)
        tc.assertIn(node["kind"], valid_kinds)
        tc.assertTrue(node["path"] is None or isinstance(node["path"], str))
        tc.assertIsInstance(node["label"], str)
        tc.assertTrue(node["label"])
        tc.assertIsInstance(node.get("metadata", {}), dict)

    expected_edge_keys = {"source", "target", "relation", "evidence", "confidence", "location"}
    for edge in graph["edges"]:
        tc.assertEqual(set(edge.keys()), expected_edge_keys)
        tc.assertIn(edge["source"], graph["nodes"])
        tc.assertIn(edge["target"], graph["nodes"])
        tc.assertIn(edge["relation"], valid_rels)
        tc.assertIn(edge["confidence"], valid_confs)
        tc.assertIsInstance(edge["evidence"], str)
        tc.assertTrue(edge["evidence"])
        tc.assertTrue(edge["location"] is None or isinstance(edge["location"], str))

    # Strict JSON round-trip with no NaN/Infinity.
    serialized = common.dumps_deterministic(graph)
    tc.assertTrue(serialized.endswith("\n"))
    tc.assertFalse(serialized.endswith("\n\n"))
    parsed = json.loads(serialized)
    tc.assertEqual(parsed, graph)


class TestDependencyGraph(unittest.TestCase):
    def test_direct_reverse_and_transitive_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/core.py": "def base() -> int:\n    return 1\n",
                    "pkg/mid.py": "from pkg.core import base\n\ndef mid() -> int:\n    return base() + 1\n",
                    "pkg/top.py": "from pkg.mid import mid\n\ndef top() -> int:\n    return mid() + 1\n",
                    "pkg/island.py": "def alone() -> int:\n    return 0\n",
                    "tests/test_mid.py": "from pkg.mid import mid\n\ndef test_mid():\n    assert mid() == 2\n",
                    "docs/overview.md": "# Overview\n\nSee [core](../pkg/core.py).\n",
                },
            )
            graph = dg.build_dependency_graph(sym_map)
            _assert_dependency_graph_schema(self, graph)

            self.assertEqual(dg.direct_dependencies(graph, "pkg/top.py"), ["pkg/mid.py"])
            self.assertEqual(dg.direct_dependencies(graph, "pkg/mid.py"), ["pkg/core.py"])
            self.assertEqual(dg.direct_dependencies(graph, "pkg/island.py"), [])

            self.assertEqual(dg.reverse_dependencies(graph, "pkg/core.py"), ["docs/overview.md", "pkg/mid.py"])
            self.assertEqual(dg.reverse_dependencies(graph, "pkg/mid.py"), ["pkg/top.py", "tests/test_mid.py"])
            self.assertEqual(dg.reverse_dependencies(graph, "pkg/island.py"), [])

            fwd = dg.transitive_dependencies(graph, "pkg/top.py", direction="forward")
            self.assertEqual(fwd["nodes"], ["pkg/core.py", "pkg/mid.py"])
            self.assertEqual(fwd["depths"], {"pkg/mid.py": 1, "pkg/core.py": 2})
            self.assertFalse(fwd["truncated"])

            rev = dg.transitive_dependencies(graph, "pkg/core.py", direction="reverse")
            self.assertEqual(
                rev["nodes"],
                ["docs/overview.md", "pkg/mid.py", "pkg/top.py", "tests/test_mid.py"],
            )
            self.assertEqual(rev["depths"]["pkg/mid.py"], 1)
            self.assertEqual(rev["depths"]["pkg/top.py"], 2)
            self.assertEqual(rev["depths"]["tests/test_mid.py"], 2)
            self.assertFalse(rev["truncated"])

            both = dg.transitive_dependencies(graph, "pkg/mid.py", direction="both")
            self.assertEqual(
                both["nodes"],
                ["docs/overview.md", "pkg/core.py", "pkg/top.py", "tests/test_mid.py"],
            )

            # Structural relations are excluded by default but queryable explicitly.
            sym_targets = dg.direct_dependencies(graph, "pkg/core.py", relations=("defines",))
            self.assertEqual(sym_targets, ["pkg/core.py::base"])

    def test_cycles_no_infinite_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/a.py": "import pkg.b\n",
                    "pkg/b.py": "import pkg.c\n",
                    "pkg/c.py": "import pkg.a\n",
                },
            )
            graph = dg.build_dependency_graph(sym_map)
            _assert_dependency_graph_schema(self, graph)

            cycles = dg.find_cycles(graph)
            self.assertEqual(cycles, [["pkg/a.py", "pkg/b.py", "pkg/c.py"]])
            self.assertEqual(graph["cycles"], [["pkg/a.py", "pkg/b.py", "pkg/c.py"]])

            # Traversal must terminate cleanly and not include the seed node itself.
            fwd = dg.transitive_dependencies(graph, "pkg/a.py", direction="forward")
            self.assertEqual(fwd["nodes"], ["pkg/b.py", "pkg/c.py"])
            self.assertFalse(fwd["truncated"])

            rev = dg.transitive_dependencies(graph, "pkg/a.py", direction="reverse")
            self.assertEqual(rev["nodes"], ["pkg/b.py", "pkg/c.py"])

    def test_unresolved_and_removed_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/app.py": "from pkg.missing_mod import x\n",
                    "pkg/dup.py": "VALUE = 1\n",
                    "src/pkg/dup.py": "VALUE = 2\n",
                    "pkg/caller.py": "import pkg.dup\n",
                },
            )
            # Inject a synthetic resolved-local edge pointing to a removed file node.
            sym_map["files"]["pkg/app.py"]["imports"].append({
                "raw": "from pkg import removed_mod",
                "module": "pkg.removed_mod",
                "names": ["removed_mod"],
                "level": 0,
                "line": 99,
                "resolution": "resolved-local",
                "targets": ["pkg/removed_mod.py"],
            })
            graph = dg.build_dependency_graph(sym_map)
            _assert_dependency_graph_schema(self, graph)

            reasons = {u["reason"] for u in graph["unresolved_dependencies"]}
            self.assertIn("unresolved-local-import", reasons)
            self.assertIn("missing-target-node", reasons)
            self.assertIn("ambiguous-import", reasons)

    def test_bounded_depth_and_nodes_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            files = {"pkg/__init__.py": ""}
            for i in range(6):
                if i == 0:
                    files[f"pkg/m{i}.py"] = "VALUE = 0\n"
                else:
                    files[f"pkg/m{i}.py"] = f"from pkg.m{i - 1} import VALUE\n"
            sym_map = _build_fixture_repo(base, files)
            graph = dg.build_dependency_graph(sym_map)

            depth_res = dg.transitive_dependencies(graph, "pkg/m5.py", direction="forward", max_depth=2)
            self.assertEqual(depth_res["nodes"], ["pkg/m3.py", "pkg/m4.py"])
            self.assertTrue(depth_res["truncated"])

            nodes_res = dg.transitive_dependencies(graph, "pkg/m5.py", direction="forward", max_nodes=2)
            self.assertEqual(len(nodes_res["nodes"]), 2)
            self.assertTrue(nodes_res["truncated"])

            with self.assertRaises(ValueError):
                dg.transitive_dependencies(graph, "pkg/m5.py", direction="sideways")

    def test_extract_subgraph_and_file_map_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/core.py": "def fn():\n    return 1\n",
                    "pkg/service.py": "from pkg.core import fn\n",
                    "pkg/unrelated.py": "X = 1\n",
                    "pkg/config.json": '{"debug": false}\n',
                    "tests/test_core.py": "def test_placeholder():\n    assert True\n",
                    ".agentix/flows/main.mmd": "flowchart TD\nA[Start]\nB[End]\nA --> B\n",
                },
            )
            file_map = {
                "schema_version": 1,
                "project": "Demo",
                "modules": [
                    {
                        "id": "core",
                        "summary": "Core module",
                        "paths": ["pkg/core.py", "pkg/config.json"],
                        "depends_on": [],
                    },
                    {
                        "id": "service",
                        "summary": "Service module",
                        "paths": ["pkg/service.py"],
                        "depends_on": ["core"],
                    },
                ],
                "flows": [
                    {
                        "id": "main",
                        "path": ".agentix/flows/main.mmd",
                        "modules": ["core", "service"],
                    }
                ],
            }
            graph = dg.build_dependency_graph(sym_map, file_map=file_map)
            _assert_dependency_graph_schema(self, graph)

            self.assertIn("module:core", graph["nodes"])
            self.assertIn("module:service", graph["nodes"])
            self.assertEqual(graph["nodes"][".agentix/flows/main.mmd"]["kind"], "flowmap")
            self.assertEqual(graph["nodes"]["pkg/config.json"]["kind"], "config")

            # Naming convention fallback edge for test_core.py -> pkg/core.py.
            possible_tests = [
                e for e in graph["edges"]
                if e["source"] == "tests/test_core.py" and e["target"] == "pkg/core.py" and e["relation"] == "tests"
            ]
            self.assertEqual(len(possible_tests), 1)
            self.assertEqual(possible_tests[0]["confidence"], "possible")

            # Subgraph bounded to seed neighborhood excludes unrelated file.
            sub = dg.extract_subgraph(graph, ["pkg/core.py"], max_depth=1, max_nodes=10)
            _assert_dependency_graph_schema(self, sub)
            self.assertIn("pkg/core.py", sub["nodes"])
            self.assertIn("pkg/service.py", sub["nodes"])
            self.assertNotIn("pkg/unrelated.py", sub["nodes"])

    def test_render_mermaid_validate_scaffold_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/core.py": "def helper(x: int) -> int:\n    return x\n",
                    "pkg/app.py": "from pkg.core import helper\n",
                },
            )
            graph = dg.build_dependency_graph(sym_map)
            # Inject tricky bracket/pipe label characters to verify sanitization.
            graph["nodes"]["pkg/core.py"]["label"] = "pkg/core.py [weird|label]\nline2"
            mermaid = dg.render_mermaid(graph, title="Graph [v1|test]", max_nodes=10)
            self.assertEqual(validate_scaffold.diagram_errors(mermaid), [])
            self.assertTrue(mermaid.endswith("\n"))
            for line in mermaid.splitlines():
                self.assertEqual(line, line.rstrip())

            # Empty graph fallback must still pass validate_scaffold.diagram_errors().
            empty_graph = dg.build_dependency_graph({"schema_version": 1, "files": {}})
            fallback_mmd = dg.render_mermaid(empty_graph)
            self.assertEqual(validate_scaffold.diagram_errors(fallback_mmd), [])

    def test_node_limit_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sym_map = _build_fixture_repo(
                base,
                {
                    "pkg/a.py": "def f1(): pass\ndef f2(): pass\ndef f3(): pass\n",
                    "pkg/b.py": "from pkg.a import f1\ndef g1(): pass\ndef g2(): pass\n",
                },
            )
            g1 = dg.build_dependency_graph(sym_map)
            g2 = dg.build_dependency_graph(sym_map)
            self.assertEqual(common.dumps_deterministic(g1), common.dumps_deterministic(g2))

            tight = common.FlowMapLimits(max_graph_nodes=3)
            gt = dg.build_dependency_graph(sym_map, limits=tight)
            self.assertLessEqual(len(gt["nodes"]), 3)
            self.assertTrue(gt["stats"]["nodes_truncated"])

    def test_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _build_fixture_repo(
                base,
                {
                    "pkg/__init__.py": "",
                    "pkg/a.py": "def foo(): return 1\n",
                    "pkg/b.py": "from pkg.a import foo\n",
                },
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dg.main(["--root", str(base), "--format", "json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            _assert_dependency_graph_schema(self, parsed)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc = dg.main(["--root", str(base), "--file", "pkg/b.py", "--direction", "forward", "--format", "text"])
            self.assertEqual(rc, 0)
            self.assertIn("pkg/a.py", buf2.getvalue())

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc = dg.main(["--root", str(base), "--mermaid"])
            self.assertEqual(rc, 0)
            self.assertEqual(validate_scaffold.diagram_errors(buf3.getvalue()), [])


if __name__ == "__main__":
    unittest.main()
