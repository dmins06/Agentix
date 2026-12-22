"""Unit tests for FlowMap context_selector.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import context_selector


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: object) -> None:
    _write_text(path, json.dumps(data, indent=2) + "\n")


def _fresh(status: str = "fresh", snap_id: str = "d" * 64) -> dict[str, object]:
    return {
        "freshness_status": status,
        "recorded_snapshot_id": snap_id,
        "current_snapshot_id": snap_id,
        "changed_summary": {"added": [], "modified": [], "deleted": [], "renamed": [], "config_changes": []},
        "recommended_next_action": "sync maps" if status == "stale" else "proceed",
        "limitations": [],
    }


def _build_fixture(root: Path) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    parser_src = "\n".join([
        '"""Parser module for invoice records."""',
        "",
        "def normalize_amount(raw: str) -> float:",
        '    """Convert raw currency text into float amount."""',
        '    cleaned = raw.replace("$", "").replace(",", "").strip()',
        "    return float(cleaned)",
        "",
        "def parse_invoice(text: str) -> dict:",
        '    """Parse multi-line invoice payload into a dictionary."""',
        "    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]",
        "    total = 0.0",
        "    items = []",
        "    for line in lines:",
        '        if ":" in line:',
        '            name, amt = line.split(":", 1)',
        "            value = normalize_amount(amt)",
        "            items.append((name.strip(), value))",
        "            total += value",
        '    return {"items": items, "total": total}',
        "",
    ])
    helper_src = "\n".join([
        '"""Formatting helper."""',
        "",
        "def format_currency(amount: float) -> str:",
        '    return f"${amount:,.2f}"',
        "",
    ])
    _write_text(root / "src" / "parser.py", parser_src)
    _write_text(root / "src" / "formatter.py", helper_src)
    _write_text(root / "tests" / "test_parser.py", "def test_parse_invoice():\n    assert True\n")
    _write_text(root / ".agentix" / "INDEX.md", "# Index\n\nProject map index.\n")
    _write_text(root / ".agentix" / "HANDOFF.md", "# Handoff\n\nManual session notes.\n")
    _write_text(root / ".agentix" / "DECISIONS.md", "# Decisions\n\n## ADR-001 — Parser uses stdlib only\n")
    _write_json(
        root / ".agentix" / "STATE.json",
        {
            "project": "InvoiceApp",
            "phase": "Phase 3",
            "constraints": ["Do not use third-party dependencies"],
            "validation": {"status": "passed", "commands": ["python3 -m unittest"]},
        },
    )

    symbol_map = {
        "files": {
            "src/parser.py": {
                "symbols": [
                    {
                        "symbol_id": "sym:normalize_amount",
                        "qualified_name": "normalize_amount",
                        "name": "normalize_amount",
                        "kind": "function",
                        "path": "src/parser.py",
                        "parent": None,
                        "start_line": 3,
                        "end_line": 6,
                        "signature": "def normalize_amount(raw: str) -> float",
                        "decorators": [],
                        "bases": [],
                        "visibility": "public",
                        "source_sha256": "1" * 64,
                    },
                    {
                        "symbol_id": "sym:parse_invoice",
                        "qualified_name": "parse_invoice",
                        "name": "parse_invoice",
                        "kind": "function",
                        "path": "src/parser.py",
                        "parent": None,
                        "start_line": 8,
                        "end_line": 19,
                        "signature": "def parse_invoice(text: str) -> dict",
                        "decorators": [],
                        "bases": [],
                        "visibility": "public",
                        "source_sha256": "2" * 64,
                    },
                ],
                "imports": ["src.formatter"],
            },
            "src/formatter.py": {
                "symbols": [
                    {
                        "symbol_id": "sym:format_currency",
                        "qualified_name": "format_currency",
                        "name": "format_currency",
                        "kind": "function",
                        "path": "src/formatter.py",
                        "parent": None,
                        "start_line": 3,
                        "end_line": 4,
                        "signature": "def format_currency(amount: float) -> str",
                        "decorators": [],
                        "bases": [],
                        "visibility": "public",
                        "source_sha256": "3" * 64,
                    }
                ],
                "imports": [],
            },
        }
    }
    dep_graph = {
        "nodes": {
            "n1": {"path": "src/parser.py"},
            "n2": {"path": "src/formatter.py"},
        },
        "edges": [
            {"from": "n1", "to": "n2", "kind": "import"},
        ],
    }
    impact = {
        "impacted_files": ["src/parser.py"],
        "candidate_tests": ["tests/test_parser.py"],
    }
    return symbol_map, dep_graph, impact


class TestContextSelector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.symbol_map, self.dep_graph, self.impact = _build_fixture(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_provenance(self, result: dict[str, object]) -> None:
        required_keys = {
            "id",
            "priority",
            "category",
            "source_path",
            "symbol_or_section",
            "line_range",
            "snapshot_id",
            "selection_reason",
            "freshness_status",
            "bytes",
            "content",
        }
        for item in result["items"]:  # type: ignore[index]
            self.assertEqual(set(item.keys()), required_keys)
            self.assertEqual(item["bytes"], len(item["content"].encode("utf-8")))

    def test_task_specific_selection_neighbors_and_provenance(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Fix parse_invoice currency bug",
            symbol_map=self.symbol_map,
            dependency_graph=self.dep_graph,
            impact=self.impact,
            freshness=_fresh(),
            loading_level="dependencies",
            budget_bytes=8192,
        )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["required_retained"])
        self.assertEqual(res["token_estimator"], "ceil(UTF-8 bytes / 4); approximate")
        self._assert_provenance(res)

        paths = [item["source_path"] for item in res["items"]]
        self.assertIn("src/parser.py", paths)
        self.assertIn("src/formatter.py", paths)  # dependency neighbor via edges!
        self.assertIn("tests/test_parser.py", paths)  # candidate test!
        self.assertIn(".agentix/DECISIONS.md", paths)

    def test_symbol_range_retrieval(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Inspect normalize_amount",
            explicit_symbols=["normalize_amount"],
            symbol_map=self.symbol_map,
            dependency_graph=self.dep_graph,
            freshness=_fresh(),
            loading_level="ranges",
            budget_bytes=8192,
        )
        self.assertEqual(res["status"], "ok")
        self._assert_provenance(res)
        sym_items = [i for i in res["items"] if i["category"] == "explicit-symbols"]
        self.assertEqual(len(sym_items), 1)
        self.assertEqual(sym_items[0]["line_range"], [3, 6])
        self.assertIn("def normalize_amount", sym_items[0]["content"])
        self.assertIn("return float(cleaned)", sym_items[0]["content"])
        # Does NOT dump unrelated parse_invoice body in that symbol snippet
        self.assertNotIn("def parse_invoice", sym_items[0]["content"])

    def test_strict_budget_enforcement_and_mandatory_constraint_preservation(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Update parser",
            explicit_files=["src/parser.py"],
            symbol_map=self.symbol_map,
            dependency_graph=self.dep_graph,
            impact=self.impact,
            constraints=["MUST keep API backwards-compatible"],
            freshness=_fresh(),
            budget_bytes=320,
            reserve_output_bytes=80,
            loading_level="full",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["effective_budget_bytes"], 240)
        self.assertLessEqual(res["used_bytes"], 240)
        self.assertTrue(res["required_retained"])
        self.assertTrue(res["omitted_items"])
        self.assertTrue(res["omitted_sections"])
        # Both explicit and state constraints preserved!
        combined = "\n".join(i["content"] for i in res["items"] if i["priority"] == 1)
        self.assertIn("MUST keep API backwards-compatible", combined)
        self.assertIn("Do not use third-party dependencies", combined)
        self._assert_provenance(res)

    def test_insufficient_budget_never_drops_mandatory_constraints(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Update parser",
            constraints=["CRITICAL constraint that cannot fit inside a tiny byte budget window"],
            freshness=_fresh(),
            budget_bytes=60,
            reserve_output_bytes=20,
        )
        self.assertEqual(res["status"], "insufficient-budget")
        self.assertFalse(res["required_retained"])
        self.assertEqual(res["items"], [])
        self.assertIn("mandatory-constraints", res["omitted_sections"])
        self.assertIn("increase budget_bytes", res["recommended_next_action"])

    def test_deduplication_by_source_path_and_symbol_or_section(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Fix parser",
            explicit_files=["src/parser.py", "src/parser.py"],
            changed_files=["src/parser.py"],
            symbol_map=self.symbol_map,
            dependency_graph=self.dep_graph,
            impact={"impacted_files": ["src/parser.py"]},
            freshness=_fresh(),
            loading_level="signatures",
            budget_bytes=8192,
        )
        keys = [(i["source_path"], i["symbol_or_section"]) for i in res["items"]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_require_fresh_rejects_stale_and_incompatible(self) -> None:
        for bad_status in ("stale", "incompatible-map"):
            res = context_selector.select_context(
                self.root,
                task="Modify parser",
                explicit_files=["src/parser.py"],
                freshness=_fresh(status=bad_status),
                require_fresh=True,
            )
            self.assertEqual(res["status"], "stale-context-rejected")
            self.assertEqual(res["freshness_status"], bad_status)
            self.assertEqual(res["items"], [])
            self.assertIn("require_fresh=True", res["reason"])

        # Allowed when require_fresh=False
        ok_res = context_selector.select_context(
            self.root,
            task="Modify parser",
            explicit_files=["src/parser.py"],
            symbol_map=self.symbol_map,
            freshness=_fresh(status="stale"),
            require_fresh=False,
        )
        self.assertEqual(ok_res["status"], "ok")

    def test_progressive_loading_levels_monotonic(self) -> None:
        sizes: dict[str, int] = {}
        for level in ("overview", "metadata", "signatures", "dependencies", "ranges", "full"):
            res = context_selector.select_context(
                self.root,
                task="Inspect parser",
                explicit_files=["src/parser.py"],
                symbol_map=self.symbol_map,
                dependency_graph=self.dep_graph,
                impact=self.impact,
                freshness=_fresh(),
                loading_level=level,
                budget_bytes=16384,
            )
            self.assertEqual(res["status"], "ok")
            sizes[level] = res["used_bytes"]

        self.assertLess(sizes["overview"], sizes["signatures"])
        self.assertLess(sizes["signatures"], sizes["full"])

    def test_secret_redaction_and_secret_filename_exclusion(self) -> None:
        aws_key = "AKIA" + "0123456789ABCDEF"
        api_key = "sk-" + "z" * 24
        _write_text(
            self.root / "src" / "config.py",
            f'AWS_KEY = "{aws_key}"\nOPENAI = "{api_key}"\npassword = "supersecretvalue"\n',
        )
        _write_text(self.root / ".env", "DB_PASSWORD=topsecret\n")

        res = context_selector.select_context(
            self.root,
            task="Check config",
            explicit_files=["src/config.py", ".env"],
            freshness=_fresh(),
            loading_level="full",
            budget_bytes=8192,
        )
        all_text = "\n".join(i["content"] for i in res["items"])
        self.assertNotIn(aws_key, all_text)
        self.assertNotIn(api_key, all_text)
        self.assertNotIn("supersecretvalue", all_text)
        self.assertIn("[REDACTED_AWS_KEY]", all_text)
        self.assertIn("[REDACTED_API_KEY]", all_text)
        self.assertIn("[REDACTED]", all_text)
        self.assertNotIn(".env", [i["source_path"] for i in res["items"]])
        self.assertTrue(any("explicit-file-excluded-secret" in lim for lim in res["limitations"]))

    def test_knowledge_query_gracefully_handles_absent_search_script(self) -> None:
        res = context_selector.select_context(
            self.root,
            task="Check parser",
            explicit_files=["src/parser.py"],
            freshness=_fresh(),
            knowledge_query="python parsing",
            budget_bytes=8192,
        )
        self.assertEqual(res["status"], "ok")
        self.assertIn("knowledge-search-unavailable", res["limitations"])

    def test_cli_invocation_and_invalid_level(self) -> None:
        rc = context_selector.main([
            "--root", str(self.root),
            "--task", "Inspect parser",
            "--file", "src/parser.py",
            "--level", "overview",
            "--format", "text",
        ])
        self.assertEqual(rc, 0)

        with self.assertRaises(context_selector.common.FlowMapError):
            context_selector.select_context(self.root, task="x", loading_level="invalid")


if __name__ == "__main__":
    unittest.main()
