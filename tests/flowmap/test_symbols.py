"""Unit tests for FlowMap static symbol and import extraction (symbol_mapper.py)."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "skills" / "agentix-flowmap" / "scripts"
SCHEMA_PATH = REPO_ROOT / "skills" / "agentix-flowmap" / "schemas" / "symbol-map.schema.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import flowmap_common as common  # noqa: E402
import symbol_mapper as sm  # noqa: E402


def _assert_matches_schema(testcase: unittest.TestCase, value: Any, schema: dict[str, Any], path: str = "$") -> None:
    if "const" in schema:
        testcase.assertEqual(value, schema["const"], f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema:
        testcase.assertIn(value, schema["enum"], f"{path}: {value!r} not in enum {schema['enum']!r}")
    if "type" in schema:
        expected = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        type_map = {
            "object": dict,
            "array": list,
            "string": str,
            "integer": int,
            "boolean": bool,
            "null": type(None),
        }
        matched = False
        for t in expected:
            if t == "integer" and isinstance(value, bool):
                continue
            if isinstance(value, type_map[t]):
                matched = True
                break
        testcase.assertTrue(matched, f"{path}: value {value!r} ({type(value).__name__}) does not match types {expected}")
    if isinstance(value, str):
        if "minLength" in schema:
            testcase.assertGreaterEqual(len(value), schema["minLength"], f"{path}: string too short")
        if "pattern" in schema:
            testcase.assertIsNotNone(re.search(schema["pattern"], value), f"{path}: {value!r} failed pattern {schema['pattern']}")
    if isinstance(value, int) and not isinstance(value, bool) and "minimum" in schema:
        testcase.assertGreaterEqual(value, schema["minimum"], f"{path}: int below minimum")
    if isinstance(value, list) and "items" in schema:
        for idx, item in enumerate(value):
            _assert_matches_schema(testcase, item, schema["items"], f"{path}[{idx}]")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            testcase.assertIn(req, value, f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                _assert_matches_schema(testcase, v, props[k], f"{path}.{k}")
            elif addl is False:
                testcase.fail(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                _assert_matches_schema(testcase, v, addl, f"{path}.{k}")


def _make_fingerprints(root: Path, paths: list[str]) -> dict[str, dict[str, Any]]:
    fps: dict[str, dict[str, Any]] = {}
    for rel in sorted(paths):
        full = root / rel
        if full.exists() and full.is_file():
            raw = full.read_bytes()
            sha = common.sha256_bytes(raw)
            size = len(raw)
        else:
            sha = None
            size = 0
        fps[rel] = {
            "path": rel,
            "size": size,
            "sha256": sha,
            "file_type": "text",
            "language": common.classify_language(rel),
        }
    return fps


class TestSymbolMapper(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def _write(self, root: Path, rel_path: str, content: str) -> Path:
        full = root / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        return full

    def test_nested_functions_classes_async_decorators(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = (
                "from functools import lru_cache\n"
                "\n"
                "MAX_ITEMS: int = 10\n"
                "default_name = 'ok'\n"
                "\n"
                "@lru_cache(maxsize=4)\n"
                "def outer(x: int, y: str = 'hi') -> list[int]:\n"
                "    def inner(z: int) -> int:\n"
                "        return x + z\n"
                "    class LocalBox:\n"
                "        def read(self) -> int:\n"
                "            return inner(1)\n"
                "    return [LocalBox().read()]\n"
                "\n"
                "async def fetch_all(url: str, *, timeout: float = 1.0) -> bytes:\n"
                "    async def _step() -> bytes:\n"
                "        return b''\n"
                "    return await _step()\n"
                "\n"
                "class Base:\n"
                "    pass\n"
                "\n"
                "def tag(cls):\n"
                "    return cls\n"
                "\n"
                "@tag\n"
                "class Service(Base):\n"
                "    class Config:\n"
                "        def __repr__(self) -> str:\n"
                "            return 'Config'\n"
                "    @staticmethod\n"
                "    def helper(val: int) -> int:\n"
                "        return val\n"
                "    async def run(self, item: str) -> bool:\n"
                "        def _nested() -> bool:\n"
                "            return True\n"
                "        return _nested()\n"
                "    def _protected(self) -> None:\n"
                "        pass\n"
                "    def __secret(self) -> None:\n"
                "        pass\n"
            )
            self._write(root, "app/service.py", code)
            idx = sm.build_module_index(["app/service.py"])
            entry = sm.analyze_file(root, "app/service.py", module_index=idx)

            self.assertEqual(entry["analysis_depth"], "python-ast")
            self.assertEqual(entry["adapter"], "PYTHON_AST")
            self.assertEqual(entry["errors"], [])

            by_qname = {s["qualified_name"]: s for s in entry["symbols"]}
            self.assertEqual(by_qname["app.service"]["kind"], "module")
            self.assertIsNone(by_qname["app.service"]["parent"])

            self.assertEqual(by_qname["MAX_ITEMS"]["kind"], "constant")
            self.assertEqual(by_qname["default_name"]["kind"], "assignment")

            self.assertEqual(by_qname["outer"]["kind"], "function")
            self.assertEqual(by_qname["outer"]["decorators"], ["lru_cache(maxsize=4)"])
            self.assertIn("-> list[int]", by_qname["outer"]["signature"])
            self.assertNotIn("LocalBox", by_qname["outer"]["signature"])

            self.assertEqual(by_qname["outer.inner"]["kind"], "function")
            self.assertEqual(by_qname["outer.inner"]["parent"], "outer")
            self.assertEqual(by_qname["outer.LocalBox"]["kind"], "class")
            self.assertEqual(by_qname["outer.LocalBox"]["parent"], "outer")
            self.assertEqual(by_qname["outer.LocalBox.read"]["kind"], "method")
            self.assertEqual(by_qname["outer.LocalBox.read"]["parent"], "outer.LocalBox")

            self.assertEqual(by_qname["fetch_all"]["kind"], "async-function")
            self.assertEqual(by_qname["fetch_all._step"]["kind"], "async-function")
            self.assertEqual(by_qname["fetch_all._step"]["parent"], "fetch_all")

            self.assertEqual(by_qname["Service"]["kind"], "class")
            self.assertEqual(by_qname["Service"]["bases"], ["Base"])
            self.assertEqual(by_qname["Service"]["decorators"], ["tag"])

            self.assertEqual(by_qname["Service.Config"]["kind"], "class")
            self.assertEqual(by_qname["Service.Config"]["parent"], "Service")
            self.assertEqual(by_qname["Service.Config.__repr__"]["visibility"], "dunder")
            self.assertEqual(by_qname["Service.helper"]["kind"], "method")
            self.assertEqual(by_qname["Service.helper"]["decorators"], ["staticmethod"])
            self.assertEqual(by_qname["Service.run"]["kind"], "async-method")
            self.assertEqual(by_qname["Service.run._nested"]["kind"], "function")
            self.assertEqual(by_qname["Service.run._nested"]["parent"], "Service.run")
            self.assertEqual(by_qname["Service._protected"]["visibility"], "protected")
            self.assertEqual(by_qname["Service.__secret"]["visibility"], "private")

            result = sm.map_symbols(root, _make_fingerprints(root, ["app/service.py"]))
            _assert_matches_schema(self, result, self.schema)

    def test_relative_aliased_reexports_and_stdlib_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "pkg/__init__.py", "from .alpha import alpha_fn\n__all__ = ['alpha_fn']\n")
            self._write(root, "pkg/alpha.py", "def alpha_fn() -> int:\n    return 1\n")
            self._write(root, "pkg/helpers.py", "def helper() -> str:\n    return 'ok'\n")
            self._write(
                root,
                "pkg/sub/consumer.py",
                (
                    "import os as operating_system\n"
                    "import third_party_lib\n"
                    "from . import sibling\n"
                    "from ..helpers import helper as h\n"
                    "from .. import alpha_fn\n"
                    "from ..missing_mod import nope\n"
                    "from ...escape import nope\n"
                    "from pkg.alpha import alpha_fn as alpha_fn\n"
                    "\n"
                    "def use_it() -> str:\n"
                    "    return h()\n"
                    "\n"
                    "def _internal() -> None:\n"
                    "    pass\n"
                ),
            )
            self._write(root, "pkg/sub/sibling.py", "VALUE = 42\n")

            paths = [
                "pkg/__init__.py",
                "pkg/alpha.py",
                "pkg/helpers.py",
                "pkg/sub/consumer.py",
                "pkg/sub/sibling.py",
            ]
            res = sm.map_symbols(root, _make_fingerprints(root, paths))
            _assert_matches_schema(self, res, self.schema)

            # __all__ explicit export
            self.assertEqual(res["files"]["pkg/__init__.py"]["exports"], ["alpha_fn"])

            consumer = res["files"]["pkg/sub/consumer.py"]
            self.assertEqual(consumer["exports"], ["alpha_fn", "use_it"])

            by_raw = {imp["raw"]: imp for imp in consumer["imports"]}
            self.assertEqual(by_raw["import os as operating_system"]["resolution"], "external")
            self.assertEqual(
                by_raw["import os as operating_system"]["aliases"],
                [{"name": "os", "asname": "operating_system"}],
            )
            self.assertEqual(by_raw["import third_party_lib"]["resolution"], "external")

            self.assertEqual(by_raw["from . import sibling"]["resolution"], "resolved-local")
            self.assertEqual(by_raw["from . import sibling"]["targets"], ["pkg/sub/sibling.py"])
            self.assertEqual(by_raw["from . import sibling"]["level"], 1)

            self.assertEqual(by_raw["from ..helpers import helper as h"]["resolution"], "resolved-local")
            self.assertEqual(by_raw["from ..helpers import helper as h"]["targets"], ["pkg/helpers.py"])
            self.assertEqual(by_raw["from ..helpers import helper as h"]["level"], 2)
            self.assertEqual(
                by_raw["from ..helpers import helper as h"]["aliases"],
                [{"name": "helper", "asname": "h"}],
            )

            self.assertEqual(by_raw["from .. import alpha_fn"]["resolution"], "resolved-local")
            self.assertEqual(by_raw["from .. import alpha_fn"]["targets"], ["pkg/__init__.py"])
            self.assertEqual(by_raw["from ..missing_mod import nope"]["resolution"], "unresolved")
            self.assertEqual(by_raw["from ...escape import nope"]["resolution"], "unresolved")

            self.assertEqual(by_raw["from pkg.alpha import alpha_fn as alpha_fn"]["resolution"], "resolved-local")
            self.assertEqual(by_raw["from pkg.alpha import alpha_fn as alpha_fn"]["targets"], ["pkg/alpha.py"])

    def test_duplicate_symbols_different_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "mod_a.py", "def run() -> int:\n    return 1\n")
            self._write(root, "mod_b.py", "def run() -> int:\n    return 2\n")
            res = sm.map_symbols(root, _make_fingerprints(root, ["mod_a.py", "mod_b.py"]))
            _assert_matches_schema(self, res, self.schema)
            ids_a = {s["symbol_id"] for s in res["files"]["mod_a.py"]["symbols"]}
            ids_b = {s["symbol_id"] for s in res["files"]["mod_b.py"]["symbols"]}
            self.assertIn("mod_a.py::run", ids_a)
            self.assertIn("mod_b.py::run", ids_b)
            self.assertNotEqual(ids_a, ids_b)

    def test_src_layout_and_ambiguous_import_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "src/mylib/__init__.py", "")
            self._write(root, "src/mylib/core.py", "def compute() -> int:\n    return 7\n")
            self._write(root, "src/mylib/core.pyi", "def compute() -> int: ...\n")
            self._write(root, "src/mylib/app.py", "from mylib.core import compute\nfrom dup import thing\n")
            self._write(root, "dup.py", "thing = 1\n")
            self._write(root, "src/dup.py", "thing = 2\n")

            paths = [
                "dup.py",
                "src/dup.py",
                "src/mylib/__init__.py",
                "src/mylib/app.py",
                "src/mylib/core.py",
                "src/mylib/core.pyi",
            ]
            idx = sm.build_module_index(paths)
            # .pyi stub beside .py must NOT cause ambiguity
            self.assertEqual(idx["modules"]["mylib.core"], ["src/mylib/core.py"])
            self.assertNotIn("mylib.core", idx["ambiguous"])
            # Duplicate module across root and src/ MUST be flagged ambiguous
            self.assertEqual(idx["ambiguous"]["dup"], ["dup.py", "src/dup.py"])

            res = sm.map_symbols(root, _make_fingerprints(root, paths))
            _assert_matches_schema(self, res, self.schema)
            imports = {imp["raw"]: imp for imp in res["files"]["src/mylib/app.py"]["imports"]}
            self.assertEqual(imports["from mylib.core import compute"]["resolution"], "resolved-local")
            self.assertEqual(imports["from mylib.core import compute"]["targets"], ["src/mylib/core.py"])
            self.assertEqual(imports["from dup import thing"]["resolution"], "ambiguous")
            self.assertEqual(imports["from dup import thing"]["targets"], ["dup.py", "src/dup.py"])

    def test_syntax_error_empty_unicode_and_no_code_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "executed.txt"
            self._write(root, "broken.py", "def bad(:\n    pass\n")
            self._write(root, "empty.py", "")
            self._write(
                root,
                "unicode_mod.py",
                "CONST_Δ = 1\ndef chào(tên: str) -> str:\n    return tên\nclass Données:\n    pass\n",
            )
            self._write(
                root,
                "side_effect.py",
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('BOOM')\nraise RuntimeError('never')\n",
            )

            paths = ["broken.py", "empty.py", "side_effect.py", "unicode_mod.py"]
            res = sm.map_symbols(root, _make_fingerprints(root, paths))
            _assert_matches_schema(self, res, self.schema)

            self.assertFalse(sentinel.exists(), "symbol_mapper must never execute analyzed code")
            self.assertTrue(res["files"]["broken.py"]["errors"])
            self.assertIn("SyntaxError", res["files"]["broken.py"]["errors"][0])
            self.assertEqual(len(res["parse_errors"]), 1)

            empty_syms = res["files"]["empty.py"]["symbols"]
            self.assertEqual(len(empty_syms), 1)
            self.assertEqual(empty_syms[0]["kind"], "module")
            self.assertEqual(empty_syms[0]["end_line"], 1)

            uni_names = {s["name"] for s in res["files"]["unicode_mod.py"]["symbols"]}
            self.assertIn("CONST_Δ", uni_names)
            self.assertIn("chào", uni_names)
            self.assertIn("Données", uni_names)

    def test_incremental_mode_edit_delete_and_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "alpha.py", "def keep_me() -> int:\n    return 1\n")
            self._write(root, "beta.py", "def old_name() -> int:\n    return 2\n")
            self._write(root, "gamma.py", "from beta import old_name\n")
            self._write(root, "unchanged.py", "def static_fn() -> str:\n    return 'x'\n")

            initial_paths = ["alpha.py", "beta.py", "gamma.py", "unchanged.py"]
            initial_map = sm.map_symbols(root, _make_fingerprints(root, initial_paths), source_snapshot_id="s1")
            self.assertEqual(initial_map["analysis_mode"], "full")
            self.assertEqual(initial_map["stats"]["files_parsed"], 4)
            self.assertEqual(initial_map["stats"]["files_reused"], 0)

            # 1) Edit ONLY alpha.py -> only alpha.py reparsed!
            self._write(root, "alpha.py", "def keep_me() -> int:\n    return 10\ndef added() -> int:\n    return 20\n")
            inc_edit = sm.map_symbols(
                root,
                _make_fingerprints(root, initial_paths),
                source_snapshot_id="s2",
                previous_symbol_map=initial_map,
                changed_paths=["alpha.py"],
                deleted_paths=[],
            )
            _assert_matches_schema(self, inc_edit, self.schema)
            self.assertEqual(inc_edit["analysis_mode"], "incremental")
            self.assertEqual(inc_edit["stats"]["files_parsed"], 1)
            self.assertEqual(inc_edit["stats"]["files_reused"], 3)
            alpha_names = {s["name"] for s in inc_edit["files"]["alpha.py"]["symbols"]}
            self.assertIn("added", alpha_names)
            self.assertEqual(inc_edit["files"]["unchanged.py"], initial_map["files"]["unchanged.py"])

            # 2) Rename symbol inside beta.py (old_name -> new_name)
            self._write(root, "beta.py", "def new_name() -> int:\n    return 3\n")
            inc_sym_rename = sm.map_symbols(
                root,
                _make_fingerprints(root, initial_paths),
                source_snapshot_id="s3",
                previous_symbol_map=inc_edit,
                changed_paths=["beta.py"],
                deleted_paths=[],
            )
            self.assertEqual(inc_sym_rename["stats"]["files_parsed"], 1)
            beta_names = {s["name"] for s in inc_sym_rename["files"]["beta.py"]["symbols"]}
            self.assertNotIn("old_name", beta_names)
            self.assertIn("new_name", beta_names)

            # 3) Delete beta.py and rename to beta_v2.py -> gamma.py must be reparsed (import becomes unresolved),
            #    while alpha.py and unchanged.py remain reused!
            (root / "beta.py").unlink()
            self._write(root, "beta_v2.py", "def new_name() -> int:\n    return 3\n")
            new_paths = ["alpha.py", "beta_v2.py", "gamma.py", "unchanged.py"]
            inc_del = sm.map_symbols(
                root,
                _make_fingerprints(root, new_paths),
                source_snapshot_id="s4",
                previous_symbol_map=inc_sym_rename,
                changed_paths=["beta_v2.py"],
                deleted_paths=["beta.py"],
            )
            _assert_matches_schema(self, inc_del, self.schema)
            self.assertNotIn("beta.py", inc_del["files"])
            self.assertIn("beta_v2.py", inc_del["files"])
            self.assertEqual(inc_del["stats"]["files_deleted"], 1)
            self.assertEqual(inc_del["stats"]["files_parsed"], 2)  # beta_v2.py + gamma.py
            self.assertEqual(inc_del["stats"]["files_reused"], 2)  # alpha.py + unchanged.py
            self.assertEqual(inc_del["files"]["gamma.py"]["imports"][0]["targets"], [])
            self.assertEqual(inc_del["files"]["gamma.py"]["imports"][0]["resolution"], "external")

            # Determinism invariant: incremental result files match a fresh full run exactly.
            full_after = sm.map_symbols(root, _make_fingerprints(root, new_paths), source_snapshot_id="s4")
            self.assertEqual(inc_del["files"], full_after["files"])
            self.assertEqual(
                common.dumps_deterministic(inc_del["files"]),
                common.dumps_deterministic(full_after["files"]),
            )

    def test_lexical_adapters_js_sql_config_md_mermaid_and_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root,
                "web/app.ts",
                (
                    "import React, { useState } from 'react';\n"
                    "import {\n  helper,\n} from './utils';\n"
                    "const cfg = require('./cfg');\n"
                    "export async function loadData() {\n"
                    "  return await import('./lazy');\n"
                    "}\n"
                    "export class Widget {}\n"
                    "export { helper as mainHelper };\n"
                ),
            )
            self._write(
                root,
                "db/query.sql",
                (
                    "-- comment mentioning FROM fake_table\n"
                    "CREATE TABLE IF NOT EXISTS users (id INT);\n"
                    "SELECT * FROM users JOIN orders ON users.id = orders.user_id;\n"
                    "INSERT INTO audit_log VALUES (1);\n"
                ),
            )
            self._write(
                root,
                "cfg/settings.json",
                json.dumps({"host": "localhost", "api_key": "sk-1234567890abcdefghijklmnop", "port": 8080}),
            )
            self._write(
                root,
                "cfg/app.toml",
                'title = "demo"\nsecret_token = "ghp_1234567890abcdefghij123456"\n[server]\nport = 8000\n',
            )
            self._write(
                root,
                "cfg/app.yaml",
                "service: demo\npassword: super_secret_value\n  nested: ignored\n",
            )
            self._write(root, ".env", "API_KEY=sk-1234567890abcdefghijklmnop\n")
            self._write(
                root,
                "docs/guide.md",
                (
                    "# Overview\n"
                    "See [API](../api.md) and [Home](https://example.com) and [Section](#overview).\n"
                    "```markdown\n"
                    "# Fake heading inside fence\n"
                    "[Ignored](ignored.md)\n"
                    "```\n"
                ),
            )
            self._write(
                root,
                "docs/flow.mmd",
                (
                    "flowchart TD\n"
                    "  A[Start Node]\n"
                    "  B[\"End Node\"]\n"
                    "  A -->|next| B\n"
                ),
            )
            self._write(root, "native/lib.rs", "pub fn main() {}\n")

            paths = [
                ".env",
                "cfg/app.toml",
                "cfg/app.yaml",
                "cfg/settings.json",
                "db/query.sql",
                "docs/flow.mmd",
                "docs/guide.md",
                "native/lib.rs",
                "web/app.ts",
            ]
            res = sm.map_symbols(root, _make_fingerprints(root, paths))
            _assert_matches_schema(self, res, self.schema)
            raw_json = common.dumps_deterministic(res)

            # No raw secrets anywhere in serialized output
            self.assertNotIn("sk-1234567890", raw_json)
            self.assertNotIn("ghp_1234567890", raw_json)
            self.assertNotIn("super_secret_value", raw_json)

            # Secret filename skipped unread
            self.assertEqual(res["files"][".env"]["analysis_depth"], "metadata-only")
            self.assertIn("skipped sensitive filename", res["files"][".env"]["errors"][0])

            # JS/TS
            ts_entry = res["files"]["web/app.ts"]
            self.assertEqual(ts_entry["analysis_depth"], "lightweight-lexical")
            self.assertEqual(ts_entry["adapter"], "JS_TS_LEXICAL")
            ts_mods = {i["module"] for i in ts_entry["imports"]}
            self.assertEqual(ts_mods, {"react", "./utils", "./cfg"})
            self.assertIn("loadData", ts_entry["exports"])
            self.assertIn("mainHelper", ts_entry["exports"])
            self.assertEqual(ts_entry["references"][0]["kind"], "dynamic-import")

            # SQL
            sql_tables = {s["name"] for s in res["files"]["db/query.sql"]["symbols"]}
            self.assertEqual(sql_tables, {"users", "orders", "audit_log"})

            # Configs
            json_syms = {s["name"]: s for s in res["files"]["cfg/settings.json"]["symbols"]}
            self.assertEqual(set(json_syms.keys()), {"api_key", "host", "port"})
            self.assertTrue(json_syms["api_key"]["secret_like"])
            self.assertIn("[REDACTED]", json_syms["api_key"]["signature"])

            toml_keys = {s["name"] for s in res["files"]["cfg/app.toml"]["symbols"]}
            self.assertEqual(toml_keys, {"secret_token", "server", "title"})

            yaml_keys = {s["name"] for s in res["files"]["cfg/app.yaml"]["symbols"]}
            self.assertEqual(yaml_keys, {"password", "service"})

            # Markdown
            md_entry = res["files"]["docs/guide.md"]
            self.assertEqual([s["name"] for s in md_entry["symbols"]], ["Overview"])
            self.assertEqual(
                {r["target"] for r in md_entry["references"]},
                {"../api.md", "https://example.com", "#overview"},
            )

            # Mermaid
            mmd_entry = res["files"]["docs/flow.mmd"]
            self.assertEqual({s["qualified_name"] for s in mmd_entry["symbols"]}, {"A", "B"})
            self.assertEqual(mmd_entry["references"][0]["source"], "A")
            self.assertEqual(mmd_entry["references"][0]["target"], "B")
            self.assertEqual(mmd_entry["references"][0]["label"], "next")

            # Unsupported
            self.assertEqual(res["files"]["native/lib.rs"]["analysis_depth"], "unsupported")
            self.assertEqual(res["files"]["native/lib.rs"]["adapter"], "UNSUPPORTED")

    def test_oversized_file_guard_and_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            secret_outside = Path(outside) / "leak.py"
            secret_outside.write_text("SECRET = 1\n", encoding="utf-8")

            self._write(root, "big.py", "x = 1\n" * 200)
            link = root / "escape.py"
            os.symlink(secret_outside, link)

            tiny_limits = common.FlowMapLimits(max_ast_bytes=64)
            big_entry = sm.analyze_file(root, "big.py", limits=tiny_limits)
            self.assertEqual(big_entry["analysis_depth"], "metadata-only")
            self.assertTrue(any("max_ast_bytes" in e for e in big_entry["errors"]))

            esc_entry = sm.analyze_file(root, "escape.py")
            self.assertEqual(esc_entry["symbols"], [])
            self.assertTrue(any("symlink escape" in e for e in esc_entry["errors"]))

    def test_default_secret_redaction_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root,
                "auth.py",
                "def connect(api_key: str = 'sk-1234567890abcdefghijklmnop') -> None:\n    pass\n",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sm.main(["--root", str(root), "--file", "auth.py", "--format", "json"])
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()
            self.assertNotIn("sk-1234567890", out_text)
            parsed = json.loads(out_text)
            self.assertEqual(parsed["path"], "auth.py")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = sm.main(["--root", str(root), "--format", "text"])
            self.assertEqual(rc2, 0)
            self.assertIn("mode: full", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
