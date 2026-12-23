"""Regression tests for FlowMap impact --target and --compact (Phase 6.3 L4 fix)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FLOWMAP_PY = Path(__file__).resolve().parents[2] / "skills" / "agentix-flowmap" / "scripts" / "flowmap.py"


class TestImpactTargetFlag(unittest.TestCase):
    def _init_repo(self, root: Path) -> None:
        (root / "pkg").mkdir()
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "pkg" / "core.py").write_text("def core_fn(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
        (root / "pkg" / "consumer.py").write_text(
            "from pkg.core import core_fn\n\ndef run(x: int) -> int:\n    return core_fn(x)\n",
            encoding="utf-8",
        )
        (root / "test_core.py").write_text(
            "from pkg.core import core_fn\n\ndef test_ok():\n    assert core_fn(1) == 2\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@local"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)
        subprocess.run([sys.executable, str(FLOWMAP_PY), "sync", "--apply", "--root", str(root)], check=True, capture_output=True)

    def test_impact_target_on_clean_tree_and_compact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._init_repo(root)

            # Default impact on clean tree reports 0 changed files.
            base = subprocess.run(
                [sys.executable, str(FLOWMAP_PY), "impact", "--root", str(root), "--format", "json"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(base.stdout)["changed_files"], [])

            # --target analyzes reverse dependencies on a clean tree.
            targeted = subprocess.run(
                [
                    sys.executable,
                    str(FLOWMAP_PY),
                    "impact",
                    "--root",
                    str(root),
                    "--target",
                    "pkg/core.py",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(targeted.stdout)
            self.assertEqual(data["changed_files"], ["pkg/core.py"])
            direct_paths = {item.get("path") for item in data["direct_impact"]}
            self.assertIn("pkg/consumer.py", direct_paths)
            test_paths = {item.get("path") for item in data["candidate_tests"]}
            self.assertIn("test_core.py", test_paths)

            # --compact returns slim lists with explicit truncated flag.
            compact = subprocess.run(
                [
                    sys.executable,
                    str(FLOWMAP_PY),
                    "impact",
                    "--root",
                    str(root),
                    "--target",
                    "pkg/core.py",
                    "--compact",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cdata = json.loads(compact.stdout)
            self.assertIn("pkg/consumer.py", cdata["direct_impact"])
            self.assertIn("test_core.py", cdata["candidate_tests"])
            self.assertFalse(cdata["truncated"])
            self.assertNotIn("changed_symbols", cdata)
            self.assertLess(len(compact.stdout), len(targeted.stdout))


if __name__ == "__main__":
    unittest.main()
