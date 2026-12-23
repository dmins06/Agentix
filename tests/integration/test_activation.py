"""Tests for adaptive zero-subprocess skill activation advisor."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from integration.activation import advise_activation
from integration.contracts import INTEGRATION_VERSION


class ActivationTests(unittest.TestCase):
    def test_version_bumped(self):
        self.assertEqual(INTEGRATION_VERSION, "0.5.1")

    def test_trivial_simple_task_skips_all_optional_engines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.py", "b.py", "c.py"):
                (root / name).write_text("x = 1\n", encoding="utf-8")
            # Warm call after first regex compilation inside classify_task.
            advise_activation(root, "warmup")
            t0 = time.perf_counter()
            res = advise_activation(root, "Fix boundary validation in a.py")
            dt_ms = (time.perf_counter() - t0) * 1000
            self.assertTrue(res["trivial_repo"])
            self.assertFalse(res["use_knowledge"])
            self.assertFalse(res["use_flowmap"])
            self.assertFalse(res["use_recovery"])
            self.assertEqual(res["recommended_commands"], [])
            self.assertLess(dt_ms, 250.0)

    def test_specialized_sql_task_enables_knowledge_only_on_small_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "etl.py").write_text("", encoding="utf-8")
            res = advise_activation(root, "Fix SQLite upsert window function and composite index")
            self.assertTrue(res["use_knowledge"])
            self.assertFalse(res["use_flowmap"])
            self.assertFalse(res["use_recovery"])

    def test_large_repo_and_checkpoint_activate_flowmap_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(8):
                (root / f"mod_{i}.py").write_text("", encoding="utf-8")
            cp_dir = root / ".agentix/memory/checkpoints"
            cp_dir.mkdir(parents=True)
            (cp_dir / "cp-000001-abc.json").write_text(json.dumps({"checkpoint_id": "cp-000001-abc"}), encoding="utf-8")
            res = advise_activation(root, "Resume pending refactor")
            self.assertFalse(res["trivial_repo"])
            self.assertTrue(res["use_flowmap"])
            self.assertTrue(res["use_recovery"])
            self.assertTrue(res["has_checkpoint"])

    def test_legacy_root_checkpoint_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint.json").write_text("{}", encoding="utf-8")
            res = advise_activation(root, "Resume task")
            self.assertTrue(res["use_recovery"])
            self.assertTrue(res["has_legacy_checkpoint"])


if __name__ == "__main__":
    unittest.main()
