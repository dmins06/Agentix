"""CLI and benchmark suite integrity tests for Phase 6 evaluation."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "evaluation.cli", *args], cwd=ROOT, capture_output=True, text=True, check=False)


class CliAndTasksTests(unittest.TestCase):
    def test_validate_capabilities_plan_and_dry_run(self):
        self.assertEqual(_cli("capabilities", "--format", "json").returncode, 0)
        v = _cli("validate", "--format", "json")
        self.assertEqual(v.returncode, 0, v.stderr)
        data = json.loads(v.stdout)
        self.assertEqual(data["tasks_checked"], 21)
        p = _cli("plan", "--profile", "pilot", "--reps", "1", "--format", "json")
        self.assertEqual(p.returncode, 0, p.stderr)
        sched = json.loads(p.stdout)
        self.assertEqual(len(sched["schedule"]), 25)
        r = _cli("run", "--profile", "pilot", "--dry-run", "--format", "text")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotEqual(_cli("run", "--profile", "pilot", "--no-dry-run").returncode, 0)

    def test_no_hidden_tests_inside_fixtures(self):
        for p in (ROOT / "evaluation/fixtures").rglob("test_*.py"):
            # Ensure hidden tests never leaked into fixture dirs
            self.assertNotIn("hidden_tests", str(p))
            self.assertFalse(p.name.startswith("test_P0"))
            self.assertFalse(p.name.startswith("test_H0"))
            self.assertFalse(p.name.startswith("test_H1"))
            self.assertFalse(p.name.startswith("test_D0"))


if __name__ == "__main__":
    unittest.main()
