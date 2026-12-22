"""End-to-end CLI integration tests for skills/agentix-flowmap/scripts/flowmap.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[2] / "skills/agentix-flowmap/scripts/flowmap.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, check=False)


class FlowMapCLIIntegrationTests(unittest.TestCase):
    def test_full_lifecycle_in_temp_git_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
            (repo / "app.py").write_text("import helper\ndef run():\n    return helper.val()\n", encoding="utf-8")
            (repo / "helper.py").write_text("def val():\n    return 42\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

            # 1. Missing map initially
            r = _run("status", "--root", str(repo))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["freshness_status"], "missing-map")
            r_strict = _run("status", "--root", str(repo), "--fail-on-stale")
            self.assertEqual(r_strict.returncode, 2)

            # 2. Dry-run creates no files
            r_dry = _run("sync", "--root", str(repo), "--full", "--dry-run")
            self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
            self.assertFalse((repo / ".agentix/snapshots/current.json").exists())

            # 3. Apply creates snapshot & generated maps -> fresh
            r_apply = _run("sync", "--root", str(repo), "--full", "--apply")
            self.assertEqual(r_apply.returncode, 0, r_apply.stderr)
            self.assertEqual(json.loads(_run("status", "--root", str(repo)).stdout)["freshness_status"], "fresh")
            self.assertEqual(_run("validate", "--root", str(repo)).returncode, 0)

            # 4. Inspect symbols, dependencies (JSON + Mermaid), context, handoff, drift
            sym = json.loads(_run("symbols", "--root", str(repo), "--file", "app.py").stdout)
            self.assertEqual(sym["path"], "app.py")
            mmd = _run("dependencies", "--root", str(repo), "--mermaid")
            self.assertEqual(mmd.returncode, 0)
            self.assertTrue(mmd.stdout.startswith("flowchart TD"))
            deps = json.loads(_run("dependencies", "--root", str(repo), "--file", "app.py", "--direction", "forward").stdout)
            self.assertEqual(deps["node"], "app.py")
            self.assertIn("helper.py", deps["direct"])
            ctx = json.loads(_run("context", "--root", str(repo), "--task", "update helper", "--budget", "4096").stdout)
            self.assertEqual(ctx["status"], "ok")
            drift = json.loads(_run("drift", "--root", str(repo)).stdout)
            self.assertIn(drift["status"], {"clean", "drift-detected"})

            # 5. Modify helper.py -> stale -> impact -> incremental sync -> fresh
            (repo / "helper.py").write_text("def val():\n    return 99\n", encoding="utf-8")
            self.assertEqual(json.loads(_run("status", "--root", str(repo)).stdout)["freshness_status"], "stale")
            imp = json.loads(_run("impact", "--root", str(repo)).stdout)
            self.assertIn("helper.py", imp["changed_files"])
            inc = json.loads(_run("sync", "--root", str(repo), "--apply").stdout)
            self.assertEqual(inc["sync_mode"], "incremental")
            self.assertEqual(json.loads(_run("status", "--root", str(repo)).stdout)["freshness_status"], "fresh")
            self.assertEqual(_run("handoff", "--root", str(repo), "--apply").returncode, 0)


if __name__ == "__main__":
    unittest.main()
