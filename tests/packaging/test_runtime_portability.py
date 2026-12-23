"""Release runtime isolation and native locking regressions."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from integration.adapter import AgentixAdapter
from integration import file_lock


class RuntimePortabilityTests(unittest.TestCase):
    def test_project_cannot_replace_default_engine_scripts(self):
        with tempfile.TemporaryDirectory(prefix="agentix unicode é ") as folder:
            project = Path(folder)
            (project / "skills/agentix-knowledge/scripts").mkdir(parents=True)
            (project / "skills/agentix-knowledge/scripts/search.py").write_text("raise RuntimeError('untrusted')")
            adapter = AgentixAdapter(project)
            self.assertNotEqual(adapter.knowledge_root, project / "skills/agentix-knowledge")
            result = adapter.knowledge_search("retry idempotency", top_k=1)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(adapter.repo_root, project.resolve())

    def test_native_lock_serializes_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lock"
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            child = None
            try:
                with file_lock.exclusive_lock(descriptor):
                    source = (
                        "import os,sys\nfrom integration.file_lock import exclusive_lock\n"
                        "descriptor=os.open(sys.argv[1],os.O_RDWR)\n"
                        "print('ready',flush=True)\n"
                        "with exclusive_lock(descriptor): print('acquired',flush=True)\n"
                        "os.close(descriptor)\n"
                    )
                    child = subprocess.Popen([sys.executable, "-c", source, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    self.assertEqual(child.stdout.readline().strip(), "ready")
                    with self.assertRaises(subprocess.TimeoutExpired):
                        child.communicate(timeout=0.25)
                output, errors = child.communicate(timeout=15)
                self.assertEqual(child.returncode, 0, errors)
                self.assertIn("acquired", output)
            finally:
                os.close(descriptor)
                if child is not None:
                    if child.poll() is None:
                        child.kill()
                    child.communicate()

    def test_missing_backend_refuses_writes(self):
        with mock.patch.object(file_lock, "fcntl", None), mock.patch.object(file_lock, "msvcrt", None):
            with self.assertRaises(RuntimeError):
                with file_lock.exclusive_lock(0):
                    self.fail("Lockless write allowed")

    def test_windows_backend_releases_when_body_raises(self):
        with tempfile.TemporaryFile() as stream:
            backend = mock.Mock(LK_LOCK=1, LK_UNLCK=0)
            with mock.patch.object(file_lock, "fcntl", None), mock.patch.object(file_lock, "msvcrt", backend):
                with self.assertRaisesRegex(ValueError, "body"):
                    with file_lock.exclusive_lock(stream.fileno()):
                        raise ValueError("body")
            self.assertEqual(backend.locking.call_args_list, [mock.call(stream.fileno(), 1, 1), mock.call(stream.fileno(), 0, 1)])


if __name__ == "__main__":
    unittest.main()
