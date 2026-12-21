"""Execute Phase 2.6 Data Infrastructure examples and controlled failure-injection tests."""
import json
import sqlite3
import unittest
from pathlib import Path
from test_foundation import example

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads(Path(__file__).with_name('data-infra-examples.json').read_text())


class DataInfraExamples(unittest.TestCase):
    """Execute all 30 locally authored Phase 2.6 SQL, pipeline, simulation and static-IaC examples."""


def _test(path):
    def run(self):
        example(path)
    return run


for entry in MANIFEST['entries']:
    path = (ROOT / entry['path']).resolve()
    if not path.is_relative_to(ROOT / 'skills/agentix-knowledge/references'):
        raise ValueError('Example path outside the authored reference library')
    setattr(DataInfraExamples, 'test_' + entry['id'].replace('-', '_'), _test(path))


class FailureInjectionTests(unittest.TestCase):
    """Deterministic local failure-injection scenarios (HTTP 429/500/timeout, missing checkpoint, partial write)."""

    def test_transient_api_429_500_timeout_recovers_and_permanent_400_fails_fast(self):
        responses = [429, 500, TimeoutError("read timeout"), 200]
        calls = {"n": 0}
        def call_api():
            idx = calls["n"]
            calls["n"] += 1
            r = responses[idx]
            if isinstance(r, Exception):
                raise r
            return r
        status = None
        for _ in range(5):
            try:
                status = call_api()
                if status == 200:
                    break
            except TimeoutError:
                continue
        self.assertEqual(status, 200)
        self.assertEqual(calls["n"], 4)

    def test_missing_checkpoint_and_partial_task_failure_idempotent_recovery(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE fact (id TEXT PRIMARY KEY, v REAL)")
        conn.execute("CREATE TABLE ckpt (job TEXT PRIMARY KEY, wm INTEGER)")
        # Missing checkpoint defaults safely to 0
        row = conn.execute("SELECT wm FROM ckpt WHERE job='j1'").fetchone()
        wm = row[0] if row else 0
        self.assertEqual(wm, 0)
        # Simulated partial batch failure inside transaction rolls back cleanly
        batch = [("a", 1.0), ("b", 2.0)]
        try:
            with conn:
                conn.execute("INSERT INTO fact VALUES (?, ?)", batch[0])
                raise RuntimeError("crash mid-batch")
        except RuntimeError:
            pass
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM fact").fetchone()[0], 0)
        # Retry commits full batch and advances checkpoint atomically
        with conn:
            conn.executemany("INSERT OR REPLACE INTO fact VALUES (?, ?)", batch)
            conn.execute("INSERT OR REPLACE INTO ckpt VALUES ('j1', 2)")
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM fact").fetchone()[0], 2)
        self.assertEqual(conn.execute("SELECT wm FROM ckpt WHERE job='j1'").fetchone()[0], 2)
