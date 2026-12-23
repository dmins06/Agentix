"""Unit tests for Phase 6 transcript telemetry parsing and null-vs-zero semantics."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.runner.telemetry import parse_transcript_telemetry
from evaluation.runner.trial_runner import redact_secrets_simple, validate_trial_record


class TelemetryTests(unittest.TestCase):
    def test_missing_or_empty_transcript_uses_null_not_zero(self):
        res_missing = parse_transcript_telemetry(Path("/nonexistent/transcript.jsonl"))
        self.assertIsNone(res_missing["total_tokens"])
        self.assertIsNone(res_missing["cost_usd"])
        self.assertEqual(res_missing["token_measurement_status"], "telemetry-unavailable")
        self.assertEqual(res_missing["cost_measurement_status"], "unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            res_empty = parse_transcript_telemetry(empty)
            self.assertIsNone(res_empty["total_tokens"])
            self.assertEqual(res_empty["token_measurement_status"], "telemetry-unavailable")

    def test_exact_sum_no_double_counting_and_repeated_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "t.jsonl"
            events = [
                {
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-helium-high",
                    "created_at": "2026-12-23T01:00:00Z",
                    "input_tokens": 1000,
                    "cache_read_tokens": 500,
                    "output_tokens": 200,
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": "/tmp/ws/a.py"}},
                        {"name": "read_file", "args": {"Path": "/tmp/ws/b.py"}},
                    ],
                },
                {
                    "type": "PLANNER_RESPONSE",
                    "model": "gemini-helium-high",
                    "created_at": "2026-12-23T01:00:10Z",
                    "input_tokens": 400,
                    "cache_read_tokens": 1200,
                    "output_tokens": 100,
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": "/tmp/ws/a.py"}},
                        {"name": "run_command", "args": {"CommandLine": "python3 -m unittest"}},
                    ],
                },
            ]
            tpath.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            res = parse_transcript_telemetry(tpath)
            self.assertEqual(res["token_measurement_status"], "platform-reported")
            self.assertEqual(res["uncached_input_tokens"], 1400)
            self.assertEqual(res["cached_input_tokens"], 1700)
            self.assertEqual(res["total_input_tokens"], 3100)
            self.assertEqual(res["output_tokens"], 300)
            self.assertEqual(res["total_tokens"], 3400)
            self.assertEqual(res["model_requests"], 2)
            self.assertEqual(res["tool_calls_total"], 4)
            self.assertEqual(res["total_file_reads"], 3)
            self.assertEqual(res["unique_files_accessed"], 2)
            self.assertEqual(res["repeated_file_reads"], 1)
            self.assertEqual(res["wall_clock_s"], 10.0)
            self.assertIsNone(res["cost_usd"])

    def test_validate_trial_record_rejects_zero_for_unavailable_tokens(self):
        bad = {
            "experiment_id": "exp-1",
            "protocol_version": "agentix-phase-6-v1",
            "trial_id": "t1",
            "task_id": "P01",
            "category": "simple-dev",
            "difficulty": "easy",
            "configuration": "A",
            "repetition": 0,
            "execution_order": 0,
            "trial_status": "failed",
            "task_success": False,
            "correctness_score": 0.0,
            "token_measurement_status": "telemetry-unavailable",
            "total_tokens": 0,
            "cost_measurement_status": "unavailable",
            "cost_usd": None,
        }
        v = validate_trial_record(bad)
        self.assertFalse(v["valid"])

    def test_secret_redaction(self):
        fake = "sk-FAKEUNITTEST0000000000000000"
        self.assertNotIn(fake, redact_secrets_simple(f"OPENAI_API_KEY={fake}"))


if __name__ == "__main__":
    unittest.main()
