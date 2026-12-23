"""Regression tests for search.py v1.1.0 compact-provenance budget fallback."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "skills/agentix-knowledge/scripts"
sys.path.insert(0, str(SCRIPTS))

import search


class SearchBudgetRegressionTests(unittest.TestCase):
    def test_version_is_1_1_0(self):
        self.assertEqual(search.SEARCH_ENGINE_VERSION, "1.1.0")

    def test_real_pilot_queries_fit_budget_2048_metadata_and_summary(self):
        cases = [
            ("numpy time series", "metadata"),
            ("sqlite upsert window function composite index explain query plan", "summary"),
            ("sqlite upsert window function composite index explain query plan", "metadata"),
            ("time series lag leakage smape mase expanding window", "summary"),
            ("python queue retry backoff worker", "metadata"),
        ]
        for query, mode in cases:
            for fmt in ("text", "json"):
                with self.subTest(query=query, mode=mode, fmt=fmt):
                    payload, rendered = search.search(
                        ROOT / "skills/agentix-knowledge",
                        query,
                        top_k=3,
                        mode=mode,
                        budget=2048,
                        output_format=fmt,
                    )
                    self.assertEqual(payload["status"], "ok")
                    self.assertGreaterEqual(len(payload["results"]), 1)
                    self.assertLessEqual(len(rendered.encode("utf-8")), 2048)
                    row = payload["results"][0]
                    for req in ("id", "title", "domain", "verification_status", "last_verified", "path", "score"):
                        self.assertIn(req, row)
                    if row.get("compacted"):
                        self.assertIn("source_count", row)
                        self.assertIn("source_urls", row)
                    if fmt == "json":
                        self.assertEqual(json.loads(rendered), payload)

    def test_section_mode_and_small_budgets_preserve_utf8_boundaries(self):
        for budget in (1024, 1536, 2048):
            with self.subTest(budget=budget):
                payload, rendered = search.search(
                    ROOT / "skills/agentix-knowledge",
                    "sqlite query optimization",
                    top_k=2,
                    mode="section",
                    section="implementation",
                    budget=budget,
                    output_format="json",
                )
                size = len(rendered.encode("utf-8"))
                self.assertLessEqual(size, budget)
                self.assertEqual(json.loads(rendered), payload)
                if payload["results"]:
                    self.assertIn("id", payload["results"][0])
                    self.assertIn("path", payload["results"][0])

    def test_unicode_vietnamese_budget_boundary(self):
        payload, rendered = search.search(
            ROOT / "skills/agentix-knowledge",
            "vietnamese tokenization diacritics",
            top_k=2,
            mode="summary",
            budget=2048,
            output_format="json",
        )
        self.assertEqual(payload["status"], "ok")
        self.assertLessEqual(len(rendered.encode("utf-8")), 2048)
        self.assertEqual(json.loads(rendered), payload)

    def test_no_results_and_tiny_envelope_budget(self):
        p_none, _ = search.search(ROOT / "skills/agentix-knowledge", "zzznonexistenttopic999", budget=2048)
        self.assertEqual(p_none["status"], "no-results")
        self.assertEqual(p_none["reason"], "no-match")
        p_tiny, out_tiny = search.search(ROOT / "skills/agentix-knowledge", "sqlite", budget=512, output_format="json")
        self.assertLessEqual(len(out_tiny.encode("utf-8")), 512)
        self.assertEqual(p_tiny["status"], "budget-exhausted")


if __name__ == "__main__":
    unittest.main()
