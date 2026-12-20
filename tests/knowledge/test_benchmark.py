"""Keep retrieval metrics honest for partial output and coverage gaps."""

import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).resolve().parents[2] / 'scripts/benchmark_knowledge.py'
SPEC = importlib.util.spec_from_file_location('benchmark_knowledge', PATH)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


class BenchmarkMetricTests(unittest.TestCase):
    def test_partial_output_denominators(self):
        result = BENCHMARK.metrics(['relevant'], ['relevant', 'missing'], 3)
        self.assertEqual(result['precision_at_k'], 1 / 3)
        self.assertEqual(result['precision_returned'], 1)
        self.assertEqual(result['recall'], 0.5)
        self.assertEqual(result['hit_at_1'], 1)

    def test_coverage_gap_is_not_perfect_recall(self):
        result = BENCHMARK.metrics([], [], 3)
        self.assertIsNone(result['recall'])
        self.assertIsNone(result['hit_at_1'])
        self.assertTrue(result['gap_returned_no_results'])
        self.assertFalse(BENCHMARK.metrics(['irrelevant'], [], 3)['gap_returned_no_results'])


if __name__ == '__main__':
    unittest.main()
