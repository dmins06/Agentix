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
        self.assertTrue(BENCHMARK.metrics(['irrelevant'], [], 3)['false_positive_query'])
        self.assertIsNone(BENCHMARK.metrics([], ['missing'], 3)['false_positive_query'])

    def test_summary_separates_false_positives_and_missing_results(self):
        def row(returned, relevant, status):
            return {**BENCHMARK.metrics(returned, relevant, 3), 'returned_ids': returned,
                    'relevant_ids': relevant, 'retrieval_status': status,
                    'latency_ms_median': 2., 'context_bytes': 100, 'estimated_tokens': 25}
        summary = BENCHMARK.summarize([
            row(['r', 'wrong'], ['r'], 'ok'), row([], ['r'], 'budget-exhausted'),
            row([], [], 'no-results'), row(['wrong'], [], 'ok')])
        self.assertEqual(summary['hit_at_1_covered'], 0.5)
        self.assertEqual(summary['mean_precision_at_k_covered'], 1 / 6)
        self.assertEqual(summary['mean_precision_returned_covered_nonempty'], 0.5)
        self.assertEqual(summary['precision_returned_denominator_queries'], 1)
        self.assertEqual(summary['false_positive_rate_unsupported'], 0.5)
        self.assertEqual(summary['gap_no_result_count'], 1)
        self.assertEqual(summary['covered_no_result_count'], 1)
        self.assertEqual(summary['status_counts']['budget-exhausted'], 1)


if __name__ == '__main__':
    unittest.main()
