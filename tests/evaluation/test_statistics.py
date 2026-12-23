"""Unit tests for Phase 6 aggregation and statistical analysis."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.analysis.aggregate import aggregate_trials, safe_div, safe_pct_reduction, safe_speedup
from evaluation.analysis.statistics import (
    analyze_paired_comparisons,
    cliffs_delta,
    exact_mcnemar_p,
    exact_paired_permutation_p,
    friedman_test,
    hedges_g_paired,
    holm_bonferroni,
    paired_bootstrap_ci,
)


class StatisticsTests(unittest.TestCase):
    def test_safe_helpers_handle_zero_denominators(self):
        self.assertIsNone(safe_div(5, 0))
        self.assertIsNone(safe_pct_reduction(0, 10))
        self.assertEqual(safe_pct_reduction(100, 75), 25.0)
        self.assertEqual(safe_pct_reduction(100, 120), -20.0)
        self.assertIsNone(safe_speedup(10, 0))
        self.assertEqual(safe_speedup(10, 5), 2.0)

    def test_bootstrap_permutation_mcnemar_holm_and_friedman(self):
        ci = paired_bootstrap_ci([-100.0, -80.0, -120.0, -90.0], n_boot=500, seed=42)
        self.assertIsNotNone(ci["ci_low"])
        self.assertLess(ci["ci_high"], 0.0)
        self.assertIsNone(exact_paired_permutation_p([1.0]))
        self.assertAlmostEqual(exact_paired_permutation_p([0.0, 0.0, 0.0]), 1.0)
        self.assertIsNone(exact_mcnemar_p(0, 0))
        self.assertAlmostEqual(exact_mcnemar_p(6, 0), 2 * (0.5 ** 6))
        self.assertEqual(cliffs_delta([10, 11], [1, 2]), 1.0)
        self.assertIsNotNone(hedges_g_paired([1.0, 2.0, 3.0]))
        adj = holm_bonferroni({"p1": 0.01, "p2": 0.04, "p3": None})
        self.assertAlmostEqual(adj["p1"], 0.02)
        self.assertAlmostEqual(adj["p2"], 0.04)
        self.assertIsNone(adj["p3"])
        ft = friedman_test([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
        self.assertIsNotNone(ft)
        self.assertTrue(ft["estimable"])
        self.assertLess(ft["p_value"], 0.05)

        ft_const = friedman_test([[1.0, 1.0, 1.0, 1.0, 1.0]] * 4)
        self.assertIsNotNone(ft_const)
        self.assertFalse(ft_const["estimable"])
        self.assertIsNone(ft_const["statistic"])
        self.assertIsNone(ft_const["p_value"])
        self.assertEqual(ft_const["note"], "degenerate_zero_variance")

    def test_aggregate_excludes_contaminated_and_keeps_failures_in_denominator(self):
        recs = [
            {"trial_id": "t1", "task_id": "P01", "configuration": "A", "difficulty": "easy", "start_mode": "cold-start", "category": "cat1", "trial_status": "successful", "task_success": True, "correctness_score": 1.0, "tests_passed": 5, "tests_total": 5, "total_tokens": 1000, "token_measurement_status": "platform-reported", "cost_usd": None, "wall_clock_s": 10.0, "tool_calls_total": 4, "unique_files_accessed": 2, "total_file_reads": 2, "repeated_file_reads": 0, "error_count": 0, "hallucination_count": 0},
            {"trial_id": "t2", "task_id": "P02", "configuration": "A", "difficulty": "medium", "start_mode": "warm-start", "category": "cat2", "trial_status": "failed", "task_success": False, "correctness_score": 0.2, "tests_passed": 1, "tests_total": 5, "total_tokens": 2000, "token_measurement_status": "platform-reported", "cost_usd": None, "wall_clock_s": 20.0, "tool_calls_total": 8, "unique_files_accessed": 6, "total_file_reads": 7, "repeated_file_reads": 1, "error_count": 2, "hallucination_count": 0},
            {"trial_id": "t3", "task_id": "P03", "configuration": "A", "difficulty": "medium", "start_mode": "cold-start", "category": "cat3", "trial_status": "contaminated", "task_success": True, "correctness_score": 1.0, "tests_passed": 3, "tests_total": 3, "total_tokens": 500, "token_measurement_status": "platform-reported", "cost_usd": None, "wall_clock_s": 5.0, "tool_calls_total": 2, "unique_files_accessed": 1, "total_file_reads": 1, "repeated_file_reads": 0, "error_count": 0, "hallucination_count": 0},
            {"trial_id": "t4", "task_id": "P01", "configuration": "E", "difficulty": "easy", "start_mode": "cold-start", "category": "cat1", "trial_status": "successful", "task_success": True, "correctness_score": 1.0, "tests_passed": 5, "tests_total": 5, "total_tokens": None, "token_measurement_status": "telemetry-unavailable", "cost_usd": None, "wall_clock_s": 8.0, "tool_calls_total": 3, "unique_files_accessed": 2, "total_file_reads": 2, "repeated_file_reads": 0, "error_count": 0, "hallucination_count": 0},
        ]
        agg = aggregate_trials(recs)
        self.assertEqual(len(agg["excluded_records"]), 1)
        cfg_a = agg["by_config"]["A"]
        self.assertEqual(cfg_a["n_clean"], 2)
        self.assertAlmostEqual(cfg_a["task_success_rate"], 0.5)
        self.assertEqual(cfg_a["tokens_per_success"], 3000.0)
        self.assertIsNone(cfg_a["cost_per_success"])
        self.assertEqual(agg["by_config"]["E"]["total_tokens"]["missing_count"], 1)
        st = analyze_paired_comparisons(recs, exploratory_threshold=10)
        self.assertTrue(st["exploratory_only"])


if __name__ == "__main__":
    unittest.main()
