"""Guard scientific reporting against misleading grouping and missing data."""

import unittest

from scripts.report_phase_6 import compare, complete_successful_tasks, coverage, metric_value, summarize


def trial(task, config, repetition, tokens, success=True):
    return {
        "trial_id": f"{task}__{config}__r{repetition}", "task_id": task,
        "config_id": config, "repetition": repetition, "execution_order": 1,
        "status": "successful" if success else "failed", "task_success": success,
        "total_tokens": tokens, "token_measurement_status": "platform-reported",
        "model_ids": ["gemini-helium-high"],
    }


class Phase6ReportingTests(unittest.TestCase):
    def test_repetitions_form_one_cluster_per_task(self):
        records = [trial("D01", "A", 1, 100), trial("D01", "A", 2, 300),
                   trial("D01", "E2", 1, 50), trial("D01", "E2", 2, 150),
                   trial("D02", "A", 1, 1000), trial("D02", "E2", 1, 900)]
        result = compare(records, (("E2", "A"),), True)["total_tokens"]["E2_vs_A"]
        self.assertEqual(result["n_task_clusters"], 2)
        self.assertEqual(result["baseline_mean"], 600)
        self.assertEqual(result["task_differences"], {"D01": -100, "D02": -100})

    def test_incomplete_heldout_has_no_inference(self):
        records = [trial(task, config, 1, tokens) for task in ("H01", "H02")
                   for config, tokens in (("A", 100), ("E2", 50))]
        result = compare(records, (("E2", "A"),), False)["total_tokens"]["E2_vs_A"]
        self.assertIsNone(result["p_permutation_exact"])
        self.assertIsNone(result["p_holm"])
        self.assertIsNone(result["bootstrap_ci_95"])
        self.assertEqual(result["relative_change_pct"], -50)

    def test_missing_telemetry_is_not_zero_or_partial_cluster(self):
        missing = trial("D01", "A", 2, 500)
        missing["token_measurement_status"] = "unavailable"
        records = [trial("D01", "A", 1, 100), missing, trial("D01", "E2", 1, 50)]
        self.assertIsNone(metric_value(missing, "total_tokens"))
        result = compare(records, (("E2", "A"),), True)["total_tokens"]["E2_vs_A"]
        self.assertEqual(result["n_task_clusters"], 0)
        self.assertEqual(summarize(records)["A"]["metrics"]["total_tokens"]["trial"]["missing_count"], 1)
        self.assertEqual(summarize(records)["A"]["metrics"]["total_tokens"]["task_mean"]["missing_count"], 1)

    def test_failed_outcomes_remain_in_cost_denominator(self):
        records = [trial("H01", "A", 1, 100, False), trial("H02", "A", 1, 200)]
        self.assertEqual(summarize(records)["A"]["tokens_per_success"], 300)
        self.assertIsNone(summarize(records[:1])["A"]["tokens_per_success"])
        self.assertIsNone(summarize(records)["A"]["cost_usd"])

    def test_unscored_slots_and_identity_validation(self):
        record = trial("H01", "A", 1, 100, False)
        schedule = {"schedule": [record, trial("H01", "E2", 1, 50)]}
        result = coverage([record], schedule)
        self.assertFalse(result["complete"])
        self.assertEqual(result["unscored_trial_ids"], ["H01__E2__r1"])
        with self.assertRaises(ValueError):
            coverage([record, record], schedule)
        with self.assertRaises(ValueError):
            coverage([{**record, "model_ids": ["another-model"]}], schedule)

    def test_terminal_unsuccessful_trials_can_complete_schedule(self):
        records = [trial("H01", "A", 1, 100, False), trial("H01", "E2", 1, 50, False)]
        records[0]["status"] = "timed-out"
        records[1]["status"] = "budget-exhausted"
        self.assertTrue(coverage(records, {"schedule": records})["complete"])

    def test_one_successful_condition_is_not_all_configuration_success(self):
        records = [trial("H01", "A", 1, 100), trial("H01", "E2", 1, 50)]
        schedule = {"schedule": records}
        self.assertEqual(complete_successful_tasks(records[1:], schedule), [])
        self.assertEqual(complete_successful_tasks(records, schedule), ["H01"])


if __name__ == "__main__":
    unittest.main()
