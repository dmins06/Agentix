"""Reproduce Phase 6 descriptive results without executing or overwriting trials."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.analysis.aggregate import get_exclusion_reasons, numeric_summary
from evaluation.analysis.statistics import (
    cliffs_delta,
    exact_mcnemar_p,
    exact_paired_permutation_p,
    hedges_g_paired,
    holm_bonferroni,
    paired_bootstrap_ci,
)

METRICS = (
    "total_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens",
    "model_requests", "tool_calls_total", "unique_files_accessed",
    "total_file_reads", "repeated_file_reads", "correctness_score", "task_success",
    "error_count", "hallucination_count", "wall_clock_s", "constraint_violations",
)
PAIRS = {
    "paired": (("E2", "E"), ("E2", "A"), ("E", "A")),
    "heldout": (("E2", "A"), ("B", "A"), ("C", "B"), ("D", "B"), ("E2", "B")),
}


def metric_value(record, metric):
    value = record.get(metric)
    if metric == "task_success":
        return float(value) if isinstance(value, bool) else None
    if metric.endswith("tokens") and record.get("token_measurement_status") != "platform-reported":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def load_records(root, cohort):
    records = []
    for path in sorted((root / "evaluation/results/raw" / cohort).glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("trial_id") != path.stem:
            raise ValueError(f"Trial identity does not match filename: {path}")
        records.append(record)
    return records


def coverage(records, schedule):
    expected = {entry["trial_id"] for entry in schedule["schedule"]}
    observed = [record["trial_id"] for record in records]
    if len(expected) != len(schedule["schedule"]) or len(set(observed)) != len(observed):
        raise ValueError("Duplicate trial identity")
    if set(observed) - expected:
        raise ValueError("Unscheduled trial records present")
    entries = {entry["trial_id"]: entry for entry in schedule["schedule"]}
    for record in records:
        for field in ("task_id", "config_id", "repetition", "execution_order"):
            if record.get(field) != entries[record["trial_id"]].get(field):
                raise ValueError(f"Schedule mismatch: {record['trial_id']} {field}")
        if record.get("model_ids") != ["gemini-helium-high"]:
            raise ValueError(f"Unexpected model: {record['trial_id']}")
    unscored = [entry["trial_id"] for entry in schedule["schedule"] if entry["trial_id"] not in observed]
    terminal = {"successful", "failed", "partially-successful", "timed-out", "budget-exhausted"}
    complete = not unscored and all(record.get("status") in terminal for record in records)
    return {
        "planned": len(expected), "records_present": len(records),
        "complete": complete, "unscored_trial_ids": unscored,
        "unscored_note": "Missing scores do not establish whether a trial was attempted; reconcile host logs before retrying.",
    }


def task_means(records, metric):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["task_id"], record["config_id"])].append(metric_value(record, metric))
    return {
        key: statistics.fmean(values) if values and all(value is not None for value in values) else None
        for key, values in grouped.items()
    }


def complete_successful_tasks(records, schedule):
    expected_by_task = defaultdict(set)
    for entry in schedule["schedule"]:
        expected_by_task[entry["task_id"]].add(entry["trial_id"])
    successful = {record["trial_id"] for record in records
                  if record.get("task_success") is True and not get_exclusion_reasons(record)}
    return sorted(task for task, expected in expected_by_task.items() if expected <= successful)


def summarize(records):
    output = {}
    for config in sorted({record["config_id"] for record in records}):
        rows = [record for record in records if record["config_id"] == config]
        clean = [record for record in rows if not get_exclusion_reasons(record)]
        success_count = sum(record.get("task_success") is True for record in clean)
        metrics = {}
        for metric in METRICS:
            metrics[metric] = {
                "trial": numeric_summary([metric_value(record, metric) for record in clean]),
                "task_mean": numeric_summary(list(task_means(clean, metric).values())),
            }
        token_stats = metrics["total_tokens"]["trial"]
        token_reason = "zero_successes" if not success_count else (
            "incomplete_token_telemetry" if token_stats["missing_count"] else None
        )
        output[config] = {
            "records": len(rows), "clean_records": len(clean),
            "excluded_trial_ids": [record["trial_id"] for record in rows if get_exclusion_reasons(record)],
            "tasks": sorted({record["task_id"] for record in clean}),
            "successful_records": success_count, "metrics": metrics,
            "tokens_per_success": token_stats["sum"] / success_count if token_reason is None else None,
            "tokens_per_success_unavailable_reason": token_reason,
            "cost_usd": None, "cost_measurement_status": "unavailable",
        }
    return output


def compare(records, pairs, allow_inference):
    clean = [record for record in records if not get_exclusion_reasons(record)]
    output = {}
    for metric in METRICS:
        means = {key: value for key, value in task_means(clean, metric).items() if value is not None}
        comparisons = {}
        for treatment, baseline in pairs:
            task_ids = sorted({task for task, config in means if config == baseline and (task, treatment) in means})
            base_values = [means[(task, baseline)] for task in task_ids]
            treat_values = [means[(task, treatment)] for task in task_ids]
            differences = [treat - base for treat, base in zip(treat_values, base_values)]
            base_mean = statistics.fmean(base_values) if base_values else None
            treat_mean = statistics.fmean(treat_values) if treat_values else None
            reason = None
            if not allow_inference:
                reason = "heldout_incomplete_inference_deferred"
            elif len(task_ids) < 2:
                reason = "fewer_than_two_task_clusters"
            elif all(value == 0 for value in differences):
                reason = "degenerate_zero_difference"
            bootstrap = paired_bootstrap_ci(differences, seed=20261224) if reason is None else None
            comparisons[f"{treatment}_vs_{baseline}"] = {
                "treatment": treatment, "baseline": baseline, "task_ids": task_ids,
                "n_task_clusters": len(task_ids),
                "baseline_mean": base_mean, "treatment_mean": treat_mean,
                "task_differences": dict(zip(task_ids, differences)),
                "difference_summary": numeric_summary(differences),
                "relative_change_pct": 100 * (treat_mean - base_mean) / base_mean if base_mean not in (None, 0) else None,
                "relative_change_unavailable_reason": "zero_or_missing_baseline" if base_mean in (None, 0) else None,
                "bootstrap_ci_95": bootstrap,
                "p_permutation_exact": exact_paired_permutation_p(differences) if reason is None else None,
                "p_holm": None,
                "cliffs_delta_unpaired_descriptive": cliffs_delta(treat_values, base_values) if reason is None else None,
                "hedges_g_paired": hedges_g_paired(differences) if reason is None else None,
                "inference_unavailable_reason": reason,
                "exploratory_only": True,
            }
            if metric == "task_success":
                relevant = [record for record in clean if record["task_id"] in task_ids and record["config_id"] in (baseline, treatment)]
                single_rep = len(relevant) == 2 * len(task_ids)
                base_only = sum(base == 1 and treat == 0 for base, treat in zip(base_values, treat_values))
                treat_only = sum(base == 0 and treat == 1 for base, treat in zip(base_values, treat_values))
                comparisons[f"{treatment}_vs_{baseline}"].update({
                    "mcnemar_p": exact_mcnemar_p(base_only, treat_only) if single_rep and reason is None else None,
                    "mcnemar_note": "Single-repetition discordant pairs only; null for repeated, incomplete or degenerate comparisons.",
                })
        adjusted = holm_bonferroni({name: entry["p_permutation_exact"] for name, entry in comparisons.items()})
        for name, adjusted_value in adjusted.items():
            comparisons[name]["p_holm"] = adjusted_value
        output[metric] = comparisons
    return output


def build_report(root):
    cohorts = {name: load_records(root, name) for name in ("pilot", "calibration", "paired", "heldout")}
    coverage_by_stage = {}
    schedules = {}
    for stage in ("paired", "heldout"):
        schedule = json.loads((root / f"docs/evaluation/phase-6-{stage}-schedule.json").read_text())
        schedules[stage] = schedule
        coverage_by_stage[stage] = coverage(cohorts[stage], schedule)
    if sum(value["planned"] for value in coverage_by_stage.values()) != 74:
        raise ValueError("Unexpected primary trial budget")
    stages = {}
    for stage, pairs in PAIRS.items():
        rows = cohorts[stage]
        successful_tasks = complete_successful_tasks(rows, schedules[stage])
        stages[stage] = {
            "coverage": coverage_by_stage[stage], "by_config": summarize(rows),
            "comparisons": compare(rows, pairs, coverage_by_stage[stage]["complete"]),
            "mutually_successful_comparisons": {
                f"{treatment}_vs_{baseline}": compare(
                    [record for record in rows if record["config_id"] in (treatment, baseline)
                     and all(other.get("task_success") is True for other in rows
                             if other["task_id"] == record["task_id"] and other["config_id"] in (treatment, baseline))],
                    ((treatment, baseline),), coverage_by_stage[stage]["complete"],
                ) for treatment, baseline in pairs
            },
            "all_config_successful_task_ids": sorted(successful_tasks),
            "by_start_mode": {mode: summarize([record for record in rows if record.get("start_mode") == mode])
                              for mode in ("cold-start", "warm-start")},
            "by_category": {category: summarize([record for record in rows if record.get("category") == category])
                            for category in sorted({record.get("category", "unknown") for record in rows})},
        }
    inputs = sorted((root / "evaluation/results/raw").glob("*/*.json"))
    inputs += [root / f"docs/evaluation/phase-6-{stage}-schedule.json" for stage in PAIRS]
    inputs += [root / "docs/evaluation/phase-6-paired-results.json"]
    ledger_path = root / "docs/evaluation/phase-6-attempt-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else None
    if ledger_path.exists():
        inputs.append(ledger_path)
        primary_rows = cohorts["paired"] + cohorts["heldout"]
        if ledger["scored_primary_slots"] != len(primary_rows):
            raise ValueError("Attempt ledger scored count is stale; reconcile before reporting")
        if ledger["scored_tokens"] != sum(record["total_tokens"] for record in primary_rows):
            raise ValueError("Attempt ledger scored tokens disagree with raw records")
        if ledger["launched_primary_slots_observed"] > 74:
            raise ValueError("Observed primary launches exceed approved limit")
    inputs.append(root / "scripts/report_phase_6.py")
    return {
        "schema_version": 1, "status": "interim_incomplete" if not all(value["complete"] for value in coverage_by_stage.values()) else "analysis_ready_for_final_audit",
        "exploratory_only": True, "primary_trial_limit": 74,
        "attempt_accounting": ledger,
        "methods": {
            "unit": "task-level mean across repetitions; complete observed metric values required within a task/config",
            "difference_direction": "treatment minus baseline; negative relative change means fewer tokens/errors/time",
            "holm_family": "within each metric and stage; paired includes original E_vs_A comparison for continuity; no across-metric correction",
            "bootstrap": "2000 task-cluster resamples, percentile 95% CI, seed 20261224; very small N limits interpretation",
            "test": "exact two-sided sign-flip permutation; supplementary single-repetition McNemar",
            "effects": "paired Hedges g_z; Cliff delta is unpaired descriptive and does not exploit matching",
            "heldout_inference": "deferred until all scheduled records have terminal task outcomes; missing attempts require reconciliation",
            "equivalence": "not inferred from nonsignificance; no confirmatory claim",
        },
        "stages": stages,
        "historical_cohorts": {name: summarize(cohorts[name]) for name in ("pilot", "calibration")},
        "e2_behavior": {
            "profiles": dict(Counter(record.get("diagnostics", {}).get("execution_profile_seen", "unavailable") for record in cohorts["paired"] if record["config_id"] == "E2")),
            "records": [{"trial_id": record["trial_id"], "diagnostics": record.get("diagnostics", {})}
                        for record in cohorts["paired"] if record["config_id"] == "E2"],
            "limits": "Preflight/profile/tool-use proxies only; cross-process context reuse and duplicate-query prevention are not directly instrumented in these trial records.",
        },
        "input_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
    }


def generate_figures(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = output_dir / "figures_final"
    destination.mkdir(exist_ok=True)
    paired = report["stages"]["paired"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, baseline in zip(axes, ("A", "E")):
        comparison = paired["comparisons"]["total_tokens"][f"E2_vs_{baseline}"]
        task_ids = comparison["task_ids"]
        differences = list(comparison["task_differences"].values())
        axis.bar(task_ids, differences, color="#147d92")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set(title=f"E2 minus {baseline}: {len(task_ids)} task clusters", ylabel="Total token difference (mean across repetitions)")
    figure.suptitle("Stage 1 paired optimization — exploratory; no confirmatory claim")
    figure.savefig(destination / "paired_token_differences.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    coverage_values = [report["stages"][stage]["coverage"] for stage in ("paired", "heldout")]
    labels = ["Stage 1 paired", "Stage 2 held-out"]
    scored = [value["records_present"] for value in coverage_values]
    missing = [value["planned"] - value["records_present"] for value in coverage_values]
    axis.barh(labels, scored, label="Scored records", color="#147d92")
    axis.barh(labels, missing, left=scored, label="Unscored; attempt status unresolved", color="#d7dce1")
    axis.set(xlabel="Scheduled primary trials", title="Phase 6.4 coverage — unscored trials are not zero-valued outcomes")
    axis.legend(loc="lower right", fontsize=8)
    figure.savefig(destination / "trial_coverage.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/evaluation")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    report = build_report(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    heldout = {
        "schema_version": 1, "status": report["status"], "exploratory_only": True,
        "model_id": "gemini-helium-high", "cost_usd": None, "cost_measurement_status": "unavailable",
        **report["stages"]["heldout"],
    }
    for filename, payload in (("phase-6-statistical-results.json", report), ("phase-6-heldout-results.json", heldout)):
        (args.output_dir / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if args.figures:
        generate_figures(report, args.output_dir)
    print(json.dumps({"status": report["status"], "coverage": {stage: values["coverage"] for stage, values in report["stages"].items()}}, indent=2))


if __name__ == "__main__":
    main()
