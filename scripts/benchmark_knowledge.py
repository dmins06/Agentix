#!/usr/bin/env python3
"""Measure local retrieval against declared relevance sets; no agent task runs."""

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'skills/agentix-knowledge/scripts'))
from common import ROOT, build_catalog, generated_files, read_json, stale_artifacts
from search import search


def metrics(returned, relevant, top_k):
    true_positives = len(set(returned) & set(relevant))
    return {
        'precision_at_k': true_positives / top_k,
        'precision_returned': true_positives / len(returned) if returned else None,
        'recall': true_positives / len(relevant) if relevant else None,
        'hit_at_1': int(bool(returned) and returned[0] in relevant) if relevant else None,
        'gap_returned_no_results': not returned if not relevant else None,
        'false_positive_query': bool(returned) if not relevant else None,
    }


def summarize(rows):
    """Macro query metrics; precision excludes undefined empty-result ratios."""
    covered = [row for row in rows if row['relevant_ids']]
    gaps = [row for row in rows if not row['relevant_ids']]
    nonempty = [row for row in covered if row['precision_returned'] is not None]
    return {
        'scenarios': len(rows), 'covered_scenarios': len(covered), 'coverage_gaps': len(gaps),
        'mean_recall_covered': statistics.mean(row['recall'] for row in covered) if covered else None,
        'hit_at_1_covered': statistics.mean(row['hit_at_1'] for row in covered) if covered else None,
        'mean_precision_at_k_covered': statistics.mean(row['precision_at_k'] for row in covered) if covered else None,
        'mean_precision_returned_covered_nonempty': statistics.mean(row['precision_returned'] for row in nonempty) if nonempty else None,
        'precision_returned_denominator_queries': len(nonempty),
        'gap_no_result_count': sum(row['gap_returned_no_results'] for row in gaps),
        'false_positive_rate_unsupported': statistics.mean(bool(row['returned_ids']) for row in gaps) if gaps else None,
        'covered_no_result_count': sum(not row['returned_ids'] for row in covered),
        'status_counts': {status: sum(row['retrieval_status'] == status for row in rows)
                          for status in sorted({row['retrieval_status'] for row in rows})},
        'median_scenario_latency_ms': statistics.median(row['latency_ms_median'] for row in rows),
        'mean_context_bytes': statistics.mean(row['context_bytes'] for row in rows),
        'mean_estimated_tokens': statistics.mean(row['estimated_tokens'] for row in rows),
    }


def benchmark(root, scenarios_path, repeats=20, top_k=3, budget=8192):
    if repeats < 1 or top_k < 1:
        raise ValueError('repeats and top-k must be positive')
    catalog = build_catalog(root)
    if stale_artifacts(root, generated_files(catalog)):
        raise ValueError('catalog/index/coverage stale; run index.py first')
    scenarios = read_json(scenarios_path)
    if not scenarios.get('scenarios'):
        raise ValueError('at least one scenario is required')
    ids = {entry['id'] for entry in catalog['entries']}
    rows = []
    for scenario in scenarios['scenarios']:
        if not set(scenario['relevant_ids']).issubset(ids):
            raise ValueError(f'{scenario["id"]}: unknown relevance-set entry')
        samples, outputs = [], []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            payload, output = search(root, scenario['query'], top_k=top_k, budget=budget, output_format='json')
            samples.append((time.perf_counter_ns() - start) / 1_000_000)
            outputs.append(output)
        if len(set(outputs)) != 1:
            raise ValueError('retrieval output changed between repeated runs')
        returned = [record['id'] for record in payload['results']]
        rows.append({**scenario, **metrics(returned, scenario['relevant_ids'], top_k),
                     'returned_ids': returned, 'latency_ms_median': statistics.median(samples),
                     'latency_ms_min': min(samples), 'latency_ms_max': max(samples),
                     'context_bytes': len(output.encode('utf-8')),
                     'estimated_tokens': payload['estimated_tokens'], 'retrieval_status': payload['status']})
    return {
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'scope': 'retrieval-only declared-query benchmark; no independent judgment, agent or task execution',
        'judgment_policy': scenarios['judgment_policy'],
        'python': platform.python_version(), 'platform': platform.platform(),
        'catalog_sha256': hashlib.sha256((root / 'catalog.json').read_bytes()).hexdigest(),
        'scenarios_sha256': hashlib.sha256(scenarios_path.read_bytes()).hexdigest(),
        'engine_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                          [('common.py', Path(build_catalog.__code__.co_filename)),
                           ('search.py', Path(search.__code__.co_filename))]},
        'parameters': {'repeats': repeats, 'top_k': top_k, 'budget_bytes': budget, 'mode': 'summary', 'format': 'json'},
        'measurement_notes': ['Latency includes catalog/schema reading, validation, ranking and serialization; excludes Python process startup.',
                              'Token estimate is ceil(rendered UTF-8 bytes/4), not a tokenizer measurement.',
                              'Precision@K uses K as denominator, including unfilled slots; precision_returned uses actual returned count.',
                              'Recall and hit@1 are undefined for empty relevance sets; gap behavior is reported separately.',
                              'Unsupported-query false-positive rate counts queries returning any entry divided by unsupported queries; it is not a document-level FPR.',
                              'Empty precision_returned ratios are undefined; its macro denominator is reported separately.',
                              'Budget exhaustion is reported separately from no-match; neither proves a coverage gap.',
                              'Queries are declared by the implementation agent; no independently judged held-out evaluation.'],
        'summary': {
            **summarize(rows),
            'verified_entry_fraction': sum(entry['verification_status'] == 'verified' for entry in catalog['entries']) / len(catalog['entries']) if catalog['entries'] else None,
            'task_correctness': None, 'agent_without_retrieval': None, 'agent_with_retrieval': None,
            'token_savings': None,
        },
        'results': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--scenarios', type=Path, default=REPO / 'tests/knowledge/scenarios.json')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--budget', type=int, default=8192)
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    args = parser.parse_args()
    try:
        report = benchmark(args.root, args.scenarios, args.repeats, args.top_k, args.budget)
        output = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding='utf-8')
            print(json.dumps(report['summary'], indent=2))
        else:
            print(output, end='')
        return 0
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
