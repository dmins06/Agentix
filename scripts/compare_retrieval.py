#!/usr/bin/env python3
"""Compare ranking and catalog changes separately; never modify the Git index.

Exports the explicitly selected local baseline library into a temporary directory.
The common parser must be identical to isolate search behavior. Both versions run
in one interpreter with the same benchmark definitions and environment.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import benchmark_knowledge as evaluation

BASELINE = 'bd37e2a828e6b43b0f82214fce4bdfadaf468897'


def compare(baseline, repeats):
    repo = evaluation.REPO
    prefix = 'skills/agentix-knowledge/'
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])
    revision = git('rev-parse', '--verify', baseline + '^{commit}').decode().strip()
    names = git('ls-tree', '-r', '--name-only', revision, '--', prefix).decode().splitlines()
    legacy = repo / 'tests/knowledge/scenarios.json'
    foundation = repo / 'tests/knowledge/scenarios-foundation.json'
    with tempfile.TemporaryDirectory(prefix='agentix-retrieval-') as folder:
        temporary = Path(folder)
        for name in names:
            path = Path(name)
            if not name.startswith(prefix) or path.is_absolute() or '..' in path.parts:
                raise ValueError('unsafe baseline path')
            target = temporary / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git('show', revision + ':' + name))
        old_root = temporary / prefix
        if (old_root / 'scripts/common.py').read_bytes() != (evaluation.ROOT / 'scripts/common.py').read_bytes():
            raise ValueError('common parser changed: use isolated-process comparison instead')
        spec = importlib.util.spec_from_file_location('baseline_search', old_root / 'scripts/search.py')
        old_engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_engine)
        reports = {}
        for name, root, scenarios in (
            ('existing_catalog_legacy_queries', old_root, legacy),
            ('expanded_catalog_legacy_queries', evaluation.ROOT, legacy),
            ('expanded_catalog_foundation_queries', evaluation.ROOT, foundation),
        ):
            with patch.object(evaluation, 'search', old_engine.search):
                reports['baseline_' + name] = evaluation.benchmark(root, scenarios, repeats)
            reports['revised_' + name] = evaluation.benchmark(root, scenarios, repeats)
    return {
        'baseline_commit': revision,
        'comparison_notes': [
            'Same catalog/query comparisons isolate matcher changes; expanded catalogs have different coverage.',
            'Original ten-query judgments remain unchanged; incidental foundation mentions are not direct task support.',
            'Foundation queries were declared before matcher edits; they are not independent human judgments.',
            'Original saved Phase 2 results remain untouched; timings here are contemporaneous reruns.',
            'Common parser bytes checked identical. Engine/catalog/scenario digests accompany every report.',
            'No agent execution, task correctness or agent token savings measured.'
        ],
        'historical_results_sha256': hashlib.sha256((repo / 'docs/evaluation/retrieval-results.json').read_bytes()).hexdigest(),
        'reports': reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default=BASELINE)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--output', type=Path, default=evaluation.REPO / 'docs/evaluation/phase-2.3-results.json')
    args = parser.parse_args()
    report = compare(args.baseline, args.repeats)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name, result in report['reports'].items():
        print(name + ': ' + json.dumps(result['summary']))


if __name__ == '__main__':
    main()
