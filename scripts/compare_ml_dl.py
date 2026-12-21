#!/usr/bin/env python3
"""Compare Phase 2.3 and expanded catalogs without Git checkout or index mutation."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import benchmark_knowledge as evaluation

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'skills/agentix-knowledge'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot(destination, manifest):
    """Reconstruct the uncommitted baseline from preserved, digest-checked sources."""
    for relative in ['taxonomy.json', 'schemas/knowledge.schema.json', 'templates/knowledge-entry.md',
                     'scripts/common.py', 'scripts/search.py']:
        source = LIB / relative
        expected = manifest['workspace_file_sha256']['skills/agentix-knowledge/' + relative]
        if digest(source) != expected:
            raise ValueError('Baseline dependency changed: ' + relative)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for entry in manifest['baseline_entries']:
        source = LIB / entry['path']
        if digest(source) != entry['sha256']:
            raise ValueError('Baseline entry changed: ' + entry['id'])
        target = destination / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    catalog = evaluation.build_catalog(destination)
    # generated_files keys are repository-relative library paths.
    for name, text in evaluation.generated_files(catalog).items():
        (destination / name).write_text(text, encoding='utf-8')
    expected = manifest['baseline_digests']['skills/agentix-knowledge/catalog.json']
    if digest(destination / 'catalog.json') != expected:
        raise ValueError('Reconstructed baseline catalog differs')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/phase-2.4-results.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'docs/evaluation/phase-2.4-baseline.json').read_text())
    reports = {}
    with tempfile.TemporaryDirectory(prefix='agentix-ml-comparison-') as temporary:
        old = Path(temporary) / 'baseline'
        old.mkdir()
        snapshot(old, manifest)
        old_ids = {e['id'] for e in manifest['baseline_entries']}
        for label, scenario_name in [('legacy', 'scenarios.json'), ('foundation', 'scenarios-foundation.json'),
                                     ('ml_dl', 'scenarios-ml-dl.json')]:
            source = ROOT / 'tests/knowledge' / scenario_name
            full = json.loads(source.read_text())
            for catalog_name, library in [('baseline26', old), ('expanded', LIB)]:
                selected = source
                if label == 'ml_dl' and catalog_name == 'baseline26':
                    projected = json.loads(source.read_text())
                    for row in projected['scenarios']:
                        row['phase_2_4_relevant_ids'] = row['relevant_ids']
                        row['relevant_ids'] = [i for i in row['relevant_ids'] if i in old_ids]
                    selected = Path(temporary) / 'projected.json'
                    selected.write_text(json.dumps(projected, indent=2) + '\n')
                report = evaluation.benchmark(library, selected, args.repeats, 3, 8192)
                report['original_scenarios_sha256'] = digest(source)
                reports[catalog_name + '_' + label] = report
                print(catalog_name, label, json.dumps(report['summary']), flush=True)
        catalog = evaluation.build_catalog(LIB)
        new = [e for e in catalog['entries'] if e['id'] not in old_ids]
        exact = {'judgment_policy': 'Generated contract checks, not natural-language relevance judgments.',
                 'scenarios': [{'id': e['id'] + '-' + str(i), 'query': q, 'relevant_ids': [e['id']]}
                               for e in new for i, q in enumerate([e['title'], *e['aliases']])]}
        exact_path = Path(temporary) / 'exact.json'
        exact_path.write_text(json.dumps(exact, indent=2) + '\n')
        reports['expanded_titles_aliases'] = evaluation.benchmark(LIB, exact_path, args.repeats, 3, 8192)
        probes = []
        for query in ['variance', 'MLE and MAP', 'out-of-bag predictions', 'ngăn rò rỉ dữ liệu khi huấn luyện']:
            for budget in [512, 8192, 32768]:
                payload, rendered = evaluation.search(LIB, query, top_k=3, budget=budget, output_format='json')
                probes.append({'query': query, 'budget': budget, 'status': payload['status'],
                               'returned_ids': [e['id'] for e in payload['results']],
                               'bytes': len(rendered.encode()), 'matched': payload['matched']})
    output = {'scope': 'Catalog-growth comparison; matcher unchanged. No agent-level experiment.',
              'baseline_entries': 26, 'expanded_entries': len(catalog['entries']),
              'notes': ['Baseline reconstructed from preserved uncommitted Phase 2.3 entry digests.',
                        'Legacy and foundation queries, gold sets and budgets identical across catalogs.',
                        'New-query baseline gold sets are intersected with available baseline IDs; full gold sets retained per row.',
                        'New-query covered/gap denominators therefore differ; do not treat conditional accuracy as overall coverage.',
                        'Exact/alias checks are generated contracts, separate from authored natural-language judgments.',
                        'All labels are implementation-authored; no independently reviewed labels or agent savings claims.'],
              'reports': reports, 'budget_and_language_probes': probes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')

if __name__ == '__main__':
    main()
