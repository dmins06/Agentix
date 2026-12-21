#!/usr/bin/env python3
"""Compare Phase 2.5 (89 entries) and Phase 2.6 (119 entries) catalogs with MRR and split metrics."""
import argparse
import hashlib
import json
import shutil
import statistics
import tempfile
from pathlib import Path
import benchmark_knowledge as evaluation

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'skills/agentix-knowledge'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_mrr(report):
    covered = [r for r in report['results'] if r['relevant_ids']]
    rr = []
    for row in covered:
        rel = set(row['relevant_ids'])
        rank = next((i for i, eid in enumerate(row['returned_ids'], start=1) if eid in rel), None)
        row['reciprocal_rank'] = 1.0 / rank if rank is not None else 0.0
        rr.append(row['reciprocal_rank'])
    report['summary']['mrr_covered'] = statistics.mean(rr) if rr else None
    return report


def snapshot(destination, manifest):
    for relative in ['taxonomy.json', 'schemas/knowledge.schema.json', 'templates/knowledge-entry.md',
                     'scripts/common.py', 'scripts/search.py']:
        source = LIB / relative
        if digest(source) != manifest['workspace_file_sha256']['skills/agentix-knowledge/' + relative]:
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
    for name, text in evaluation.generated_files(catalog).items():
        (destination / name).write_text(text, encoding='utf-8')
    if digest(destination / 'catalog.json') != manifest['baseline_digests']['skills/agentix-knowledge/catalog.json']:
        raise ValueError('Reconstructed baseline catalog differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/phase-2.6-retrieval-results.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'docs/evaluation/phase-2.6-baseline.json').read_text())
    reports = {}
    with tempfile.TemporaryDirectory(prefix='agentix-p26-comparison-') as temporary:
        old = Path(temporary) / 'baseline89'
        old.mkdir()
        snapshot(old, manifest)
        old_ids = {e['id'] for e in manifest['baseline_entries']}
        for label, scenario_name in [('legacy', 'scenarios.json'),
                                     ('foundation', 'scenarios-foundation.json'),
                                     ('specialized_ai', 'scenarios-specialized-ai.json'),
                                     ('data_infra', 'scenarios-data-infra.json')]:
            source = ROOT / 'tests/knowledge' / scenario_name
            for catalog_name, library in [('baseline89', old), ('expanded119', LIB)]:
                selected = source
                if label == 'data_infra' and catalog_name == 'baseline89':
                    projected = json.loads(source.read_text())
                    for row in projected['scenarios']:
                        row['phase_2_6_relevant_ids'] = row['relevant_ids']
                        row['relevant_ids'] = [i for i in row['relevant_ids'] if i in old_ids]
                    selected = Path(temporary) / 'projected_p26.json'
                    selected.write_text(json.dumps(projected, indent=2) + '\n')
                report = add_mrr(evaluation.benchmark(library, selected, args.repeats, 3, 8192))
                report['original_scenarios_sha256'] = digest(source)
                reports[catalog_name + '_' + label] = report
                print(catalog_name, label, json.dumps(report['summary']), flush=True)

        rows = reports['expanded119_data_infra']['results']
        split_summary = {}
        for split in ('dev', 'held-out'):
            sub = [r for r in rows if r.get('split') == split]
            s = evaluation.summarize(sub)
            cov = [r for r in sub if r['relevant_ids']]
            s['mrr_covered'] = statistics.mean(r['reciprocal_rank'] for r in cov) if cov else None
            split_summary[split] = s

        catalog = evaluation.build_catalog(LIB)

    output = {
        'scope': 'Phase 2.6 catalog-growth comparison (89 -> 119 entries); matcher unchanged. No agent-level experiment.',
        'baseline_entries': 89,
        'expanded_entries': len(catalog['entries']),
        'data_infra_split_summary': split_summary,
        'reports': reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print('Split summary:', json.dumps(split_summary, indent=2))


if __name__ == '__main__':
    main()
