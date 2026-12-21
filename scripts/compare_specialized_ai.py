#!/usr/bin/env python3
"""Compare Phase 2.4 (56 entries) and Phase 2.5 (89 entries) catalogs with MRR and split metrics."""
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
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/phase-2.5-results.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'docs/evaluation/phase-2.5-baseline.json').read_text())
    reports = {}
    with tempfile.TemporaryDirectory(prefix='agentix-p25-comparison-') as temporary:
        old = Path(temporary) / 'baseline56'
        old.mkdir()
        snapshot(old, manifest)
        old_ids = {e['id'] for e in manifest['baseline_entries']}
        for label, scenario_name in [('legacy', 'scenarios.json'),
                                     ('foundation', 'scenarios-foundation.json'),
                                     ('ml_dl', 'scenarios-ml-dl.json'),
                                     ('specialized_ai', 'scenarios-specialized-ai.json')]:
            source = ROOT / 'tests/knowledge' / scenario_name
            for catalog_name, library in [('baseline56', old), ('expanded89', LIB)]:
                selected = source
                if label == 'specialized_ai' and catalog_name == 'baseline56':
                    projected = json.loads(source.read_text())
                    for row in projected['scenarios']:
                        row['phase_2_5_relevant_ids'] = row['relevant_ids']
                        row['relevant_ids'] = [i for i in row['relevant_ids'] if i in old_ids]
                    selected = Path(temporary) / 'projected_p25.json'
                    selected.write_text(json.dumps(projected, indent=2) + '\n')
                report = add_mrr(evaluation.benchmark(library, selected, args.repeats, 3, 8192))
                report['original_scenarios_sha256'] = digest(source)
                reports[catalog_name + '_' + label] = report
                print(catalog_name, label, json.dumps(report['summary']), flush=True)

        # Split dev vs held-out summary on expanded89_specialized_ai
        spec_rows = reports['expanded89_specialized_ai']['results']
        split_summary = {}
        for split in ('dev', 'held-out'):
            sub = [r for r in spec_rows if r.get('split') == split]
            s = evaluation.summarize(sub)
            cov = [r for r in sub if r['relevant_ids']]
            s['mrr_covered'] = statistics.mean(r['reciprocal_rank'] for r in cov) if cov else None
            split_summary[split] = s

        catalog = evaluation.build_catalog(LIB)
        new = [e for e in catalog['entries'] if e['id'] not in old_ids]
        exact = {
            'judgment_policy': 'Generated contract checks for 33 Phase 2.5 entries; not natural-language relevance judgments.',
            'scenarios': [{'id': e['id'] + '-' + str(i), 'query': q, 'relevant_ids': [e['id']]}
                          for e in new for i, q in enumerate([e['title'], *e['aliases']])]
        }
        exact_path = Path(temporary) / 'exact_p25.json'
        exact_path.write_text(json.dumps(exact, indent=2) + '\n')
        reports['expanded89_titles_aliases'] = add_mrr(evaluation.benchmark(LIB, exact_path, args.repeats, 3, 8192))

    output = {
        'scope': 'Phase 2.5 catalog-growth comparison (56 -> 89 entries); matcher unchanged. No agent-level experiment.',
        'baseline_entries': 56,
        'expanded_entries': len(catalog['entries']),
        'specialized_ai_split_summary': split_summary,
        'reports': reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print('Split summary:', json.dumps(split_summary, indent=2))


if __name__ == '__main__':
    main()
