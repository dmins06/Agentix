#!/usr/bin/env python3
"""Compare Phase 2.6 (119 entries) and Phase 2.7 (145 entries) catalogs with MRR and nDCG@3."""
import argparse
import hashlib
import json
import math
import shutil
import statistics
import tempfile
from pathlib import Path
import benchmark_knowledge as evaluation

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'skills/agentix-knowledge'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_rank_metrics(report, top_k=3):
    covered = [r for r in report['results'] if r['relevant_ids']]
    rr, ndcgs = [], []
    for row in covered:
        rel = set(row['relevant_ids'])
        rank = next((i for i, eid in enumerate(row['returned_ids'], start=1) if eid in rel), None)
        row['reciprocal_rank'] = 1.0 / rank if rank is not None else 0.0
        rr.append(row['reciprocal_rank'])
        dcg = sum(1.0 / math.log2(i + 2) for i, eid in enumerate(row['returned_ids'][:top_k]) if eid in rel)
        ideal_hits = min(len(rel), top_k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
        row['ndcg_at_k'] = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(row['ndcg_at_k'])
    report['summary']['mrr_covered'] = statistics.mean(rr) if rr else None
    report['summary']['ndcg_at_k_covered'] = statistics.mean(ndcgs) if ndcgs else None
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
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/phase-2.7-retrieval-results.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'docs/evaluation/phase-2.7-baseline.json').read_text())
    reports = {}
    with tempfile.TemporaryDirectory(prefix='agentix-p27-comparison-') as temporary:
        old = Path(temporary) / 'baseline119'
        old.mkdir()
        snapshot(old, manifest)
        old_ids = {e['id'] for e in manifest['baseline_entries']}
        for label, scenario_name in [('data_infra', 'scenarios-data-infra.json'),
                                     ('genai_agents', 'scenarios-genai-agents.json')]:
            source = ROOT / 'tests/knowledge' / scenario_name
            for catalog_name, library in [('baseline119', old), ('expanded145', LIB)]:
                selected = source
                if label == 'genai_agents' and catalog_name == 'baseline119':
                    projected = json.loads(source.read_text())
                    for row in projected['scenarios']:
                        row['phase_2_7_relevant_ids'] = row['relevant_ids']
                        row['relevant_ids'] = [i for i in row['relevant_ids'] if i in old_ids]
                    selected = Path(temporary) / 'projected_p27.json'
                    selected.write_text(json.dumps(projected, indent=2) + '\n')
                report = add_rank_metrics(evaluation.benchmark(library, selected, args.repeats, 3, 8192))
                report['original_scenarios_sha256'] = digest(source)
                reports[catalog_name + '_' + label] = report
                print(catalog_name, label, json.dumps(report['summary']), flush=True)

        rows = reports['expanded145_genai_agents']['results']
        split_summary = {}
        for split in ('dev', 'held-out'):
            sub = [r for r in rows if r.get('split') == split]
            s = evaluation.summarize(sub)
            cov = [r for r in sub if r['relevant_ids']]
            s['mrr_covered'] = statistics.mean(r['reciprocal_rank'] for r in cov) if cov else None
            s['ndcg_at_k_covered'] = statistics.mean(r['ndcg_at_k'] for r in cov) if cov else None
            split_summary[split] = s

        catalog = evaluation.build_catalog(LIB)

    output = {
        'scope': 'Phase 2.7 catalog-growth comparison (119 -> 145 entries); matcher unchanged. No agent-level experiment.',
        'baseline_entries': 119,
        'expanded_entries': len(catalog['entries']),
        'genai_agents_split_summary': split_summary,
        'reports': reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print('Split summary:', json.dumps(split_summary, indent=2))


if __name__ == '__main__':
    main()
