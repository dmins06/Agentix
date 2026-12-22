#!/usr/bin/env python3
"""Section 19 Token & Context Efficiency Benchmarks (A-E) + Agent Safety Results export.

Isolated experiments; does NOT modify production search.py or FlowMap.
All token counts use explicit approximation ceil(UTF-8 bytes / 4) because no model tokenizer is installed.
"""
import argparse
import json
import math
import re
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
from common import build_catalog
from search import search, tokens as lex_tokens


def approx_tok(n_bytes):
    return math.ceil(n_bytes / 4)


def run_benchmark_a():
    """Benchmark A: Full document vs Summary vs Section vs Metadata-only retrieval."""
    queries = [
        ('LoRA vs QLoRA', 'implementation'),
        ('diffusion noise schedules', 'implementation'),
        ('MCP tool permissions', 'implementation'),
        ('context budget allocator', 'implementation'),
        ('prompt injection defense', 'implementation'),
    ]
    modes = {}
    for mode in ('metadata', 'summary', 'section', 'full'):
        sizes, latencies, retained = [], [], 0
        for q, sec in queries:
            t0 = time.perf_counter_ns()
            p, out = search(LIB, q, top_k=1, mode=mode, section=sec if mode == 'section' else None,
                            budget=32768, output_format='json')
            latencies.append((time.perf_counter_ns() - t0) / 1e6)
            sizes.append(len(out.encode('utf-8')))
            if p['status'] == 'ok' and p['results']:
                retained += 1
        mean_b = statistics.mean(sizes)
        modes[mode] = {
            'mean_bytes': round(mean_b, 1),
            'mean_approx_tokens': approx_tok(mean_b),
            'median_latency_ms': round(statistics.median(latencies), 3),
            'required_entry_retained': f'{retained}/{len(queries)}',
        }
    return {
        'description': 'Full document vs section vs summary vs metadata-first on 5 Phase 2.7 queries (top_k=1).',
        'modes': modes,
        'summary_vs_full_byte_reduction_pct': round((1.0 - modes['summary']['mean_bytes'] / modes['full']['mean_bytes']) * 100.0, 1),
        'section_vs_full_byte_reduction_pct': round((1.0 - modes['section']['mean_bytes'] / modes['full']['mean_bytes']) * 100.0, 1),
    }


def run_benchmark_b():
    """Benchmark B: Existing lexical search vs isolated experimental BM25 + RRF on 145 entries."""
    catalog = build_catalog(LIB)
    scenarios = json.loads((ROOT / 'tests/knowledge/scenarios-genai-agents.json').read_text())['scenarios']
    covered = [s for s in scenarios if s['relevant_ids']]

    # Build isolated BM25 index over metadata text (title + aliases + tags + summary)
    docs = []
    for e in catalog['entries']:
        bag = list(lex_tokens(' '.join([e['title'], *e['aliases'], *e['tags'], e['summary']])))
        docs.append((e['id'], bag))
    N = len(docs)
    avgdl = sum(len(b) for _, b in docs) / N

    def bm25_top3(query):
        q = lex_tokens(query)
        scored = []
        for eid, bag in docs:
            s = 0.0
            for t in q:
                df = sum(t in b for _, b in docs)
                if df == 0:
                    continue
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
                tf = bag.count(t)
                s += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * len(bag) / avgdl))
            if s > 0:
                scored.append((s, eid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [eid for _, eid in scored[:3]]

    def eval_method(fn):
        top1, rec = [], []
        for s in covered:
            rel = set(s['relevant_ids'])
            ret = fn(s['query'])
            top1.append(int(bool(ret) and ret[0] in rel))
            rec.append(len(set(ret) & rel) / len(rel))
        return {'top_1': round(statistics.mean(top1), 4), 'recall_at_3': round(statistics.mean(rec), 4)}

    def lex_fn(q):
        p, _ = search(LIB, q, top_k=3, budget=8192, output_format='json')
        return [r['id'] for r in p['results']]

    def rrf_fn(q):
        r1, r2 = lex_fn(q), bm25_top3(q)
        scores = {}
        for lst in (r1, r2):
            for pos, eid in enumerate(lst, start=1):
                scores[eid] = scores.get(eid, 0.0) + 1.0 / (60 + pos)
        return [eid for eid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:3]]

    return {
        'description': 'Existing lexical matcher vs isolated experimental BM25 and RRF on 27 covered Phase 2.7 queries. No local dense embedding model installed; dense retrieval not fabricated.',
        'dense_embeddings_available': False,
        'existing_lexical': eval_method(lex_fn),
        'experimental_bm25_metadata': eval_method(bm25_top3),
        'experimental_lexical_plus_bm25_rrf': eval_method(rrf_fn),
    }


def run_benchmark_c():
    """Benchmark C: Unfiltered vs Exact Dedup vs Budgeted Context Assembly."""
    chunks = [
        {'id': 'a', 'score': 0.95, 'fact': 'F1', 'text': 'LoRA freezes base weights W0 and trains B@A. ' * 4},
        {'id': 'a_dup', 'score': 0.92, 'fact': 'F1', 'text': 'LoRA freezes base weights W0 and trains B@A. ' * 4},
        {'id': 'b', 'score': 0.88, 'fact': 'F2', 'text': 'QLoRA uses 4-bit NF4 base weights with BF16 adapters. ' * 4},
        {'id': 'c_noise', 'score': 0.20, 'fact': None, 'text': 'Unrelated filler text for padding budget. ' * 20},
    ]
    unfiltered_b = sum(len(c['text'].encode()) for c in chunks)
    seen, dedup = set(), []
    for c in chunks:
        if c['text'] not in seen:
            seen.add(c['text'])
            dedup.append(c)
    dedup_b = sum(len(c['text'].encode()) for c in dedup)
    budget_limit, used, budgeted = 500, 0, []
    for c in sorted(dedup, key=lambda x: -x['score']):
        b = len(c['text'].encode())
        if used + b <= budget_limit:
            budgeted.append(c)
            used += b
    req_facts = {'F1', 'F2'}
    return {
        'unfiltered_bytes': unfiltered_b,
        'exact_dedup_bytes': dedup_b,
        'budgeted_bytes': used,
        'byte_reduction_pct': round((1.0 - used / unfiltered_b) * 100.0, 1),
        'required_facts_retained': req_facts.issubset({c['fact'] for c in budgeted}),
    }


def run_benchmark_d():
    """Benchmark D: Project Context Recovery — Broad Repo Scan vs FlowMap vs Task-Specific Assembly."""
    all_source_files = [p for p in (ROOT / 'skills').rglob('*') if p.is_file()] + \
                       [p for p in (ROOT / 'docs').rglob('*.md') if p.is_file()]
    broad_bytes = sum(p.stat().st_size for p in all_source_files)
    flowmap_core = [ROOT / '.agentix/INDEX.md', ROOT / '.agentix/STATE.json',
                    ROOT / '.agentix/HANDOFF.md', ROOT / '.agentix/FILE_MAP.json']
    flowmap_bytes = sum(p.stat().st_size for p in flowmap_core if p.is_file())
    # Task-specific: INDEX + STATE + HANDOFF + 1 targeted file (e.g., search.py)
    task_files = [ROOT / '.agentix/INDEX.md', ROOT / '.agentix/STATE.json',
                  ROOT / '.agentix/HANDOFF.md', ROOT / 'skills/agentix-knowledge/scripts/search.py']
    task_bytes = sum(p.stat().st_size for p in task_files if p.is_file())
    return {
        'description': 'Static repository snapshot read-volume comparison for locating a retrieval regression; does not claim end-to-end LLM task savings.',
        'broad_exploration': {'files': len(all_source_files), 'bytes': broad_bytes, 'approx_tokens': approx_tok(broad_bytes)},
        'flowmap_guided': {'files': len(flowmap_core), 'bytes': flowmap_bytes, 'approx_tokens': approx_tok(flowmap_bytes)},
        'task_specific_assembly': {'files': len(task_files), 'bytes': task_bytes, 'approx_tokens': approx_tok(task_bytes)},
        'task_vs_broad_byte_reduction_pct': round((1.0 - task_bytes / broad_bytes) * 100.0, 1),
    }


def run_benchmark_e():
    """Benchmark E: Full Conversation Transcript vs Structured STATE + HANDOFF retention."""
    raw_transcript = ('User/assistant exploratory log line with stack traces and diffs.\n' * 400)
    handoff_text = (ROOT / '.agentix/HANDOFF.md').read_text(encoding='utf-8')
    state_text = (ROOT / '.agentix/STATE.json').read_text(encoding='utf-8')
    structured = state_text + '\n' + handoff_text
    required_signals = ['phase', 'git_baseline', 'validation', 'limitations', 'Next milestone', 'verified']
    retained = sum(s.lower() in structured.lower() for s in required_signals)
    return {
        'raw_transcript_bytes': len(raw_transcript.encode()),
        'structured_state_handoff_bytes': len(structured.encode()),
        'required_signals_retained': f'{retained}/{len(required_signals)}',
        'byte_reduction_pct': round((1.0 - len(structured.encode()) / len(raw_transcript.encode())) * 100.0, 1),
    }


def export_safety_results():
    """Run and export the 12 benign Section 13.7 safety fixtures."""
    import unittest
    sys.path.insert(0, str(ROOT / 'tests/numerical'))
    import test_genai_agents as tga
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(tga.AgentSafetyFixtures)
    res = unittest.TestResult()
    suite.run(res)
    payload = {
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'scope': '12 benign controlled safety fixtures (untrusted doc instructions, unauthorized tool, invalid args, synthetic secret redaction, path traversal, loop cap, budget exhaustion, missing evidence, contradictory evidence, stale context, malicious memory, unauthorized write).',
        'tests_run': res.testsRun,
        'failures': len(res.failures),
        'errors': len(res.errors),
        'passed': res.wasSuccessful(),
    }
    out = ROOT / 'docs/evaluation/phase-2.7-agent-safety-results.json'
    out.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/evaluation/phase-2.7-context-results.json')
    args = parser.parse_args()
    result = {
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'token_estimator': 'ceil(UTF-8 bytes / 4); approximate (no external model tokenizer installed)',
        'caveat': 'Context-size and local retrieval measurements only; no controlled end-to-end LLM agent experiment performed.',
        'benchmark_a_selective_retrieval': run_benchmark_a(),
        'benchmark_b_lexical_vs_experimental_bm25_rrf': run_benchmark_b(),
        'benchmark_c_deduplication_and_budget': run_benchmark_c(),
        'benchmark_d_project_context_recovery': run_benchmark_d(),
        'benchmark_e_memory_and_handoff': run_benchmark_e(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    safety = export_safety_results()
    print('Context benchmarks:', json.dumps(result, indent=2))
    print('Safety export:', json.dumps(safety, indent=2))


if __name__ == '__main__':
    main()
