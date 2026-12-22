"""Contract, disambiguation, version-filter and negative-query tests for Phase 2.7."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
from common import build_catalog
from search import search


class GenAIAgentsRetrievalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog(LIB)
        cls.new_ids = {
            e['id'] for e in json.loads((ROOT / 'tests/numerical/genai-agents-examples.json').read_text())['entries']
        }
        cls.new_entries = [e for e in cls.catalog['entries'] if e['id'] in cls.new_ids]

    def test_exact_titles_and_aliases_rank_first(self):
        self.assertEqual(len(self.new_entries), 26)
        for entry in self.new_entries:
            for query in [entry['title'], *entry['aliases']]:
                payload, _ = search(LIB, query, top_k=3, budget=8192, output_format='json')
                self.assertEqual(payload['status'], 'ok', f'{entry["id"]} failed for {query!r}')
                self.assertEqual(payload['results'][0]['id'], entry['id'], f'{query!r} ranked {payload["results"][0]["id"]}')

    def test_domain_filtering_disambiguates_overlapping_terms(self):
        # Agent/Policy in RL vs LLM-Agents vs Responsible-AI
        p_rl, _ = search(LIB, 'Bellman Markov', domain='reinforcement-learning', top_k=3, output_format='json')
        p_llm, _ = search(LIB, 'ReAct agent', domain='llm-agents', top_k=3, output_format='json')
        p_sec, _ = search(LIB, 'prompt injection', domain='responsible-ai', top_k=3, output_format='json')
        self.assertEqual(p_rl['results'][0]['id'], 'rl-mdp-bellman')
        self.assertEqual(p_llm['results'][0]['id'], 'agent-foundations-patterns')
        self.assertEqual(p_sec['results'][0]['id'], 'safety-hallucination-injection')

    def test_unsupported_queries_return_no_results(self):
        for q in ['Verilog RTL FPGA synthesis timing closure',
                  'Flutter Dart Riverpod widget tree animation',
                  'COBOL mainframe JCL CICS copybook']:
            p, _ = search(LIB, q, top_k=3, output_format='json')
            self.assertEqual(p['status'], 'no-results', f'Unexpected hit for {q!r}')
            self.assertEqual(p['results'], [])

    def test_deterministic_and_budget_bounded(self):
        p1, out1 = search(LIB, 'Model Context Protocol JSON-RPC', top_k=3, budget=4096, output_format='json')
        p2, out2 = search(LIB, 'Model Context Protocol JSON-RPC', top_k=3, budget=4096, output_format='json')
        self.assertEqual(out1, out2)
        self.assertEqual(p1['status'], 'ok')
        self.assertLessEqual(len(out1.encode('utf-8')), 4096)
