"""Contract and ambiguity retrieval tests for Phase 2.5 Specialized AI entries."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
from common import build_catalog
from search import search


class SpecializedAIRetrievalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog(LIB)
        cls.new_ids = {
            e['id'] for e in json.loads((ROOT / 'tests/numerical/specialized-ai-examples.json').read_text())['entries']
        }
        cls.new_entries = [e for e in cls.catalog['entries'] if e['id'] in cls.new_ids]

    def test_exact_titles_and_aliases_rank_first(self):
        self.assertEqual(len(self.new_entries), 33)
        for entry in self.new_entries:
            for query in [entry['title'], *entry['aliases']]:
                payload, _ = search(LIB, query, top_k=3, budget=8192, output_format='json')
                self.assertEqual(payload['status'], 'ok', f'{entry["id"]} failed for {query!r}')
                self.assertEqual(payload['results'][0]['id'], entry['id'], f'{query!r} ranked {payload["results"][0]["id"]}')

    def test_domain_filtering_disambiguates_overlapping_terms(self):
        # LSTM in time-series vs deep-learning
        ts_payload, _ = search(LIB, 'LSTM', domain='time-series', top_k=3, output_format='json')
        dl_payload, _ = search(LIB, 'LSTM', domain='deep-learning', top_k=3, output_format='json')
        self.assertEqual(ts_payload['results'][0]['id'], 'ts-dl-forecasting')
        self.assertEqual(dl_payload['results'][0]['id'], 'dl-recurrent-networks')

        # Kalman filter in computer-vision vs time-series
        cv_k, _ = search(LIB, 'Kalman filter', domain='computer-vision', top_k=3, output_format='json')
        ts_k, _ = search(LIB, 'Kalman filter', domain='time-series', top_k=3, output_format='json')
        self.assertEqual(cv_k['results'][0]['id'], 'cv-tracking-video-multimodal')
        self.assertEqual(ts_k['results'][0]['id'], 'ts-arima-state-space')

    def test_version_tag_and_section_filters(self):
        payload, _ = search(LIB, 'ARIMA', domain='time-series', versions=['statsmodels=0.15.0'],
                            mode='section', section='implementation', top_k=3, output_format='json')
        self.assertEqual(payload['status'], 'ok')
        self.assertEqual(payload['results'][0]['id'], 'ts-arima-state-space')
        self.assertIn('ARIMA', payload['results'][0]['content'])

    def test_unsupported_queries_return_no_results(self):
        # Note: Kubernetes and vector-database overview graduated in Phase 2.6.
        for query in ['GraphQL schema federation resolver caching', 'Solidity smart contract gas optimization',
                      'SwiftUI Combine CoreData iOS app']:
            payload, _ = search(LIB, query, top_k=3, output_format='json')
            self.assertEqual(payload['status'], 'no-results', f'Unexpected match for {query!r}')
            self.assertEqual(payload['results'], [])

    def test_deterministic_and_budget_bounded(self):
        p1, out1 = search(LIB, 'Vietnamese text classification PhoBERT', top_k=3, budget=4096, output_format='json')
        p2, out2 = search(LIB, 'Vietnamese text classification PhoBERT', top_k=3, budget=4096, output_format='json')
        self.assertEqual(out1, out2)
        self.assertLessEqual(len(out1.encode('utf-8')), 4096)
        self.assertEqual(p1['status'], 'ok')
        self.assertEqual(p1['results'][0]['id'], 'nlp-vietnamese-processing')
        p_tight, out_tight = search(LIB, 'Vietnamese text classification PhoBERT', top_k=3, budget=512, output_format='json')
        self.assertLessEqual(len(out_tight.encode('utf-8')), 512)
        self.assertEqual(p_tight['status'], 'budget-exhausted')
