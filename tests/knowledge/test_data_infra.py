"""Contract, disambiguation, version-filter and negative-query tests for Phase 2.6."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
from common import build_catalog
from search import search


class DataInfraRetrievalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog(LIB)
        cls.new_ids = {
            e['id'] for e in json.loads((ROOT / 'tests/numerical/data-infra-examples.json').read_text())['entries']
        }
        cls.new_entries = [e for e in cls.catalog['entries'] if e['id'] in cls.new_ids]

    def test_exact_titles_and_aliases_rank_first(self):
        self.assertEqual(len(self.new_entries), 30)
        for entry in self.new_entries:
            for query in [entry['title'], *entry['aliases']]:
                payload, _ = search(LIB, query, top_k=3, budget=8192, output_format='json')
                self.assertEqual(payload['status'], 'ok', f'{entry["id"]} failed for {query!r}')
                self.assertEqual(payload['results'][0]['id'], entry['id'], f'{query!r} ranked {payload["results"][0]["id"]}')

    def test_domain_filtering_disambiguates_cross_domain_terms(self):
        # Partitioning in big-data vs data-engineering
        p_bd, _ = search(LIB, 'Spark partitioning', domain='big-data', top_k=3, output_format='json')
        p_de, _ = search(LIB, 'Parquet partitioning', domain='data-engineering', top_k=3, output_format='json')
        self.assertEqual(p_bd['results'][0]['id'], 'bd-apache-spark')
        self.assertEqual(p_de['results'][0]['id'], 'de-lakehouse-formats')

        # Window in database vs big-data
        w_db, _ = search(LIB, 'window functions', domain='database', top_k=3, output_format='json')
        w_bd, _ = search(LIB, 'tumbling windows', domain='big-data', top_k=3, output_format='json')
        self.assertEqual(w_db['results'][0]['id'], 'db-advanced-sql')
        self.assertEqual(w_bd['results'][0]['id'], 'bd-stream-processing-flink')

    def test_exact_version_filters(self):
        p_sql, _ = search(LIB, 'SQL window functions', versions=['sqlite=3.50.4'], top_k=3, output_format='json')
        self.assertEqual(p_sql['status'], 'ok')
        self.assertEqual(p_sql['results'][0]['id'], 'db-advanced-sql')

        p_pa, _ = search(LIB, 'Parquet lakehouse', versions=['pyarrow=26.0.1'], top_k=3, output_format='json')
        self.assertEqual(p_pa['status'], 'ok')
        self.assertEqual(p_pa['results'][0]['id'], 'de-lakehouse-formats')

    def test_unsupported_queries_return_no_results(self):
        for q in ['quantum error correction surface code qubits',
                  'SwiftUI Combine CoreData iOS lifecycle',
                  'LLVM IR SSA register allocation pass']:
            p, _ = search(LIB, q, top_k=3, output_format='json')
            self.assertEqual(p['status'], 'no-results', f'Unexpected hit for {q!r}')
            self.assertEqual(p['results'], [])

    def test_deterministic_and_budget_bounded(self):
        p1, out1 = search(LIB, 'Terraform state management', top_k=3, budget=4096, output_format='json')
        p2, out2 = search(LIB, 'Terraform state management', top_k=3, budget=4096, output_format='json')
        self.assertEqual(out1, out2)
        self.assertEqual(p1['status'], 'ok')
        self.assertLessEqual(len(out1.encode('utf-8')), 4096)
