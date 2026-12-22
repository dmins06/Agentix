"""Independent topical fixtures plus real unsupported-query regressions."""
import json
import sys
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
import search


class RelevanceTests(unittest.TestCase):
    def setUp(self):
        # Different subject and vocabulary from the six seeds and math library.
        self.entry = dict(title='Orchard pruning methods', aliases=['winter cuts'],
                          tags=['orchard', 'pruning'], subdomain='tree care',
                          domain='horticulture', summary='A guide to model branch growth and errors.')

    def test_incidental_summary_words_do_not_answer_multiword_requests(self):
        for query in ('deploy and monitor an ML model', 'monitor model errors',
                      'branch growth errors', 'pruning production latency dashboard'):
            with self.subTest(query=query):
                self.assertEqual(search.rank(self.entry, query)[0], 0)

    def test_positive_queries_include_partial_and_embedded_aliases(self):
        for query in ('orchard pruning', 'winter cuts for older trees',
                      'orchard unknownword', 'guide'):
            with self.subTest(query=query):
                self.assertGreater(search.rank(self.entry, query)[0], 0)

    def test_alias_requires_whole_words_and_order(self):
        self.assertTrue(search.contains_alias('Explain winter-cuts today', 'winter cuts'))
        self.assertFalse(search.contains_alias('winter cutstone', 'winter cuts'))
        self.assertFalse(search.contains_alias('cuts winter', 'winter cuts'))
        self.assertTrue(search.contains_alias('Evaluate an A/B test', 'A/B test'))
        self.assertFalse(search.contains_alias('anything', ''))

    def test_exact_title_and_alias_keep_bonus(self):
        for query in ('ORCHARD PRUNING METHODS', ' winter   cuts '):
            self.assertGreaterEqual(search.rank(self.entry, query)[0], 20)

    def test_domain_only_overlap_is_not_topical_evidence(self):
        self.assertEqual(search.rank(self.entry, 'horticulture drone installation')[0], 0)

    def test_real_known_gaps_return_clear_no_result(self):
        # Note: 'Optimize a SQL query' and 'Configure Kubernetes readiness probes'
        # graduated from coverage gaps to covered topics in Phase 2.6;
        # 'Deploy and monitor an ML model' and 'Monitor production model errors'
        # graduated to covered MLOps topics in Phase 2.8 (verified below).
        for query in ('Configure GraphQL schema federation', 'Solidity smart contract gas optimization',
                      'Write an iOS SwiftUI Metal shader', 'Configure BGP Anycast routing tables'):
            with self.subTest(query=query):
                payload, output = search.search(LIB, query, output_format='json')
                self.assertEqual((payload['status'], payload['reason']), ('no-results', 'no-match'))
                self.assertEqual(json.loads(output)['results'], [])

    def test_graduated_mlops_queries_return_mlops_entries(self):
        for query in ('Deploy and monitor an ML model', 'Monitor production model errors'):
            with self.subTest(query=query):
                payload, output = search.search(LIB, query, output_format='json', top_k=3)
                self.assertEqual(payload['status'], 'ok')
                results = json.loads(output)['results']
                self.assertTrue(any(r['domain'] == 'mlops' for r in results), results)

    def test_real_foundation_titles_and_aliases_remain_retrievable(self):
        catalog = search.load_catalog(LIB)
        for entry in catalog['entries']:
            for query in [entry['title'], *entry['aliases']]:
                with self.subTest(entry=entry['id'], query=query):
                    ids = [row[1] for row in search.select(catalog, query)]
                    self.assertIn(entry['id'], ids)


if __name__ == '__main__':
    unittest.main()
