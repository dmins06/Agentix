"""Phase 2.10 regression tests for final unified retrieval, filters, and unsupported gaps."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
import search

SCENARIOS = Path(__file__).with_name('scenarios-phase-2-10.json')


class Phase210RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = search.load_catalog(LIB)
        cls.scenarios = json.loads(SCENARIOS.read_text(encoding='utf-8'))['scenarios']

    def test_unsupported_queries_return_no_results(self):
        gaps = [s for s in self.scenarios if not s['expected']]
        for s in gaps:
            with self.subTest(scenario=s['id']):
                payload, output = search.search(LIB, s['query'], output_format='json')
                self.assertEqual(payload['status'], 'no-results')
                self.assertEqual(json.loads(output)['results'], [])

    def test_legacy_six_seed_regressions_preserved(self):
        legacy = [s for s in self.scenarios if s['group'] == 'legacy']
        for s in legacy:
            with self.subTest(scenario=s['id']):
                rows = search.select(self.catalog, s['query'], domain=s.get('domain'))
                self.assertTrue(rows, f'No results for {s["id"]}')
                self.assertEqual(rows[0][1], s['expected'][0])

    def test_graduated_mlops_queries_now_covered(self):
        grad = [s for s in self.scenarios if s['group'] == 'graduated']
        for s in grad:
            with self.subTest(scenario=s['id']):
                rows = search.select(self.catalog, s['query'])
                self.assertTrue(rows, f'Expected coverage for graduated query {s["id"]}')
                self.assertIn(rows[0][1], s['expected'])

    def test_phase_2_8_and_2_9_top3_hit_rate(self):
        items = [s for s in self.scenarios if s['group'] in {'phase-2.8', 'phase-2.9'}]
        hits = 0
        for s in items:
            rows = search.select(self.catalog, s['query'])
            top3 = [r[1] for r in rows[:3]]
            if s['expected'][0] in top3:
                hits += 1
        self.assertGreaterEqual(hits / len(items), 0.90, f'Hit rate {hits}/{len(items)} below 0.90')

    def test_exact_version_filter_works(self):
        for s in [x for x in self.scenarios if x['group'] == 'versioned']:
            with self.subTest(scenario=s['id']):
                rows = search.select(self.catalog, s['query'], versions=tuple(s['versions']))
                self.assertTrue(rows)
                self.assertTrue(set(s['expected']) & {r[1] for r in rows[:3]})


if __name__ == '__main__':
    unittest.main()
