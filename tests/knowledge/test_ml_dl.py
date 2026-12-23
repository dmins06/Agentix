"""Contracts for the expanded real library, independent of model dependencies."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'skills/agentix-knowledge'
sys.path.insert(0, str(LIB / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts'))
import search
import compare_ml_dl

class ExpandedLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = search.load_catalog(LIB)
        ids = {e['id'] for e in json.loads((ROOT / 'tests/numerical/ml-dl-examples.json').read_text())['entries']}
        cls.entries = [e for e in cls.catalog['entries'] if e['id'] in ids]

    def test_new_exact_titles_rank_first(self):
        for entry in self.entries:
            with self.subTest(entry=entry['id']):
                self.assertEqual(search.select(self.catalog, entry['title'])[0][1], entry['id'])

    def test_new_aliases_remain_retrievable(self):
        for entry in self.entries:
            for alias in entry['aliases']:
                with self.subTest(entry=entry['id'], alias=alias):
                    self.assertIn(entry['id'], [r[1] for r in search.select(self.catalog, alias)[:3]])

    def test_json_byte_budgets_and_determinism(self):
        for budget in [512, 8192, 32768]:
            args = dict(budget=budget, top_k=3, output_format='json')
            a, rendered = search.search(LIB, 'training diagnostics NaN loss', **args)
            b, repeated = search.search(LIB, 'training diagnostics NaN loss', **args)
            self.assertEqual(rendered, repeated)
            self.assertEqual(json.loads(rendered), a)
            self.assertLessEqual(len(rendered.encode('utf-8')), budget)
            self.assertEqual(a, b)

    def test_summary_does_not_read_entry_bodies(self):
        read = Path.read_text
        def guarded(path, *args, **kwargs):
            if 'references' in path.parts:
                raise AssertionError('Summary search read a reference body')
            return read(path, *args, **kwargs)
        with patch.object(Path, 'read_text', guarded):
            payload, _ = search.search(LIB, 'MLP', mode='summary')
        self.assertTrue(payload['results'])

    def test_combined_domain_and_tag_filters(self):
        rows = search.select(self.catalog, 'self attention', domain='deep-learning', tags=['attention'])
        self.assertTrue(rows)
        self.assertTrue(all(r[3]['domain'] == 'deep-learning' and 'attention' in r[3]['tags'] for r in rows))

    def test_baseline_snapshot_detects_tampered_manifest(self):
        import hashlib
        manifest = json.loads((ROOT / 'docs/evaluation/phase-2.4-baseline.json').read_text())
        # Phase 6.1 intentionally upgraded search.py to v1.1.0; keep historical JSON immutable
        # and align the in-memory copy so this test exercises tampered baseline_entries detection.
        manifest['workspace_file_sha256']['skills/agentix-knowledge/scripts/search.py'] = hashlib.sha256(
            (LIB / 'scripts/search.py').read_bytes()
        ).hexdigest()
        manifest['baseline_entries'][0]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'Baseline entry changed'):
                compare_ml_dl.snapshot(Path(temporary), manifest)

if __name__ == '__main__':
    unittest.main()
