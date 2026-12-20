"""Knowledge contracts and retrieval behavior using isolated synthetic fixtures."""

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[2]
KNOWLEDGE = REPO / 'skills/agentix-knowledge'
sys.path.insert(0, str(KNOWLEDGE / 'scripts'))
import common
import search


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('taxonomy.json', 'schemas/knowledge.schema.json', 'templates/knowledge-entry.md'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(KNOWLEDGE / name, target)
        self.a = self.entry('cnn-basics', title='CNN training', domain='deep-learning', tags=['gpu'], aliases=['convnet'])
        self.b = self.entry('ppo-basics', title='PPO policy optimization', domain='reinforcement-learning', tags=['policy'])
        self.write(self.a)
        self.write(self.b)
        self.rebuild()

    def entry(self, identity, *, title, domain, tags, aliases=None):
        # These are deliberately synthetic evidence records, never production entries.
        return {'id': identity, 'title': title, 'domain': domain, 'subdomain': 'training',
                'tags': tags, 'aliases': aliases or [], 'difficulty': 'beginner',
                'prerequisites': [], 'related_entries': [], 'technology_versions': {'torch': ['2.9']},
                'verification_status': 'verified', 'last_verified': '2026-01-01',
                'sources': [{'title': 'Synthetic fixture source', 'url': 'https://example.invalid/docs',
                             'version': 'fixture', 'accessed_at': '2026-01-01',
                             'kind': 'official-documentation', 'claims': ['Synthetic test claim'],
                             'reuse': 'Test data only'}],
                'environment': ['Synthetic test fixture'], 'verification_notes': 'Not real verification.',
                'promotion_approval': 'Synthetic fixture approval, not a real human approval.'}

    def write(self, metadata, body=None, filename=None):
        path = self.root / 'references' / metadata['domain'] / (filename or metadata['id'] + '.md')
        path.parent.mkdir(parents=True, exist_ok=True)
        body = body or f'# {metadata["title"]}\n\n## Summary\n\nA focused training guide.\n\n## Implementation\n\n```python\n# section content\nprint("example")\n```\n\n## Troubleshooting\n\nCheck inputs.\n'
        path.write_text('---\n' + json.dumps(metadata, indent=2) + '\n---\n\n' + body, encoding='utf-8')
        return path

    def rebuild(self):
        catalog = common.build_catalog(self.root)
        for name, text in common.generated_files(catalog).items():
            (self.root / name).write_text(text, encoding='utf-8')
        return catalog

    def run_search(self, query='training', **kwargs):
        return search.search(self.root, query, output_format='json', **kwargs)

    def cli(self, script, *args):
        return subprocess.run([sys.executable, str(KNOWLEDGE / 'scripts' / script), *args,
                               '--root', str(self.root)], capture_output=True, text=True, cwd=self.root)

    def test_catalog_generation_is_deterministic(self):
        expected = (self.root / 'catalog.json').read_bytes()
        self.rebuild()
        self.assertEqual(expected, (self.root / 'catalog.json').read_bytes())
        self.assertEqual(self.cli('index.py', '--check').returncode, 0)

    def test_catalog_check_detects_body_change_and_removal(self):
        path = self.root / 'references/deep-learning/cnn-basics.md'
        path.write_text(path.read_text() + '\nExtra evidence.\n')
        self.assertNotEqual(self.cli('index.py', '--check').returncode, 0)
        path.unlink()
        self.assertNotEqual(self.cli('validate.py').returncode, 0)

    def test_invalid_metadata_does_not_overwrite_catalog(self):
        original = (self.root / 'catalog.json').read_bytes()
        self.a['difficulty'] = 'unsupported'
        self.write(self.a)
        self.assertNotEqual(self.cli('index.py').returncode, 0)
        self.assertEqual(original, (self.root / 'catalog.json').read_bytes())

    def test_duplicate_ids(self):
        self.write(self.a, filename='duplicate.md')
        with self.assertRaisesRegex(common.KnowledgeError, 'duplicate entry id'):
            common.build_catalog(self.root)

    def test_related_references(self):
        self.a['related_entries'] = ['absent']
        self.write(self.a)
        with self.assertRaisesRegex(common.KnowledgeError, 'broken or self'):
            common.build_catalog(self.root)
        self.a['related_entries'] = [self.b['id']]
        self.write(self.a)
        self.rebuild()

    def test_invalid_domain(self):
        self.a['domain'] = 'not-a-domain'
        self.write(self.a)
        with self.assertRaisesRegex(common.KnowledgeError, 'invalid domain'):
            common.build_catalog(self.root)

    def test_malformed_entries(self):
        path = self.root / 'references/deep-learning/cnn-basics.md'
        for content in ('no frontmatter', '---\n{"x": NaN}\n---\n', '---\n{"x":1,"x":2}\n---\n'):
            with self.subTest(content=content):
                path.write_text(content)
                with self.assertRaises(common.KnowledgeError):
                    common.build_catalog(self.root)

    def test_verification_requires_evidence(self):
        for field, invalid in [('sources', []), ('last_verified', None), ('promotion_approval', None),
                               ('last_verified', '2999-01-01'), ('verification_status', 'approved')]:
            with self.subTest(field=field):
                metadata = copy.deepcopy(self.a)
                metadata[field] = invalid
                self.write(metadata)
                with self.assertRaises(common.KnowledgeError):
                    common.build_catalog(self.root)

    def test_keyword_alias_and_title_ranking(self):
        for query in ('CNN', 'convnet', 'CNN training'):
            with self.subTest(query=query):
                payload, _ = self.run_search(query)
                self.assertEqual(payload['results'][0]['id'], 'cnn-basics')
        self.assertGreater(search.rank(self.rebuild()['entries'][0], 'CNN training')[0],
                           search.rank(self.rebuild()['entries'][0], 'training')[0])

    def test_domain_and_tag_filters(self):
        payload, _ = self.run_search(domain='deep-learning', tags=['gpu'])
        self.assertEqual([r['id'] for r in payload['results']], ['cnn-basics'])
        payload, _ = self.run_search(tags=['gpu', 'policy'])
        self.assertEqual(payload['results'], [])
        with self.assertRaisesRegex(common.KnowledgeError, 'unknown domain'):
            self.run_search(domain='missing')

    def test_parent_domain_includes_descendants(self):
        extra = self.entry('backend-training', title='Backend training', domain='backend', tags=['api'])
        self.write(extra)
        self.rebuild()
        payload, _ = self.run_search(domain='software-engineering')
        self.assertEqual([r['id'] for r in payload['results']], ['backend-training'])

    def test_top_k_and_stable_ties(self):
        first, output = self.run_search(top_k=1)
        self.assertEqual(len(first['results']), 1)
        self.assertEqual(output, self.run_search(top_k=1)[1])
        matches = search.select(self.rebuild(), 'guide')
        self.assertEqual([row[1] for row in matches], ['cnn-basics', 'ppo-basics'])

    def test_version_filter_is_exact_and_unknown_is_excluded(self):
        self.b['technology_versions'] = {}
        self.write(self.b)
        self.rebuild()
        payload, _ = self.run_search(versions=['torch=2.9'])
        self.assertEqual([r['id'] for r in payload['results']], ['cnn-basics'])
        self.assertEqual(self.run_search(versions=['torch=2.9.1'])[0]['results'], [])
        with self.assertRaisesRegex(common.KnowledgeError, 'technology=exact-label'):
            self.run_search(versions=['torch'])

    def test_verification_filter(self):
        self.b.update(verification_status='draft', last_verified=None, promotion_approval=None)
        self.write(self.b)
        self.rebuild()
        self.assertEqual(self.run_search('PPO')[0]['results'], [])
        self.assertEqual(self.run_search('PPO', statuses=['draft'])[0]['results'][0]['id'], 'ppo-basics')

    def test_section_extraction_ignores_fenced_headings(self):
        body = '# CNN training\n\n## Summary\n\nGuide.\n\n## Implementation\n\n```md\n## Not a section\n```\n\n## Troubleshooting\n\nOther text.\n'
        self.write(self.a, body)
        self.rebuild()
        result = self.run_search('CNN', mode='section', section='implementation')[0]['results'][0]
        self.assertIn('## Not a section', result['content'])
        self.assertNotIn('Other text.', result['content'])
        self.assertEqual(self.run_search('CNN', mode='section', section='absent')[0]['reason'], 'section-unavailable')

    def test_selected_body_change_is_rejected(self):
        path = self.root / 'references/deep-learning/cnn-basics.md'
        path.write_text(path.read_text() + '\nChanged.\n')
        with self.assertRaisesRegex(common.KnowledgeError, 'stale selected entry'):
            self.run_search('CNN', mode='full')

    def test_progressive_loading_does_not_read_bodies_for_metadata_or_summary(self):
        original = Path.read_text
        opened = []
        def observe(path, *args, **kwargs):
            opened.append(path)
            return original(path, *args, **kwargs)
        with patch.object(Path, 'read_text', observe):
            metadata, _ = self.run_search('CNN', mode='metadata')
            self.run_search('CNN')
        self.assertFalse(any('references' in path.parts for path in opened))
        self.assertNotIn('summary', metadata['results'][0])
        self.assertNotIn('content', metadata['results'][0])
        opened.clear()
        with patch.object(Path, 'read_text', observe):
            self.run_search('CNN', mode='section', section='implementation')
        self.assertEqual([p.name for p in opened if 'references' in p.parts], ['cnn-basics.md'])

    def test_budget_enforces_rendered_bytes_and_valid_json(self):
        self.a['title'] = 'CNN học máy 🧠'
        self.write(self.a)
        self.rebuild()
        for budget in (512, 1000, 2500, 8192):
            for output_format in ('json', 'text'):
                with self.subTest(budget=budget, format=output_format):
                    payload, output = search.search(self.root, 'training', budget=budget, output_format=output_format)
                    size = len(output.encode('utf-8'))
                    self.assertLessEqual(size, budget)
                    self.assertEqual(payload['output_bytes'], size)
                    self.assertEqual(payload['estimated_tokens'], (size + 3) // 4)
                    if output_format == 'json':
                        self.assertEqual(json.loads(output), payload)
        self.assertEqual(self.run_search(budget=512)[0]['status'], 'budget-exhausted')

    def test_no_results_and_partial_query(self):
        self.assertEqual(self.run_search('unknownword')[0]['reason'], 'no-match')
        result = self.run_search('CNN unknownword')[0]['results'][0]
        self.assertEqual(result['unmatched_query_terms'], ['unknownword'])

    def test_function_words_do_not_create_spurious_matches(self):
        self.assertEqual(self.run_search('a the and unknownword')[0]['results'], [])

    def test_cli_json_and_invalid_options(self):
        valid = self.cli('search.py', 'convnet', '--format', 'json', '--top-k', '1')
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(json.loads(valid.stdout)['results'][0]['id'], 'cnn-basics')
        self.assertEqual(self.cli('search.py', 'CNN', '--top-k', '0').returncode, 2)
        self.assertEqual(self.cli('search.py', 'CNN', '--budget', '10').returncode, 2)
        self.assertEqual(self.cli('validate.py').returncode, 0)

    def test_unsafe_catalog_path_is_rejected(self):
        data = common.read_json(self.root / 'catalog.json')
        data['entries'][0]['path'] = '../outside.md'
        (self.root / 'catalog.json').write_text(common.encode(data))
        with self.assertRaisesRegex(common.KnowledgeError, 'unsafe path'):
            self.run_search()

    def test_missing_catalog_entry_file_is_rejected(self):
        (self.root / 'references/deep-learning/cnn-basics.md').unlink()
        with self.assertRaisesRegex(common.KnowledgeError, 'missing or unsafe file'):
            self.run_search()

    def test_malformed_catalog_domain_is_reported_cleanly(self):
        data = common.read_json(self.root / 'catalog.json')
        data['domains'][0]['parent'] = []
        (self.root / 'catalog.json').write_text(common.encode(data))
        result = self.cli('search.py', 'training', '--domain', 'deep-learning')
        self.assertEqual(result.returncode, 2)
        self.assertNotIn('Traceback', result.stderr)

    def test_duplicate_sections_and_unclosed_fences(self):
        for body in ('## Summary\nA\n## Summary\nB\n', '## Summary\nA\n```python\nx = 1\n'):
            with self.subTest(body=body), self.assertRaises(common.KnowledgeError):
                common.sections(body)

    def test_taxonomy_cycle_is_rejected(self):
        data = common.read_json(self.root / 'taxonomy.json')
        data['domains'][0]['parent'] = data['domains'][0]['id']
        (self.root / 'taxonomy.json').write_text(common.encode(data))
        with self.assertRaisesRegex(common.KnowledgeError, 'domain cycle'):
            common.build_catalog(self.root)


if __name__ == '__main__':
    unittest.main()
