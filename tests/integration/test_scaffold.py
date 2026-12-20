"""Regression checks for malformed scaffold artifacts in an isolated copy."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('validate_scaffold', ROOT / 'scripts/validate_scaffold.py')
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class ScaffoldValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'repo'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('.git', '__pycache__', '.venv'))

    def write(self, name, content):
        (self.root / name).write_text(content, encoding='utf-8')

    def errors(self):
        return '\n'.join(VALIDATOR.validate(self.root))

    def test_repository_is_valid(self):
        self.assertEqual(VALIDATOR.validate(self.root), [])

    def test_links_and_fragments(self):
        path = self.root / 'docs/link-check.md'
        path.write_text('[valid](../README.md#architecture)\n', encoding='utf-8')
        self.assertEqual(VALIDATOR.validate(self.root), [])
        path.write_text('[bad](missing.md)\n[bad anchor](../README.md#missing-heading)\n', encoding='utf-8')
        errors = self.errors()
        self.assertIn('broken or external local link', errors)
        self.assertIn('missing heading anchor', errors)

    def test_rejects_malformed_and_nonstandard_json(self):
        for content in ('{', '{"a": NaN}', '{"a": 1, "a": 2}'):
            with self.subTest(content=content):
                self.write('docs/bad.json', content + '\n')
                self.assertIn('docs/bad.json:', self.errors())

    def test_rejects_invalid_skill_metadata(self):
        self.write('skills/agentix-knowledge/SKILL.md', '---\nname: wrong-name\ndescription: Example\n---\n')
        self.assertIn('skill name must match', self.errors())
        self.write('skills/agentix-knowledge/SKILL.md', '---\nname: agentix-knowledge\n---\n')
        self.assertIn('skill description', self.errors())

    def test_rejects_missing_and_escaping_mapped_paths(self):
        path = self.root / '.agentix/FILE_MAP.json'
        data = json.loads(path.read_text())
        (self.root.parent / 'outside.md').write_text('outside\n', encoding='utf-8')
        for target in ('missing.py', '../outside.md', str(self.root.parent / 'outside.md')):
            with self.subTest(target=target):
                data['modules'][0]['paths'] = [target]
                path.write_text(json.dumps(data) + '\n', encoding='utf-8')
                self.assertIn('missing or unsafe mapped file', self.errors())

    def test_rejects_unknown_dependencies(self):
        path = self.root / '.agentix/FILE_MAP.json'
        data = json.loads(path.read_text())
        data['modules'][0]['depends_on'] = ['unknown-module']
        path.write_text(json.dumps(data) + '\n', encoding='utf-8')
        self.assertIn('invalid module dependencies', self.errors())

    def test_rejects_undeclared_diagram_nodes(self):
        self.write('docs/bad.mmd', 'flowchart TD\n    A[Known]\n    A --> Missing\n')
        self.assertIn('undeclared node', self.errors())

    def test_rejects_missing_required_files(self):
        (self.root / '.agentix/HANDOFF.md').unlink()
        self.assertIn('missing required file: .agentix/HANDOFF.md', self.errors())

    def test_rejects_trailing_whitespace(self):
        self.write('docs/whitespace.md', 'Text with trailing spaces  \n')
        self.assertIn('trailing whitespace', self.errors())

    def test_rejects_invalid_state(self):
        path = self.root / '.agentix/STATE.json'
        data = json.loads(path.read_text())
        data['git_baseline'] = 'not-a-commit'
        data['updated_at'] = '2026-02-30'
        path.write_text(json.dumps(data) + '\n', encoding='utf-8')
        errors = self.errors()
        self.assertIn('invalid Git baseline', errors)
        self.assertIn('invalid state update date', errors)


if __name__ == '__main__':
    unittest.main()
