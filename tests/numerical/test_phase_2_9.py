"""Execute authored Phase 2.9 Research, Visualization, and Advanced DS/SE examples."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / 'skills/agentix-knowledge/references'
MANIFEST = Path(__file__).with_name('phase-2-9-examples.json')


def run_entry_example(rel_path):
    path = REFERENCES / rel_path
    text = path.read_text(encoding='utf-8')
    code = re.findall(r'^```python\n(.*?)^```', text, re.M | re.S)
    if len(code) != 1:
        raise AssertionError(f'{path}: expected exactly one executable python block, found {len(code)}')
    namespace = {'__name__': '__phase_2_9_example__'}
    exec(compile(code[0], str(path), 'exec'), namespace)
    return namespace


class Phase29Examples(unittest.TestCase):
    """Run all 24 Phase 2.9 CPU examples."""


def _make_test(rel_path):
    def run(self):
        run_entry_example(rel_path)
    return run


if MANIFEST.exists():
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for item in data['entries']:
        name = item['id'].replace('-', '_')
        setattr(Phase29Examples, f'test_{name}', _make_test(item['path']))

if __name__ == '__main__':
    unittest.main()
