"""Execute the explicit allowlist of locally authored Phase 2.4 examples."""
import json
import unittest
from pathlib import Path
from test_foundation import example

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name('ml-dl-examples.json')

class MachineLearningExamples(unittest.TestCase):
    """Examples assert independent arithmetic, invariants and expected failures."""

def _test(path):
    def run(self):
        example(path)
    return run

for entry in json.loads(MANIFEST.read_text())['entries']:
    path = (ROOT / entry['path']).resolve()
    if not path.is_relative_to(ROOT / 'skills/agentix-knowledge/references'):
        raise ValueError('Example path outside the authored reference library')
    setattr(MachineLearningExamples, 'test_' + entry['id'].replace('-', '_'), _test(path))
