"""Execute the explicit allowlist of locally authored Phase 2.5 Specialized AI examples."""
import json
import os
import unittest
from pathlib import Path
from test_foundation import example

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads(Path(__file__).with_name('specialized-ai-examples.json').read_text())
CUDA_IDS = set(MANIFEST['cuda_capable_ids'])


class SpecializedAIExamples(unittest.TestCase):
    """Examples assert independent arithmetic, invariants, shape contracts and expected behaviors."""


def _test(path, entry_id):
    def run(self):
        if os.environ.get('AGENTIX_DEVICE') == 'cuda' and entry_id not in CUDA_IDS:
            self.skipTest(f'{entry_id} is CPU-only')
        example(path)
    return run


for entry in MANIFEST['entries']:
    path = (ROOT / entry['path']).resolve()
    if not path.is_relative_to(ROOT / 'skills/agentix-knowledge/references'):
        raise ValueError('Example path outside the authored reference library')
    prefix = 'test_cuda_' if entry['id'] in CUDA_IDS else 'test_cpu_'
    setattr(SpecializedAIExamples, prefix + entry['id'].replace('-', '_'), _test(path, entry['id']))
