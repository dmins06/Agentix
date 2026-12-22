"""Execute authored Phase 2.8 MLOps, Model Optimization, and HPC examples."""
import json
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / 'skills/agentix-knowledge/references'
MANIFEST = Path(__file__).with_name('phase-2-8-examples.json')


def run_entry_example(rel_path):
    path = REFERENCES / rel_path
    text = path.read_text(encoding='utf-8')
    code = re.findall(r'^```python\n(.*?)^```', text, re.M | re.S)
    if len(code) != 1:
        raise AssertionError(f'{path}: expected exactly one executable python block, found {len(code)}')
    namespace = {'__name__': '__phase_2_8_example__'}
    exec(compile(code[0], str(path), 'exec'), namespace)
    return namespace


class Phase28Examples(unittest.TestCase):
    """Run all 18 Phase 2.8 examples on CPU; selected PyTorch entries also run on CUDA."""


def _make_cpu_test(rel_path):
    def run(self):
        old = os.environ.get('AGENTIX_DEVICE')
        os.environ['AGENTIX_DEVICE'] = 'cpu'
        try:
            run_entry_example(rel_path)
        finally:
            if old is None:
                os.environ.pop('AGENTIX_DEVICE', None)
            else:
                os.environ['AGENTIX_DEVICE'] = old
    return run


def _make_cuda_test(rel_path):
    def run(self):
        if os.environ.get('AGENTIX_DEVICE') != 'cuda':
            self.skipTest('Run with AGENTIX_DEVICE=cuda via scripts/ml_python.sh for GPU validation')
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA device not available')
        run_entry_example(rel_path)
    return run


if MANIFEST.exists():
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    is_cuda = os.environ.get('AGENTIX_DEVICE') == 'cuda'
    for item in data['entries']:
        name = item['id'].replace('-', '_')
        setattr(Phase28Examples, f'test_cpu_{name}', _make_cpu_test(item['path']))
        if is_cuda and item.get('cuda', False):
            setattr(Phase28Examples, f'test_cuda_{name}', _make_cuda_test(item['path']))

if __name__ == '__main__':
    unittest.main()
