"""Execute explicitly scoped, repository-authored examples, never retrieved external code.

NumPy/SciPy are optional for retrieval but required for this numerical suite.
No silent dependency skips: install requirements-numerical.txt to run this suite.
"""
import re
import unittest
from pathlib import Path
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / 'skills/agentix-knowledge/references'


def example(path):
    text = path.read_text(encoding='utf-8')
    code = re.findall(r'^```python\n(.*?)^```', text, re.M | re.S)
    if len(code) != 1:
        raise AssertionError(f'{path}: expected exactly one executable example')
    namespace = {'__name__': '__knowledge_example__'}
    exec(compile(code[0], str(path), 'exec'), namespace)
    return namespace


class FoundationExamples(unittest.TestCase):
    """Each example contains explicit tolerances and analytical/invariant checks."""


def _test(path):
    def run(self):
        example(path)
    return run


# Scope is local authored foundation directories, independent of search results.
for domain in ('mathematics', 'probability-statistics'):
    for path in sorted((REFERENCES / domain).glob('*.md')):
        setattr(FoundationExamples, 'test_' + path.stem.replace('-', '_'), _test(path))

if __name__ == '__main__':
    unittest.main()
