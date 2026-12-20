"""Exercise the real seed library through the public command-line contract."""

import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'skills/agentix-knowledge/scripts'


class KnowledgeLifecycleTests(unittest.TestCase):
    def command(self, name, *args):
        result = subprocess.run([sys.executable, str(SCRIPTS / name), *args],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_real_catalog_and_coverage_are_current(self):
        self.command('index.py', '--check')
        self.command('validate.py')

    def test_seed_retrieval_across_six_domains(self):
        cases = [('CNN', 'deep-learning', 'dl-pytorch-cnn'),
                 ('PPO', 'reinforcement-learning', 'rl-ppo-dqn'),
                 ('AP50', 'computer-vision', 'cv-coco-metrics'),
                 ('forecasting', 'time-series', 'ts-temporal-validation'),
                 ('ETL', 'data-engineering', 'de-idempotent-etl'),
                 ('cloud', 'cloud-computing', 'cloud-architecture-review')]
        for query, domain, expected in cases:
            with self.subTest(domain=domain):
                data = json.loads(self.command('search.py', query, '--domain', domain,
                                               '--format', 'json', '--top-k', '1'))
                self.assertEqual(data['results'][0]['id'], expected)
                self.assertEqual(data['results'][0]['verification_status'], 'verified')


if __name__ == '__main__':
    unittest.main()
