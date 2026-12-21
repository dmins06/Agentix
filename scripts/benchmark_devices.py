#!/usr/bin/env python3
"""Small synchronized CPU/CUDA throughput probe; not an end-to-end phase benchmark."""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
import torch

def measure(fn, device, repeats):
    for _ in range(3):
        fn()
    if device == 'cuda':
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = fn()
        if device == 'cuda':
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {'median_ms': statistics.median(samples), 'min_ms': min(samples), 'max_ms': max(samples)}, result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('docs/evaluation/phase-2.4-device-results.json'))
    p.add_argument('--repeats', type=int, default=10)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA explicitly requested but unavailable; no silent CPU fallback.')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(21)
    rows = []
    for size in [128, 1024]:
        a, b = torch.randn(size, size), torch.randn(size, size)
        cpu, expected = measure(lambda: a @ b, 'cpu', args.repeats)
        ga, gb = a.cuda(), b.cuda()
        gpu, actual = measure(lambda: ga @ gb, 'cuda', args.repeats)
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
        transfer, returned = measure(lambda: (a.cuda() @ b.cuda()).cpu(), 'cuda', args.repeats)
        torch.testing.assert_close(returned, expected, rtol=1e-4, atol=1e-4)
        rows.append({'matrix_shape': [size, size], 'cpu': cpu, 'cuda_resident': gpu,
                     'cuda_with_input_and_output_transfers': transfer,
                     'resident_speedup': cpu['median_ms'] / gpu['median_ms'],
                     'transfer_inclusive_speedup': cpu['median_ms'] / transfer['median_ms']})
    props = torch.cuda.get_device_properties(0)
    result = {'executed_at': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
              'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
              'gpu': props.name, 'gpu_memory_bytes': props.total_memory, 'cpu_threads': torch.get_num_threads(),
              'dtype': 'float32', 'tf32': False, 'repeats': args.repeats, 'warmups': 3, 'rows': rows,
              'limits': ['Single-device microbenchmark with synchronized timing; startup excluded.',
                         'Resident timings exclude transfers; transfer-inclusive timings are separate.',
                         'CPU uses the recorded thread count; hardware contention and thermal state are uncontrolled.',
                         'No claim that all examples, scikit-learn workloads or the full phase become faster.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
