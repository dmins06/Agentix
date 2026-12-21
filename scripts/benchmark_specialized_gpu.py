#!/usr/bin/env python3
"""Synchronized CPU vs CUDA inference microbenchmarks for Phase 2.5 Specialized AI workloads."""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch import nn


def measure(fn, device, warmups, repeats):
    for _ in range(warmups):
        fn()
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = fn()
        if device == 'cuda':
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    peak_mem = int(torch.cuda.max_memory_allocated()) if device == 'cuda' else None
    return {
        'median_ms': statistics.median(samples),
        'min_ms': min(samples),
        'max_ms': max(samples),
        'peak_gpu_memory_bytes': peak_mem,
    }, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('docs/evaluation/phase-2.5-gpu-results.json'))
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--warmups', type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; GPU benchmark skipped without silent CPU fallback.')

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(25)

    workloads = [
        (
            'cv-cnn-inference',
            nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10),
            ),
            (16, 3, 64, 64),
        ),
        (
            'nlp-transformer-encoder-inference',
            nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0, batch_first=True),
            (16, 64, 128),
        ),
        (
            'ts-lstm-forecast-inference',
            nn.LSTM(input_size=16, hidden_size=128, num_layers=2, batch_first=True),
            (32, 64, 16),
        ),
    ]

    rows = []
    for name, model_cpu, shape in workloads:
        model_cpu = model_cpu.eval()
        x_cpu = torch.randn(*shape)
        def run_cpu():
            with torch.inference_mode():
                out = model_cpu(x_cpu)
                return out[0] if isinstance(out, tuple) else out
        cpu_stats, expected = measure(run_cpu, 'cpu', args.warmups, args.repeats)

        model_gpu = model_cpu.to('cuda').eval()
        x_gpu = x_cpu.to('cuda')
        def run_gpu_resident():
            with torch.inference_mode():
                out = model_gpu(x_gpu)
                return out[0] if isinstance(out, tuple) else out
        gpu_res_stats, actual_res = measure(run_gpu_resident, 'cuda', args.warmups, args.repeats)
        torch.testing.assert_close(actual_res.cpu(), expected, rtol=1e-4, atol=1e-4)

        def run_gpu_transfer():
            with torch.inference_mode():
                out = model_gpu(x_cpu.to('cuda'))
                t = out[0] if isinstance(out, tuple) else out
                return t.cpu()
        gpu_xfer_stats, actual_xfer = measure(run_gpu_transfer, 'cuda', args.warmups, args.repeats)
        torch.testing.assert_close(actual_xfer, expected, rtol=1e-4, atol=1e-4)

        rows.append({
            'workload': name,
            'batch_size': shape[0],
            'input_shape': list(shape),
            'cpu': cpu_stats,
            'cuda_resident': gpu_res_stats,
            'cuda_transfer_inclusive': gpu_xfer_stats,
            'resident_speedup': cpu_stats['median_ms'] / gpu_res_stats['median_ms'],
            'transfer_inclusive_speedup': cpu_stats['median_ms'] / gpu_xfer_stats['median_ms'],
        })

    props = torch.cuda.get_device_properties(0)
    result = {
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'gpu': props.name,
        'gpu_memory_bytes': props.total_memory,
        'cpu_threads': torch.get_num_threads(),
        'dtype': 'float32',
        'tf32': False,
        'warmups': args.warmups,
        'repeats': args.repeats,
        'rows': rows,
        'limits': [
            'Lightweight synthetic inference microbenchmarks; excludes interpreter startup and data loading.',
            'GPU-resident timing excludes host-to-device and device-to-host transfers; transfer-inclusive timing is reported separately.',
            'Single laptop GPU with uncontrolled thermal/power state; do not extrapolate to all model sizes or training loops.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
