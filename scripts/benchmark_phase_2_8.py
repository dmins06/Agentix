#!/usr/bin/env python3
"""Run reproducible Phase 2.8 CPU/GPU performance benchmarks (serialized RTX 3050)."""
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/evaluation/phase-2.8-performance-results.json'


def _square_sum(chunk):
    total = 0.0
    for x in chunk:
        total += x * x
    return total


def bench_pruning(device):
    torch.manual_seed(42)
    layer = nn.Linear(512, 512).to(device)
    x = torch.randn(64, 512, device=device)
    for _ in range(5):
        _ = layer(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        out_dense = layer(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000 / 30

    prune.l1_unstructured(layer, name='weight', amount=0.7)
    sparsity = float((layer.weight == 0).sum().item() / layer.weight.numel())
    for _ in range(5):
        _ = layer(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        out_pruned = layer(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    pruned_ms = (time.perf_counter() - t0) * 1000 / 30
    max_abs_diff = float((out_dense - out_pruned).abs().max().item())
    return {
        'device': str(device),
        'shape': [512, 512],
        'target_sparsity': 0.7,
        'measured_sparsity': round(sparsity, 4),
        'dense_ms': round(dense_ms, 4),
        'masked_dense_ms': round(pruned_ms, 4),
        'output_max_abs_diff': round(max_abs_diff, 4),
        'note': 'Unstructured zero-masking keeps dense shape; no automatic speedup expected.',
    }


def bench_quantization():
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.25, size=(512, 512)).astype(np.float32)
    # Per-tensor symmetric INT8 fake quantization
    qmax = 127
    scale_t = float(np.max(np.abs(w)) / qmax)
    w_qt = np.clip(np.round(w / scale_t), -qmax, qmax) * scale_t
    err_t = float(np.sqrt(np.mean((w - w_qt) ** 2)))

    # Per-channel symmetric INT8 fake quantization
    scale_c = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / qmax, 1e-8)
    w_qc = np.clip(np.round(w / scale_c), -qmax, qmax) * scale_c
    err_c = float(np.sqrt(np.mean((w - w_qc) ** 2)))
    return {
        'dtype_simulated': 'symmetric-int8-fake-quant',
        'fp32_bytes': int(w.nbytes),
        'int8_weight_bytes_theoretical': int(w.size),
        'compression_ratio_weights_only': round(w.nbytes / w.size, 2),
        'per_tensor_rmse': round(err_t, 6),
        'per_channel_rmse': round(err_c, 6),
        'note': 'Analytical fake-quantization RMSE comparison; not INT8 kernel latency.',
    }


def bench_distillation():
    torch.manual_seed(42)
    teacher = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 5))
    student = nn.Linear(32, 5)
    x = torch.randn(128, 32)
    y = torch.randint(0, 5, (128,))
    with torch.no_grad():
        t_logits = teacher(x)
    opt = torch.optim.Adam(student.parameters(), lr=0.05)
    temp, alpha = 3.0, 0.7

    def loss_fn():
        s_logits = student(x)
        hard = F.cross_entropy(s_logits, y)
        soft = F.kl_div(
            F.log_softmax(s_logits / temp, dim=-1),
            F.softmax(t_logits / temp, dim=-1),
            reduction='batchmean',
        ) * (temp ** 2)
        return (1 - alpha) * hard + alpha * soft

    initial = float(loss_fn().item())
    for _ in range(25):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    final = float(loss_fn().item())
    return {
        'teacher_params': sum(p.numel() for p in teacher.parameters()),
        'student_params': sum(p.numel() for p in student.parameters()),
        'temperature': temp,
        'alpha': alpha,
        'initial_loss': round(initial, 4),
        'final_loss_after_25_steps': round(final, 4),
        'improved': final < initial,
    }


def bench_fp32_vs_amp_and_transfer(cuda_available):
    n = 1024
    torch.manual_seed(42)
    a_cpu = torch.randn(n, n, dtype=torch.float32)
    b_cpu = torch.randn(n, n, dtype=torch.float32)
    t0 = time.perf_counter()
    c_cpu = a_cpu @ b_cpu
    cpu_ms = (time.perf_counter() - t0) * 1000

    res = {'matrix_size': n, 'cpu_fp32_ms': round(cpu_ms, 3), 'cuda_available': cuda_available}
    if not cuda_available:
        return res

    # End-to-end H2D + compute + D2H
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    a_g = a_cpu.cuda()
    b_g = b_cpu.cuda()
    c_g = a_g @ b_g
    c_back = c_g.cpu()
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t0) * 1000

    # Warmed compute-only via CUDA events: FP32 vs FP16 AMP
    for _ in range(5):
        _ = a_g @ b_g
        with torch.amp.autocast('cuda', dtype=torch.float16):
            _ = a_g @ b_g
    torch.cuda.synchronize()

    s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(20):
        c_fp32 = a_g @ b_g
    e_ev.record()
    torch.cuda.synchronize()
    gpu_fp32_ms = s_ev.elapsed_time(e_ev) / 20

    s_ev.record()
    for _ in range(20):
        with torch.amp.autocast('cuda', dtype=torch.float16):
            c_amp = a_g @ b_g
    e_ev.record()
    torch.cuda.synchronize()
    gpu_amp_ms = s_ev.elapsed_time(e_ev) / 20

    # Peak memory
    torch.cuda.reset_peak_memory_stats()
    _ = a_g @ b_g
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    res.update({
        'gpu_name': torch.cuda.get_device_name(0),
        'gpu_e2e_incl_transfer_ms': round(e2e_ms, 3),
        'gpu_fp32_event_ms': round(gpu_fp32_ms, 4),
        'gpu_fp16_amp_event_ms': round(gpu_amp_ms, 4),
        'amp_vs_fp32_compute_speedup': round(gpu_fp32_ms / max(gpu_amp_ms, 1e-6), 2),
        'fp32_vs_cpu_max_diff': round(float((c_cpu - c_back).abs().max().item()), 5),
        'amp_vs_fp32_max_diff': round(float((c_fp32 - c_amp.float()).abs().max().item()), 4),
        'peak_allocated_mb': round(peak_mb, 2),
    })
    return res


def bench_python_parallelism():
    n = 400_000
    data = np.linspace(0.0, 1.0, n, dtype=np.float64)
    py_list = data.tolist()

    t0 = time.perf_counter()
    s_py = _square_sum(py_list)
    py_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    s_np = float(np.dot(data, data))
    np_ms = (time.perf_counter() - t0) * 1000

    # Multiprocessing fork overhead demonstration on 2 chunks
    chunks = [py_list[:n // 2], py_list[n // 2:]]
    ctx = mp.get_context('fork') if hasattr(os, 'fork') else mp.get_context()
    t0 = time.perf_counter()
    with ctx.Pool(processes=2) as pool:
        s_mp = sum(pool.map(_square_sum, chunks))
    mp_ms = (time.perf_counter() - t0) * 1000

    return {
        'elements': n,
        'python_loop_ms': round(py_ms, 3),
        'numpy_dot_ms': round(np_ms, 4),
        'multiprocessing_2proc_ms': round(mp_ms, 3),
        'numpy_speedup_vs_loop': round(py_ms / max(np_ms, 1e-6), 1),
        'max_sum_rel_diff': round(abs(s_py - s_np) / max(s_np, 1e-9), 12),
        'mp_matches': math.isclose(s_py, s_mp, rel_tol=1e-9),
        'note': 'Process pool spawn/IPC overhead can exceed compute time on small workloads.',
    }


def main():
    cuda_ok = torch.cuda.is_available() and os.environ.get('AGENTIX_DEVICE', 'cuda') == 'cuda'
    device = torch.device('cuda' if cuda_ok else 'cpu')
    report = {
        'executed_at': '2026-12-22',
        'environment': {
            'platform': platform.platform(),
            'python': sys.version.split()[0],
            'numpy': np.__version__,
            'pytorch': torch.__version__,
            'cuda_runtime': torch.version.cuda,
            'cuda_executed': cuda_ok,
            'gpu': torch.cuda.get_device_name(0) if cuda_ok else None,
        },
        'pruning': bench_pruning(device),
        'quantization': bench_quantization(),
        'distillation': bench_distillation(),
        'matmul_fp32_vs_amp_and_transfer': bench_fp32_vs_amp_and_transfer(cuda_ok),
        'python_parallelism': bench_python_parallelism(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {OUT}')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
