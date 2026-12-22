---
{
  "id": "hpc-gpu-memory-profiling",
  "title": "GPU memory management, mixed precision, and PyTorch profiling",
  "domain": "high-performance-computing",
  "subdomain": "Memory Management and Profiling",
  "tags": [
    "gpu-memory",
    "caching-allocator",
    "gradient-checkpointing",
    "mixed-precision",
    "pytorch-profiler",
    "oom-diagnosis"
  ],
  "aliases": [
    "PyTorch caching allocator",
    "activation checkpointing",
    "torch.profiler workflow",
    "Nsight Systems vs Nsight Compute"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-training-loops",
    "hpc-cuda-execution-memory"
  ],
  "related_entries": [
    "hpc-cuda-execution-memory",
    "hpc-cpu-gpu-architecture",
    "llm-quantization-memory",
    "dl-training-diagnostics",
    "hpc-distributed-training"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "PyTorch CUDA Semantics",
      "url": "https://docs.pytorch.org/docs/stable/notes/cuda.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "PyTorch uses a caching memory allocator to avoid expensive cudaMalloc/cudaFree calls; memory_allocated tracks active tensors while memory_reserved tracks blocks cached from the driver."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch Automatic Mixed Precision",
      "url": "https://docs.pytorch.org/docs/stable/amp.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "torch.amp.autocast selectively executes eligible operations in lower precision (FP16 or BF16) to cut memory and increase throughput; FP16 training pairs with GradScaler to prevent gradient underflow."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch Profiler Recipe",
      "url": "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "torch.profiler.profile collects operator timings, input shapes, and tensor memory allocations across CPU and optional CUDA activities."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; profiler executed with ProfilerActivity.CPU only; Nsight Systems/Compute and NVTX are conceptual and NOT installed locally."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable CPU PyTorch profiler and gradient checkpointing equivalence checks passed cleanly.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# GPU memory management, mixed precision, and PyTorch profiling

## Summary

Deep learning memory bottlenecks arise from parameters, gradients, optimizer states, and especially saved forward activations, compounded by allocator fragmentation. PyTorch's caching allocator reuses freed GPU blocks without returning them immediately to the OS driver; combining gradient checkpointing, `torch.amp.autocast` mixed precision, and systematic profiling via `torch.profiler.profile` (plus Nsight tools for low-level GPU timelines and kernels) isolates both OOM causes and execution hotspots.

## Definition

### PyTorch CUDA caching allocator

Calling `cudaMalloc` and `cudaFree` synchronously stalls the GPU pipeline. Instead, PyTorch maintains a **caching allocator** splitting memory into *small* and *large* pools:

- **`memory_allocated()`**: bytes currently occupied by live PyTorch tensors.
- **`memory_reserved()`**: total bytes held by the caching allocator from the CUDA driver (always $\ge \text{memory\_allocated}$).
- **Fragmentation gap**: large `reserved - allocated` values with free blocks split into non-contiguous chunks that cannot satisfy a new large tensor request, causing **CUDA Out of Memory (OOM)** even when total free bytes appear sufficient. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (on supported Linux CUDA setups) reduces external fragmentation by letting virtual memory segments grow incrementally.

Note on local environment: **NVIDIA Nsight Systems, Nsight Compute, and NVTX are not installed locally**; they are described conceptually below alongside executable CPU `torch.profiler.profile`.

## Mathematical foundations

### Activation checkpointing trade-off

Consider a sequential network of $L$ uniform layers, each saving $a$ bytes of activation for backpropagation and costing $f$ forward FLOPs (backward costs $\approx 2f$ FLOPs, total $3Lf$).

- **Standard training**: stores all $L$ activations ($M_{\text{act}} = L \cdot a$), compute $= 3 L f$.
- **Checkpointing every $\sqrt{L}$ layers**: stores only $\sqrt{L}$ segment boundaries plus $\sqrt{L}$ active intra-segment activations during backward recomputation:

$$M_{\text{act}}^{\text{ckpt}} = O\!\bigl(\sqrt{L} \cdot a\bigr), \qquad W_{\text{ckpt}} \approx (L + 2L + L)f = 4 L f \quad (\approx +33\% \text{ compute}).$$

This sublinear activation scaling frequently unlocks larger micro-batches or longer context windows with modest wall-clock overhead.

## Mechanism

### Automatic Mixed Precision (`torch.amp.autocast`)

`torch.amp.autocast(device_type, dtype=...)` casts eligible compute-intensive ops (GEMMs, convolutions) to FP16 or BF16 while keeping numerically sensitive reductions (softmax, LayerNorm, cross-entropy) in FP32:

- **BF16** shares FP32's 8-bit exponent range—no `GradScaler` required in typical training.
- **FP16** has only a 5-bit exponent, risking gradient underflow to zero; pair with `torch.amp.GradScaler` to multiply the loss before backward and unscale/skip inf-NaN steps before `optimizer.step()`.

### Profiling tool hierarchy

| Tool | Layer | Answers | Local Status |
| --- | --- | --- | --- |
| `torch.profiler.profile` | Framework / operator | Which PyTorch ops, shapes, and allocations dominate time & memory? | Installed (CPU-tested here) |
| Nsight Systems (`nsys`) | System / timeline | Are there CPU launch bubbles, DataLoader stalls, or un-overlapped NCCL waits? | Conceptual only |
| Nsight Compute (`ncu`) | Single CUDA kernel | Roofline placement, warp stall reasons, bank conflicts, register spills | Conceptual only |
| NVTX ranges | Annotation API | Labels user phases (`fwd`, `bwd`, `step`) inside Nsight timelines | Conceptual only |

## When to use

- Training hits OOM or exhibits high `reserved - allocated` fragmentation gaps.
- Profiling step times to verify whether the bottleneck is data loading, Python overhead, memory-bound elementwise ops, or compute-bound matmuls.
- Enabling gradient checkpointing and mixed precision to increase effective batch size or context length cleanly.

## When not to use

- Calling `torch.cuda.empty_cache()` inside every training iteration—it forces driver frees and future reallocations, degrading throughput without fixing peak live tensor memory.
- Enabling `torch.profiler.profile` continuously in production training jobs without a bounded schedule (`wait`, `warmup`, `active`, `repeat`), as profiler hooks add memory and CPU overhead.

## Implementation

The CPU-only PyTorch snippet (1) verifies that `torch.utils.checkpoint.checkpoint` produces identical outputs and gradients to standard execution, and (2) runs `torch.profiler.profile` with `ProfilerActivity.CPU`, `record_shapes=True`, and `profile_memory=True` to capture the top operators deterministically.

```python
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint

torch.manual_seed(9)


class TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TinyStack(nn.Module):
    def __init__(self, dim: int = 64, depth: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
        for blk in self.blocks:
            if use_ckpt:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


model_std = TinyStack(dim=64, depth=4)
model_ckpt = TinyStack(dim=64, depth=4)
model_ckpt.load_state_dict(model_std.state_dict())

x = torch.randn(16, 64)
y_std = model_std(x, use_ckpt=False)
y_std.sum().backward()

y_ckpt = model_ckpt(x, use_ckpt=True)
y_ckpt.sum().backward()

torch.testing.assert_close(y_std, y_ckpt, rtol=1e-6, atol=1e-6)
for p1, p2 in zip(model_std.parameters(), model_ckpt.parameters()):
    torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)

# Profile a single forward+backward step on CPU with shape and memory tracking
model_std.zero_grad(set_to_none=True)
with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    profile_memory=True,
) as prof:
    loss = model_std(x, use_ckpt=False).pow(2).mean()
    loss.backward()

events = prof.key_averages()
top_op = max(events, key=lambda e: e.self_cpu_time_total)
total_cpu_us = sum(e.self_cpu_time_total for e in events)
assert len(events) > 0 and total_cpu_us > 0

print(
    f"ckpt_equiv_ok=True ops={len(events)} top_op={top_op.key} "
    f"top_self_us={top_op.self_cpu_time_total:.1f} total_self_us={total_cpu_us:.1f}"
)
```

## Best practices

- Use `optimizer.zero_grad(set_to_none=True)` instead of zero-filling tensors in place, lowering peak memory and avoiding memset kernels.
- Use `use_reentrant=False` with `torch.utils.checkpoint.checkpoint` for cleaner autograd behavior and compatibility with DDP/FSDP.
- Always skip warmup iterations (`wait=1, warmup=1, active=3`) before drawing conclusions from profiler traces so JIT/allocator setup does not skew results.
- Keep reference memory snapshots (`memory_allocated` vs `memory_reserved`) around suspected leak sites inside the training loop (e.g., forgetting `.detach()` when logging scalar losses).

## Common mistakes

- Appending non-detached loss tensors (`losses.append(loss)`) to a Python list, retaining entire autograd graphs across steps until OOM.
- Running `FP16` autocast without `GradScaler`, causing tiny gradients to flush to zero and stalling convergence.
- Using `torch.cuda.empty_cache()` in a tight loop to "fix" OOM caused by genuinely oversized activations.
- Profiling step 0 only, where allocator warming and cuDNN/kernel autotuning dominate runtime.

## Evaluation and validation

Verify profiling changes by comparing steady-state step time, peak allocated/reserved memory, and task convergence (loss curve parity for AMP/checkpointing) over multiple steps. For OOM diagnosis, distinguish monotonic growth (graph leak) from flat high peak (batch size or activation size exceeds VRAM).

## Computational considerations

Gradient checkpointing adds $\approx 33\%$ forward recomputation FLOPs in exchange for dramatic activation memory savings; checkpoint only the heavy blocks (e.g., transformer layers) rather than cheap norms. Profiling with `profile_memory=True` and `with_stack=True` adds measurable CPU overhead, so keep those flags enabled only during targeted diagnostic captures.

## References

- [PyTorch CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) — PyTorch stable documentation; accessed 2026-12-22.
- [PyTorch Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html) — PyTorch stable documentation; accessed 2026-12-22.
- [PyTorch Profiler Recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — PyTorch stable documentation; accessed 2026-12-22.

## Related entries

- `hpc-cuda-execution-memory`
- `hpc-cpu-gpu-architecture`
- `llm-quantization-memory`
- `dl-training-diagnostics`
- `hpc-distributed-training`
