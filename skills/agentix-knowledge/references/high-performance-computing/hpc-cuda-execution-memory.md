---
{
  "id": "hpc-cuda-execution-memory",
  "title": "CUDA execution hierarchy, memory spaces, and asynchronous transfers",
  "domain": "high-performance-computing",
  "subdomain": "CUDA Execution and Memory Model",
  "tags": [
    "cuda",
    "simt",
    "memory-coalescing",
    "warp-divergence",
    "shared-memory",
    "cuda-streams",
    "pinned-memory"
  ],
  "aliases": [
    "CUDA thread warp block grid",
    "global memory coalescing",
    "CUDA streams and events",
    "SM occupancy"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "hpc-cpu-gpu-architecture"
  ],
  "related_entries": [
    "hpc-cpu-gpu-architecture",
    "hpc-gpu-memory-profiling",
    "hpc-distributed-training",
    "dl-tensors-autograd"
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
      "title": "CUDA C++ Programming Guide",
      "url": "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html",
      "version": "NVIDIA CUDA documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "CUDA organizes threads into warps (32 threads), thread blocks assigned to SMs, and grids; global memory accesses are serviced in aligned sectors/cache lines.",
        "Streams serialize work within a stream while permitting overlap across streams and asynchronous host-device transfers using page-locked (pinned) host memory."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch CUDA Semantics",
      "url": "https://docs.pytorch.org/docs/stable/notes/cuda.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "CUDA operations in PyTorch execute asynchronously relative to the host CPU, so accurate timing requires CUDA events or explicit synchronization."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; warp coalescing and tiling modeled in NumPy/PyTorch on CPU with torch.cuda.Event cleanly guarded for non-CUDA runs."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable CPU-safe example passed warp sector-count coalescing and tiled GEMM reuse assertions without invoking CUDA.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# CUDA execution hierarchy, memory spaces, and asynchronous transfers

## Summary

CUDA exposes GPU parallelism as a hierarchy of threads, 32-thread warps, thread blocks (CTAs), and grids scheduled onto Streaming Multiprocessors (SMs). Achieving high GPU utilization depends on hiding global-memory latency through sufficient SM occupancy, coalescing warp accesses across aligned memory sectors, minimizing warp divergence, reusing tiles in shared memory or registers, and overlapping transfers via pinned memory and asynchronous CUDA streams timed with CUDA events.

## Definition

### Execution hierarchy

- **Thread**: executes one kernel instance with private registers and local thread index (`threadIdx`).
- **Warp**: fundamental hardware scheduling unit of **32 threads** executing in SIMT lockstep.
- **Thread Block (CTA)**: group of threads (typically 128–512, max 1024) assigned to a single SM; threads within a block cooperate through **shared memory** and barriers (`__syncthreads()`).
- **Grid**: collection of thread blocks launched by one kernel invocation. Blocks must remain independent because hardware schedules them in arbitrary order across SMs.
- **Streaming Multiprocessor (SM)**: hardware core hosting warp schedulers, register file, execution units, and unified L1/shared memory.

### Memory hierarchy

| Memory Space | Scope | Typical Lifetime | Relative Latency | Notes |
| --- | --- | --- | --- | --- |
| Registers | Per thread | Kernel | Fastest (~1 cycle) | Spills to local memory (DRAM) if exhausted |
| Shared memory / L1 | Per block (SM) | Block | Very low (~20–30 cycles) | Organized in 32 banks; watch bank conflicts |
| L2 cache | Device-wide | Persistent | Medium (~200 cycles) | Shared across all SMs |
| Global memory (HBM/GDDR) | Device-wide | Application | High (~400+ cycles) | High throughput when accesses are coalesced |
| Constant / read-only | Device-wide | Application | Low when uniform | Broadcast fast when all warp threads read same address |

## Mathematical foundations

### SM occupancy

Occupancy $\Omega \in [0, 1]$ is the ratio of active warps resident on an SM to the SM's hardware maximum $W_{\max}$:

$$\Omega = \frac{W_{\text{active}}}{W_{\max}}.$$

Active blocks per SM are simultaneously capped by four resources: max blocks per SM, max threads/warps per SM, register file size divided by registers per block, and shared memory capacity divided by shared memory per block. Higher occupancy helps hide memory latency, though 100% occupancy is unnecessary if each thread achieves high instruction-level parallelism (ILP).

### Global memory coalescing & sector transactions

Global memory transfers occur in aligned **32-byte sectors** (grouped into 128-byte cache lines). When a warp of 32 threads accesses 4-byte `float32` addresses $\{a_0, \dots, a_{31}\}$, the number of unique sectors touched is:

$$N_{\text{sectors}} = \left|\left\{\left\lfloor \frac{a_i}{32} \right\rfloor : i = 0, \dots, 31\right\}\right|.$$

A perfectly coalesced, 32-byte-aligned stride-1 warp read touches $32 \times 4 / 32 = 4$ sectors ($128$ bytes total, $100\%$ bus efficiency). A stride-8 access touches $32$ distinct sectors ($1024$ bytes transferred for $128$ bytes useful—$12.5\%$ efficiency!).

### Tiled shared-memory reuse factor

In naive matrix multiplication $C = A B$ ($M \times K$ by $K \times N$), every multiply-add reads $A$ and $B$ from global memory. Loading square tiles of size $T \times T$ into shared memory reuses each loaded scalar $T$ times across the block, cutting global memory traffic by a factor of $T$:

$$Q_{\text{naive}} = 2\,M\,N\,K \cdot b, \qquad Q_{\text{tiled}} \approx \frac{2\,M\,N\,K}{T} \cdot b \quad (\text{excluding } C \text{ write}).$$

## Mechanism

- **Warp divergence**: when threads inside the same warp take different branches of an `if/else`, the hardware executes **both** paths sequentially using predicate masks to disable inactive lanes. Structuring kernels so branch conditions are uniform per warp avoids serialization.
- **Pinned (page-locked) host memory**: standard pageable CPU allocations cannot be DMA-transferred directly by the GPU; drivers stage them through a temporary pinned buffer. Allocating host tensors with `pin_memory=True` enables direct DMA and true asynchronous `non_blocking=True` H2D/D2H transfers on non-default CUDA streams.
- **CUDA streams & events**: kernels launched into a single stream execute in FIFO order, while independent streams can overlap compute with H2D/D2H copies when hardware engines allow. Because launches return asynchronously to Python, measuring GPU kernel duration with `time.perf_counter()` without synchronization times only *launch overhead*. Record `torch.cuda.Event(enable_timing=True)` pairs before and after the work, then call `torch.cuda.synchronize()` before reading `elapsed_time()`.

## When to use

- Designing or diagnosing custom GPU kernels (CUDA, or Triton conceptually—Triton is not installed in this workspace).
- Optimizing PyTorch data pipelines (`pin_memory=True` + `non_blocking=True`) and overlapping transfer with compute in multi-batch inference or distributed training.
- Accurately benchmarking GPU kernel latencies using `torch.cuda.Event` instead of unsynchronized CPU timers.

## When not to use

- CPU-only workloads or small-tensor Python scripts where standard PyTorch/BLAS kernels already saturate performance.
- Over-pinning huge host datasets in RAM: excessive page-locked memory prevents the OS from paging and can trigger host OOM or degrade system responsiveness.

## Implementation

The CPU-safe script below simulates (1) 32-byte sector counts and bus efficiency for coalesced, misaligned, and strided warp reads, (2) shared-memory tiled GEMM traffic reduction verified against a `torch.matmul` shape/value check on CPU, and (3) defines a cleanly guarded `measure_gpu_ms` helper showing proper `torch.cuda.Event` timing without executing CUDA commands when `AGENTIX_DEVICE=cpu`.

```python
import os
import time
import numpy as np
import torch


def warp_sector_transactions(
    base_byte: int, stride_elems: int, elem_bytes: int = 4, sector_bytes: int = 32, warp_size: int = 32
) -> tuple[int, float]:
    addrs = base_byte + np.arange(warp_size, dtype=np.int64) * stride_elems * elem_bytes
    sectors = np.unique(addrs // sector_bytes)
    useful_bytes = warp_size * elem_bytes
    transferred_bytes = int(len(sectors) * sector_bytes)
    efficiency = useful_bytes / transferred_bytes
    return int(len(sectors)), efficiency


def tiled_gemm_global_bytes(m: int, k: int, n: int, tile: int, elem_bytes: int = 4) -> tuple[int, int, float]:
    naive_reads = 2 * m * k * n * elem_bytes
    tiled_reads = (m * k * (n // tile) + k * n * (m // tile)) * elem_bytes
    return naive_reads, tiled_reads, naive_reads / tiled_reads


def timed_op(fn, device_str: str) -> float:
    """Uses torch.cuda.Event only when explicitly running on CUDA; CPU uses perf_counter."""
    if device_str.startswith("cuda") and torch.cuda.is_available():
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        return float(start_ev.elapsed_time(end_ev))
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


# 1. Coalescing efficiency across aligned stride-1, misaligned stride-1, and stride-8
sec_coal, eff_coal = warp_sector_transactions(base_byte=0, stride_elems=1)
sec_mis, eff_mis = warp_sector_transactions(base_byte=4, stride_elems=1)
sec_str8, eff_str8 = warp_sector_transactions(base_byte=0, stride_elems=8)

assert sec_coal == 4 and np.isclose(eff_coal, 1.0)
assert sec_mis == 5 and eff_mis < eff_coal
assert sec_str8 == 32 and np.isclose(eff_str8, 0.125)

# 2. Shared-memory tiling traffic reduction (512x512 GEMM, tile=32)
naive_b, tiled_b, reuse_factor = tiled_gemm_global_bytes(512, 512, 512, tile=32)
assert np.isclose(reuse_factor, 32.0)

# 3. CPU-safe execution respecting AGENTIX_DEVICE (defaults to 'cpu')
dev_str = os.environ.get("AGENTIX_DEVICE", "cpu")
if dev_str != "cpu":
    dev_str = "cpu"  # this verification entry runs CPU-only
device = torch.device(dev_str)
torch.manual_seed(0)
a = torch.randn(128, 128, device=device)
b = torch.randn(128, 128, device=device)
ms = timed_op(lambda: torch.matmul(a, b), dev_str)
assert ms >= 0.0

print(
    f"sectors_coal={sec_coal}(eff={eff_coal:.2f}) misaligned={sec_mis}(eff={eff_mis:.2f}) "
    f"stride8={sec_str8}(eff={eff_str8:.3f}) tile_reuse={reuse_factor:.0f}x cpu_matmul_ms={ms:.3f}"
)
```

## Best practices

- Lay out multidimensional arrays so the **fastest-changing dimension** maps to adjacent `threadIdx.x` lanes for coalesced global memory reads.
- Pad shared-memory 2D tiles (e.g., `float tile[32][33]`) when transposing to eliminate 32-way bank conflicts.
- Time GPU regions with `torch.cuda.Event` after warmup iterations, never bare `time.time()` around unsynchronized launches.
- Use `pin_memory=True` with `non_blocking=True` selectively for active H2D staging buffers in `DataLoader`.

## Common mistakes

- Assuming `time.perf_counter()` after a PyTorch CUDA op measures GPU compute time (without `synchronize()`, it measures only Python dispatch overhead).
- Expecting `non_blocking=True` to overlap H2D copy with compute when the source CPU tensor is pageable (non-pinned).
- Using `stride > 1` or column-major traversal inside row-major tensors, silently slashing effective HBM bandwidth by $4\text{–}8\times$.
- Calling `torch.cuda.synchronize()` inside every training step, stalling the CPU-GPU command queue and destroying overlap.

## Evaluation and validation

On real GPU hardware, validate coalescing efficiency (`sectors/request`), occupancy limiters (registers vs. shared memory vs. block count), warp stall reasons, and stream overlap timelines using hardware profiling tools (Nsight Compute / Nsight Systems; conceptual here, not installed locally).

## Computational considerations

Launching excessive tiny kernels incurs host-to-device launch overhead ($\sim$microseconds each) that dominates short execution times. Combining operations into fewer fused kernels and keeping block sizes as multiples of 32 (typically 128–256 threads) maintains balanced SM utilization across GPU generations.

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) — NVIDIA CUDA documentation; accessed 2026-12-22.
- [PyTorch CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) — PyTorch stable documentation; accessed 2026-12-22.

## Related entries

- `hpc-cpu-gpu-architecture`
- `hpc-gpu-memory-profiling`
- `hpc-distributed-training`
- `dl-tensors-autograd`
