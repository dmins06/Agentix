---
{
  "id": "hpc-python-parallelism",
  "title": "Python parallelism, GIL trade-offs, vectorization, and memory layout",
  "domain": "high-performance-computing",
  "subdomain": "Python Parallelism and Memory Locality",
  "tags": [
    "python-gil",
    "multiprocessing",
    "vectorization",
    "numpy-strides",
    "cache-locality",
    "concurrency"
  ],
  "aliases": [
    "Python GIL vs multiprocessing",
    "NumPy C vs Fortran layout",
    "threading vs asyncio vs multiprocessing",
    "Python numerical vectorization"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "hpc-cpu-gpu-architecture"
  ],
  "related_entries": [
    "hpc-cpu-gpu-architecture",
    "hpc-distributed-training",
    "bd-foundations-hadoop"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Python multiprocessing documentation",
      "url": "https://docs.python.org/3/library/multiprocessing.html",
      "version": "Python 3.13 standard library documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "multiprocessing sidesteps the Global Interpreter Lock by spawning separate Python worker processes with independent memory spaces and IPC channels.",
        "Process start methods (spawn, fork, forkserver) carry distinct startup overhead and safety trade-offs when combined with multithreaded libraries."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1; Numba and Cython are NOT installed locally and are discussed conceptually only."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URL verified HTTP 200. Executable CPU benchmark passed numerical equivalence and demonstrated NumPy vectorization and contiguous cache-locality speedups.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Python parallelism, GIL trade-offs, vectorization, and memory layout

## Summary

Standard CPython enforces a Global Interpreter Lock (GIL) that serializes Python bytecode execution across threads in one process, making `threading` and `asyncio` effective for I/O-bound concurrency while `multiprocessing` or native extensions serve CPU-bound parallelism. For numerical workloads, the largest gains usually come before multi-processing: vectorizing loops into contiguous C/BLAS calls via NumPy and aligning traversal order with row-major (C) or column-major (Fortran) memory strides to preserve CPU cache locality.

## Definition

### Concurrency models in Python

| Mechanism | Execution Unit | Best Workload | Memory Model | Primary Overhead |
| --- | --- | --- | --- | --- |
| `asyncio` | Single-threaded event loop | High-concurrency network I/O | Shared (no locks needed) | Cooperative yield discipline (blocking calls stall loop) |
| `threading` | OS threads in 1 process | Blocking I/O & native C/BLAS libs that release the GIL | Shared (requires locks) | GIL contention on pure Python bytecode |
| `multiprocessing` | Separate OS processes | CPU-bound Python work (e.g., parsing, preprocessing) | Isolated (copy/IPC) | Process spawn time, pickling, memory duplication |

Note: Python 3.13 introduced an optional experimental free-threaded build (`--disable-gil`), distinct from the standard GIL-enabled CPython 3.13.15 build used in this environment. Do not assume GIL-free multithreading unless explicitly running a free-threaded build and thread-safe extensions.

### Contiguous memory layout (C-order vs. Fortran-order)

For a 2D array $A \in \mathbb{R}^{M \times N}$ with element size $b$ bytes, memory address of entry $A[i, j]$ is determined by **strides** $(s_0, s_1)$:

$$\text{addr}(A[i, j]) = \text{base} + i \cdot s_0 + j \cdot s_1.$$

- **C-order (row-major, NumPy default)**: $s_0 = N b$, $s_1 = b$. Elements along a row (`axis=1`) sit consecutively in memory.
- **Fortran-order (column-major)**: $s_0 = b$, $s_1 = M b$. Elements along a column (`axis=0`) sit consecutively in memory.

## Mathematical foundations

### Spatial cache locality and cache-line efficiency

CPUs fetch memory in fixed cache lines (typically $L = 64$ bytes, holding 8 `float64` values). Reading elements sequentially with stride $b$ uses all 8 values per cache-line fetch ($100\%$ efficiency). Reading with stride $\ge L$ fetches an entire 64-byte cache line only to consume a single 8-byte element ($12.5\%$ efficiency), inflating DRAM traffic by up to $8\times$ even though the FLOP count is identical.

## Mechanism

- **Vectorization**: replaces interpreted Python `for` loops (per-element type dispatch, reference counting, boxing/unboxing) with tight compiled C/SIMD loops over homogeneous typed buffers in NumPy.
- **Native acceleration beyond NumPy (conceptual — NOT installed locally)**:
  - **Numba**: JIT-compiles annotated numeric Python functions to machine code via LLVM—useful when algorithms cannot be expressed cleanly as vectorized array ops.
  - **Cython**: ahead-of-time compiles statically typed Python-like code into C extension modules with zero Python overhead in inner loops.
- **Process start methods in `multiprocessing`**:
  - `fork` (Unix legacy default) duplicates the parent address space quickly but is unsafe after threads, OpenMP pools, or CUDA contexts have started.
  - `spawn` (default on macOS/Windows and safest with PyTorch/CUDA/multithreaded BLAS) starts a fresh interpreter—higher startup cost, clean state.
  - `forkserver` forks from a clean single-threaded template process.

## When to use

- Start with **vectorization** (NumPy/PyTorch) and contiguous memory layout before reaching for parallel workers.
- Use `asyncio` for thousands of concurrent HTTP/DB sockets; `threading` for simpler blocking I/O or libraries that release the GIL.
- Use `multiprocessing` (with `spawn`/`forkserver` in ML stacks) when CPU-bound pure-Python work truly cannot be vectorized.

## When not to use

- Spawning `multiprocessing` workers for tiny tasks where pickle/IPC serialization time exceeds the computation itself.
- Creating dozens of processes when each worker internally launches all-core OpenMP/BLAS threads—classic **thread oversubscription** (`OMP_NUM_THREADS=1` per worker prevents thrashing).
- Assuming `threading` speeds up pure-Python numeric loops on standard GIL-enabled CPython.

## Implementation

The deterministic CPU benchmark demonstrates (1) vectorized NumPy arithmetic versus a pure Python loop on identical `float64` arrays, and (2) contiguous row-major (`C`) summation versus strided column-major access on a C-ordered matrix (contrasted with Fortran-ordered storage), verifying exact numerical agreement.

```python
import time
import numpy as np

rng = np.random.default_rng(11)


def best_of(fn, reps: int = 5) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3  # ms


# 1. Pure Python loop vs NumPy vectorized saxpy + sum
n = 200_000
a_np = rng.standard_normal(n)
b_np = rng.standard_normal(n)
a_py = a_np.tolist()
b_py = b_np.tolist()
alpha = 2.5

ref_py = [0.0]
ref_np = [0.0]


def run_py():
    acc = 0.0
    for x, y in zip(a_py, b_py):
        acc += alpha * x + y
    ref_py[0] = acc


def run_np():
    ref_np[0] = float(np.sum(alpha * a_np + b_np))


ms_py = best_of(run_py, reps=3)
ms_np = best_of(run_np, reps=5)
assert np.isclose(ref_py[0], ref_np[0], rtol=1e-9, atol=1e-9)
assert ms_np < ms_py

# 2. C-order vs Fortran-order cache locality on row-by-row vs col-by-col access
rows, cols = 1024, 1024
mat_c = np.ascontiguousarray(rng.standard_normal((rows, cols)))
mat_f = np.asfortranarray(mat_c)
assert mat_c.flags["C_CONTIGUOUS"] and not mat_c.flags["F_CONTIGUOUS"]
assert mat_f.flags["F_CONTIGUOUS"] and not mat_f.flags["C_CONTIGUOUS"]
assert mat_c.strides == (cols * 8, 8)
assert mat_f.strides == (8, rows * 8)

out_c = [0.0]
out_f = [0.0]


def sum_by_col_on_c():
    acc = 0.0
    for j in range(0, cols, 2):
        acc += float(mat_c[:, j].sum())
    out_c[0] = acc


def sum_by_col_on_f():
    acc = 0.0
    for j in range(0, cols, 2):
        acc += float(mat_f[:, j].sum())
    out_f[0] = acc


ms_col_c = best_of(sum_by_col_on_c, reps=5)
ms_col_f = best_of(sum_by_col_on_f, reps=5)
assert np.isclose(out_c[0], out_f[0], rtol=1e-9, atol=1e-9)

print(
    f"py_loop={ms_py:.2f}ms numpy={ms_np:.3f}ms vec_speedup={ms_py/ms_np:.1f}x | "
    f"col_sum_C_order={ms_col_c:.3f}ms col_sum_F_order={ms_col_f:.3f}ms "
    f"locality_ratio={ms_col_c/ms_col_f:.2f}x"
)
```

## Best practices

- Vectorize inner loops first, avoid creating huge temporary arrays in chained expressions when memory-bound, and keep inner loop traversal aligned with stride `itemsize`.
- Guard `multiprocessing` entry points with `if __name__ == "__main__":` and avoid sharing open sockets, DB handles, or CUDA contexts across `fork`.
- Pin `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` inside multiprocessing workers to prevent BLAS thread oversubscription.
- Pass large read-only arrays via `multiprocessing.shared_memory` or memory-mapped files (`np.memmap`) instead of pickling copies per task.

## Common mistakes

- Using `threading` for pure-Python CPU loops on standard CPython and expecting linear core scaling.
- Iterating `mat[:, j]` on a large C-contiguous matrix inside a hot loop (strided cache misses) or calling `mat.T` assuming it copies into contiguous order (`.T` only swaps strides!).
- Ignoring `spawn` pickling overhead by sending one row at a time over `Pool.map` instead of chunked batches.

## Evaluation and validation

Always assert numerical equivalence between loop and vectorized implementations using `np.isclose` / `np.allclose`, benchmark with warmup and `time.perf_counter()` (taking best or median of multiple repetitions), and profile CPU utilization plus RSS memory when scaling worker counts.

## Computational considerations

NumPy's expression `a + b * c` allocates temporary buffers for each intermediate operation. For very large arrays exceeding L3 cache, in-place operations (`np.multiply(..., out=...)`) reduce peak RAM and DRAM bandwidth pressure. Multiprocessing worker pools scale RAM linearly with the number of workers when large data structures are copied rather than shared.

## References

- [Python multiprocessing documentation](https://docs.python.org/3/library/multiprocessing.html) — Python 3.13 standard library documentation; accessed 2026-12-22.

## Related entries

- `hpc-cpu-gpu-architecture`
- `hpc-distributed-training`
- `bd-foundations-hadoop`
