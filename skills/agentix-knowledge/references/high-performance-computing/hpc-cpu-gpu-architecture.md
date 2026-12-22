---
{
  "id": "hpc-cpu-gpu-architecture",
  "title": "CPU vs. GPU architecture, Roofline model, and parallel scaling laws",
  "domain": "high-performance-computing",
  "subdomain": "Computer Architecture and Performance Modeling",
  "tags": [
    "cpu-gpu-architecture",
    "roofline-model",
    "arithmetic-intensity",
    "simd-simt",
    "amdahls-law",
    "gustafsons-law"
  ],
  "aliases": [
    "Roofline performance model",
    "Amdahl and Gustafson scaling laws",
    "compute-bound vs memory-bound",
    "SIMD vs SIMT"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-linear-maps"
  ],
  "related_entries": [
    "hpc-cuda-execution-memory",
    "hpc-gpu-memory-profiling",
    "hpc-python-parallelism",
    "hpc-distributed-training",
    "opt-inference-compilation"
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
      "title": "Roofline: An Insightful Visual Performance Model for Multicore Architectures",
      "url": "https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html",
      "version": "UC Berkeley EECS-2008-134 (2008)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Attainable floating-point performance is bounded by the minimum of peak compute throughput and the product of arithmetic intensity and peak memory bandwidth.",
        "The ridge point separates memory-bound kernels from compute-bound kernels."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "CUDA C++ Programming Guide",
      "url": "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html",
      "version": "NVIDIA CUDA documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "GPUs dedicate substantially more die area to arithmetic units and SIMT execution pipelines while hiding memory latency through massive concurrent multithreading rather than deep single-thread caches."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1; pure analytical Roofline and scaling-law verification; no GPU execution."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable NumPy verifier passed Roofline ridge point classification and Amdahl/Gustafson law checks.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# CPU vs. GPU architecture, Roofline model, and parallel scaling laws

## Summary

CPUs are latency-optimized processors using deep cache hierarchies, branch predictors, and out-of-order execution to run irregular serial code quickly, whereas GPUs are throughput-optimized processors using massive SIMT execution and high-bandwidth memory to process regular data-parallel workloads. The Roofline model links kernel arithmetic intensity to hardware ceilings to classify workloads as memory-bound or compute-bound, while Amdahl's and Gustafson's laws quantify fixed-size versus scaled-size parallel speedup limits.

## Definition

| Architectural Dimension | Modern Server CPU | Modern Datacenter GPU |
| --- | --- | --- |
| Primary design goal | Low single-thread latency | High aggregate throughput |
| Die area bias | Large caches, control logic, branch prediction | Dense ALUs/tensor units, warp schedulers |
| Data-parallel model | **SIMD** (explicit vector registers, e.g., AVX-512) | **SIMT** (groups of threads executing in lockstep) |
| Latency hiding | Deep caches (L1/L2/L3) + speculative execution | Zero-cost switching among thousands of resident threads |
| Main memory | Lower-BW, huge-capacity DDR5 | Ultra-high-BW, smaller-capacity HBM |

### Cache hierarchy intuition

Moving data closer to execution units trades capacity for lower latency and higher bandwidth: **registers** ($\sim 1$ cycle) $\to$ **L1 / shared memory** ($\sim 4\text{–}30$ cycles, tens–hundreds of KB) $\to$ **L2 cache** ($\sim 15\text{–}200$ cycles, MBs) $\to$ **L3 (CPU) / DRAM or HBM** ($\sim 100\text{–}500+$ cycles, GBs–TBs).

## Mathematical foundations

### The Roofline model

For a kernel performing $W$ floating-point operations (FLOPs) while moving $Q$ bytes across the memory boundary of interest (typically DRAM/HBM), define its **arithmetic intensity** $I$ (in FLOP/byte):

$$I = \frac{W}{Q}.$$

Given hardware peak compute throughput $P_{\text{peak}}$ (FLOP/s) and sustainable peak memory bandwidth $B_{\text{mem}}$ (bytes/s), attainable performance $P$ (FLOP/s) satisfies the Roofline bound (Williams et al., 2008):

$$P \le \min\!\bigl(P_{\text{peak}},\; I \cdot B_{\text{mem}}\bigr).$$

The **ridge point** $I^*$ is the arithmetic intensity where the sloped bandwidth ceiling meets the flat compute ceiling:

$$I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}.$$

- If $I < I^*$, the kernel is **memory-bound**: optimizing FLOP count helps little; only reducing $Q$ (fusion, caching, quantization) or raising $B_{\text{mem}}$ improves speed.
- If $I \ge I^*$, the kernel is **compute-bound**: only higher compute throughput (tensor cores, lower precision, better ILP) improves speed.

### Parallel scaling laws

Let $p \in [0, 1]$ be the parallelizable fraction of work, $1 - p$ the strictly serial fraction, and $s \ge 1$ the number of processors/speedup factor on the parallel region.

- **Amdahl's law (strong scaling — fixed total problem size)**:

$$S_{\text{Amdahl}}(s, p) = \frac{1}{(1 - p) + \dfrac{p}{s}}, \qquad \lim_{s \to \infty} S_{\text{Amdahl}}(s, p) = \frac{1}{1 - p}.$$

- **Gustafson's law (weak scaling — problem size grows with $s$ so parallel work per core stays constant)**:

$$S_{\text{Gustafson}}(s, p) = (1 - p) + s\,p = s - (1 - p)(s - 1).$$

Here $p$ in Gustafson's law denotes the parallel fraction of the **parallel execution time** on $s$ processors (not the serial runtime).

## Mechanism

- **SIMD vs. SIMT**: in CPU SIMD, a single instruction operates explicitly on a packed vector lane (e.g., 8 FP32 elements in 256-bit AVX2), with software managing masks and loop tails. In GPU SIMT, programmers write scalar thread code and hardware schedules warps (e.g., 32 threads) issuing the same instruction across lanes with per-thread registers and divergence masks.
- **Kernel classification examples** (in FP32, 4 bytes/element):
  - Vector addition $z_i = x_i + y_i$: 1 FLOP, 12 bytes (2 reads + 1 write) $\implies I = 1/12 \approx 0.083\text{ FLOP/byte}$ (severely memory-bound).
  - Matrix-vector multiply (GEMV, $N \times N$): $\approx 2N^2$ FLOPs, $\approx 4N^2$ bytes $\implies I \approx 0.5\text{ FLOP/byte}$ (memory-bound on virtually all modern GPUs).
  - Large square GEMM ($N \times N$): $2N^3$ FLOPs, $12N^2$ bytes (ideal reuse) $\implies I \approx N / 6\text{ FLOP/byte}$ (compute-bound for large $N$).

## When to use

- Before optimizing any ML kernel or pipeline, compute its arithmetic intensity and compare against the target device's ridge point so engineering effort attacks the true bottleneck.
- Use Amdahl's law to evaluate fixed-latency/fixed-batch speedups and Gustafson's law to evaluate larger-batch or larger-dataset throughput scaling.

## When not to use

- First-order Roofline bounds ignore launch latency, synchronization barriers, cache-line waste, and irregular pointer chasing; small kernels are often **launch-overhead-bound** rather than strictly compute- or bandwidth-bound.
- Do not mix peak theoretical specs with measured achievable bandwidth/FLOPs without labeling both—using sustainable benchmarks (e.g., STREAM-like memory copy) gives more realistic ceilings.

## Implementation

The deterministic NumPy verifier computes Roofline ridge points for representative CPU and GPU hardware profiles, classifies classic ML kernels (elementwise add, GEMV, tiled GEMM), and confirms Amdahl's ceiling versus Gustafson's weak-scaling speedup curves.

```python
import numpy as np


def roofline_perf(intensity: np.ndarray | float, peak_gflops: float, bw_gbs: float):
    return np.minimum(peak_gflops, intensity * bw_gbs)


def amdahl(s: np.ndarray, p: float) -> np.ndarray:
    return 1.0 / ((1.0 - p) + p / s)


def gustafson(s: np.ndarray, p: float) -> np.ndarray:
    return (1.0 - p) + s * p


# Illustrative FP32 hardware specs (approximate orders of magnitude, not vendor benchmarks)
devices = {
    "server_cpu": {"peak_gflops": 2000.0, "bw_gbs": 200.0},      # ridge = 10 FLOP/B
    "datacenter_gpu": {"peak_gflops": 60000.0, "bw_gbs": 2000.0},  # ridge = 30 FLOP/B
}

# Classic kernels in FP32 (4 bytes/elem)
n = 1024
kernels = {
    "vec_add": (1.0, 12.0),                                 # I = 0.083
    "gemv_1k": (2.0 * n * n, 4.0 * (n * n + 2 * n)),       # I ~ 0.50
    "gemm_1k": (2.0 * n**3, 12.0 * n * n),                 # I ~ 170.7
}

ridge_cpu = devices["server_cpu"]["peak_gflops"] / devices["server_cpu"]["bw_gbs"]
ridge_gpu = devices["datacenter_gpu"]["peak_gflops"] / devices["datacenter_gpu"]["bw_gbs"]
assert np.isclose(ridge_cpu, 10.0) and np.isclose(ridge_gpu, 30.0)

labels = {}
for k_name, (flops, bytes_moved) in kernels.items():
    intensity = flops / bytes_moved
    gpu_p = float(roofline_perf(intensity, **devices["datacenter_gpu"]))
    bound = "compute" if intensity >= ridge_gpu else "memory"
    labels[k_name] = (intensity, gpu_p, bound)

assert labels["vec_add"][2] == "memory"
assert labels["gemv_1k"][2] == "memory"
assert labels["gemm_1k"][2] == "compute"
assert np.isclose(labels["gemm_1k"][1], devices["datacenter_gpu"]["peak_gflops"])

# Parallel scaling laws for p = 0.95 (5% serial fraction)
cores = np.array([1, 4, 16, 64, 1024], dtype=np.float64)
p = 0.95
s_amdahl = amdahl(cores, p)
s_gustafson = gustafson(cores, p)

assert s_amdahl[-1] < 1.0 / (1.0 - p)  # strictly below 20x ceiling
assert np.isclose(1.0 / (1.0 - p), 20.0)
assert np.all(s_gustafson >= s_amdahl)  # equal at s=1, strictly higher for s>1

print(
    f"ridge_cpu={ridge_cpu:.1f} ridge_gpu={ridge_gpu:.1f} FLOP/B | "
    f"vec_add={labels['vec_add'][0]:.2f}({labels['vec_add'][2]}) "
    f"gemv={labels['gemv_1k'][0]:.2f}({labels['gemv_1k'][2]}) "
    f"gemm={labels['gemm_1k'][0]:.1f}({labels['gemm_1k'][2]}) | "
    f"s=64 amdahl={s_amdahl[3]:.2f}x gustafson={s_gustafson[3]:.2f}x"
)
```

## Best practices

- Plot measured kernels on a log-log Roofline chart using **achieved** DRAM/HBM traffic from hardware counters alongside the ideal algorithmic minimum traffic—the gap reveals cache misses and uncoalesced reads.
- Fuse consecutive memory-bound operators (e.g., LayerNorm + Bias + GELU) to raise arithmetic intensity closer to the ridge point.
- Measure the serial fraction empirically when scaling training or ETL pipelines; even a 2% serial bottleneck caps strong scaling at $50\times$.

## Common mistakes

- Comparing raw peak TFLOPs of two GPUs for memory-bound LLM decoding without checking HBM bandwidth and ridge point.
- Mixing FP16/BF16 Tensor Core peak TFLOPs with FP32 bandwidth assumptions (the ridge point shifts sharply upward when tensor cores accelerate $P_{\text{peak}}$ without increasing $B_{\text{mem}}$).
- Applying Amdahl's fixed-size speedup formula to weak-scaling clusters where batch size increases proportionally with GPU count.

## Evaluation and validation

Validate analytical Roofline estimates against microbenchmarks (e.g., vector copy for sustainable bandwidth, large dense GEMM for sustainable compute) on the exact target machine, checking whether observed kernel throughput approaches the predicted ceiling within typical hardware efficiency (often 60–90% for well-tuned kernels).

## Computational considerations

High-precision Roofline analysis requires tracking traffic at each level of the memory hierarchy (hierarchical Roofline: L1, L2, HBM), because kernels exceeding HBM's ridge point can still be bounded by L1/shared-memory bandwidth or register pressure.

## References

- [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) — UC Berkeley EECS-2008-134 (2008); accessed 2026-12-22.
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) — NVIDIA CUDA documentation; accessed 2026-12-22.

## Related entries

- `hpc-cuda-execution-memory`
- `hpc-gpu-memory-profiling`
- `hpc-python-parallelism`
- `hpc-distributed-training`
- `opt-inference-compilation`
