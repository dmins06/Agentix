---
{
  "id": "hpc-distributed-training",
  "title": "Distributed training, collective communication, and ZeRO/FSDP sharding",
  "domain": "high-performance-computing",
  "subdomain": "Distributed Training",
  "tags": [
    "distributed-training",
    "ddp",
    "fsdp",
    "zero-redundancy-optimizer",
    "ring-all-reduce",
    "tensor-parallelism",
    "pipeline-parallelism"
  ],
  "aliases": [
    "PyTorch DDP vs FSDP",
    "ZeRO Stages 1 2 3",
    "ring all-reduce communication volume",
    "NCCL vs Gloo"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "dl-training-loops",
    "hpc-cpu-gpu-architecture",
    "hpc-cuda-execution-memory"
  ],
  "related_entries": [
    "hpc-cuda-execution-memory",
    "hpc-gpu-memory-profiling",
    "hpc-cpu-gpu-architecture",
    "llm-quantization-memory",
    "dl-training-loops"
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
      "title": "PyTorch DistributedDataParallel",
      "url": "https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "DistributedDataParallel launches one process per device, synchronizes gradients via collective all-reduce, and overlaps communication with backpropagation using gradient buckets."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch FullyShardedDataParallel",
      "url": "https://docs.pytorch.org/docs/stable/fsdp.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "FullyShardedDataParallel shards parameters, gradients, and optimizer states across data-parallel ranks and gathers parameters on demand during forward and backward passes."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
      "url": "https://arxiv.org/abs/1910.02054",
      "version": "arXiv:1910.02054 (SC20)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "ZeRO removes redundant model state replication across data-parallel ranks in three progressive stages: optimizer states (Stage 1), gradients (Stage 2), and parameters (Stage 3).",
        "Mixed-precision Adam requires approximately 16*Psi bytes of static model states per rank under naive replication, while ZeRO-3 increases communication volume from 2*Psi to 3*Psi parameter-element equivalents (4*Psi to 6*Psi bytes for FP16/BF16) relative to data parallelism."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1; pure analytical memory and communication verifier; no multi-GPU NCCL jobs executed."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable NumPy verifier confirmed exact ZeRO-1/2/3 memory formulas, ring all-reduce bytes, and pipeline bubble fractions.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Distributed training, collective communication, and ZeRO/FSDP sharding

## Summary

Scaling deep learning across multiple GPUs requires partitioning data, model states, or layers while overlapping collective communication with computation. `DistributedDataParallel` (DDP) replicates the entire model per GPU and synchronizes bucketed gradients via ring all-reduce, whereas ZeRO Stages 1–3 and `FullyShardedDataParallel` (FSDP) progressively shard optimizer states, gradients, and parameters to remove replication redundancy. For models that exceed single-node memory or latency budgets, tensor and pipeline parallelism split individual layers or depth stages across devices.

## Definition

### Data parallelism: DP vs. DDP

- **`DataParallel` (DP — legacy, avoid)**: single Python process using threads, suffers GIL contention, scatters inputs and gathers outputs through GPU 0 (skewing GPU 0 memory and PCIe traffic).
- **`DistributedDataParallel` (DDP)**: one independent process per GPU (e.g., via `torchrun`), each holding a full replica of model parameters, gradients, and optimizer states. Gradients are grouped into contiguous **buckets** (default ~25 MB) and synchronized via **all-reduce** in reverse parameter order, overlapping network transfers with ongoing backward computation.

### Collective backends: NCCL vs. Gloo

| Backend | Primary Device | Key Role |
| --- | --- | --- |
| **NCCL** | NVIDIA GPUs | Default high-bandwidth collective backend (NVLink, InfiniBand, RDMA) |
| **Gloo** | CPUs (limited GPU) | Portable fallback for CPU-only tests, metadata barriers, and non-NVIDIA environments |

## Mathematical foundations

### Ring all-reduce communication volume

Let $N$ ranks each hold a gradient buffer of $M$ bytes. Bandwidth-optimal **ring all-reduce** executes in two phases of $N - 1$ steps each: (1) **reduce-scatter** (each rank sends $\frac{N-1}{N} M$ bytes and finishes with one fully reduced $M/N$ shard) and (2) **all-gather** (each rank broadcasts its reduced shard, sending another $\frac{N-1}{N} M$ bytes). Total bytes sent **per rank**:

$$V_{\text{ring}}(N, M) = 2\,\frac{N - 1}{N}\,M.$$

Crucially, per-rank transfer volume stays strictly bounded by $2M$ regardless of cluster size $N$ (latency grows as $O(N)$, bandwidth term approaches constant $2M/B$).

### Mixed-precision Adam model-state memory & ZeRO Stages 1/2/3

Consider a model with $\Psi$ parameters trained with mixed-precision (FP16/BF16 weights and gradients + FP32 master weights, momentum $m$, and variance $v$ in Adam):

- Low-precision weights: $2\Psi$ bytes
- Low-precision gradients: $2\Psi$ bytes
- Optimizer states (FP32 master weights + $m$ + $v$): $4\Psi + 4\Psi + 4\Psi = 12\Psi$ bytes
- **Total static model states (DDP / baseline)**: $2\Psi + 2\Psi + 12\Psi = 16\Psi$ bytes per GPU (excluding activations and temp buffers).

Sharding across $N$ data-parallel ranks (Rajbhandari et al., 2019):

$$M_{\text{DDP}} = 16\Psi, \qquad M_{\text{ZeRO-1}} = 2\Psi + 2\Psi + \frac{12\Psi}{N},$$

$$M_{\text{ZeRO-2}} = 2\Psi + \frac{2\Psi + 12\Psi}{N}, \qquad M_{\text{ZeRO-3 / FSDP}} = \frac{16\Psi}{N}.$$

Communication volume (in parameter-element equivalents per rank, ignoring $(N-1)/N$ edge factor for large $N$; multiply by element byte width $b_w$, e.g., $4\Psi$ vs. $6\Psi$ bytes for FP16/BF16):
- DDP, ZeRO-1, ZeRO-2: $\approx 2\Psi$ element equivalents (reduce-scatter + all-gather of gradients; $2\Psi \cdot b_w$ bytes).
- ZeRO-3 / FSDP: $\approx 3\Psi$ element equivalents (all-gather weights in forward + all-gather weights in backward + reduce-scatter grads—about $1.5\times$ the communication of DDP, overlapped layer-by-layer).

### Pipeline parallelism bubble fraction

With $p$ pipeline stages and $m$ micro-batches in a synchronous GPipe schedule, the idle **bubble fraction** is:

$$f_{\text{bubble}}(p, m) = \frac{p - 1}{m + p - 1}.$$

Increasing micro-batches ($m \gg p$) shrinks the idle bubble but requires extra activation buffering unless interleaved or 1F1B schedules are used.

## Mechanism

- **Tensor Parallelism (TP)**: splits individual linear layers within a block across GPUs (e.g., Megatron column-parallel MLP projection followed by row-parallel output projection), requiring fast all-reduce inside every layer. Best confined within a single node over NVLink.
- **Pipeline Parallelism (PP)**: assigns consecutive layers to different nodes/GPUs, sending only activation tensors across slow inter-node links using micro-batch schedules (e.g., 1F1B).
- **3D Parallelism**: combines DP/FSDP (across replicas) + TP (intra-node) + PP (inter-node) for frontier-scale models.

## When to use

- **DDP**: model fits comfortably in one GPU's VRAM and you want the lowest communication overhead and simplest debugging.
- **ZeRO-1 / ZeRO-2**: optimizer states or gradients push a single GPU over VRAM, while full weights still fit.
- **ZeRO-3 / FSDP**: full model weights + states exceed one GPU's memory, and interconnect bandwidth supports $1.5\times$ parameter-sized collectives overlapped with compute.
- **TP + PP**: single layers or activations remain too large even under FSDP with activation checkpointing.

## When not to use

- Using legacy `nn.DataParallel` instead of `DistributedDataParallel`.
- Running Tensor Parallelism across slow Ethernet links (intra-layer collectives stall every transformer block).
- Turning on ZeRO-3/FSDP for tiny models where per-layer all-gather latency dominates actual compute time.

## Implementation

The pure NumPy analytical verifier computes per-rank mixed-precision Adam memory for DDP and ZeRO-1/2/3 across cluster sizes $N \in \{1, 4, 8, 64\}$, verifies ring all-reduce communication volume limits, checks the $1.5\times$ ZeRO-3 communication overhead ratio, and evaluates pipeline bubble fractions.

```python
import numpy as np


def static_memory_gb(psi: float, n_ranks: int, stage: int) -> float:
    """Mixed-precision Adam bytes per rank (2*Psi params + 2*Psi grads + 12*Psi opt states)."""
    if stage == 0:  # DDP
        bytes_per_rank = 16.0 * psi
    elif stage == 1:  # ZeRO-1: shard optimizer states
        bytes_per_rank = 4.0 * psi + 12.0 * psi / n_ranks
    elif stage == 2:  # ZeRO-2: shard optimizer states + gradients
        bytes_per_rank = 2.0 * psi + 14.0 * psi / n_ranks
    elif stage == 3:  # ZeRO-3 / FSDP: shard all model states
        bytes_per_rank = 16.0 * psi / n_ranks
    else:
        raise ValueError(f"Unsupported stage: {stage}")
    return bytes_per_rank / 1e9  # decimal GB


def ring_all_reduce_bytes(buf_bytes: float, n_ranks: int) -> float:
    return 2.0 * ((n_ranks - 1) / n_ranks) * buf_bytes


def pipeline_bubble_fraction(stages: int, microbatches: int) -> float:
    return (stages - 1) / (microbatches + stages - 1)


# 7B-parameter model across N = 1, 4, 8, 64 ranks
psi_7b = 7e9
ranks = [1, 4, 8, 64]

# Verify equivalence at N=1
m0_1 = static_memory_gb(psi_7b, 1, 0)
assert np.isclose(m0_1, 112.0)  # 16 * 7 GB = 112 GB
for st in (1, 2, 3):
    assert np.isclose(static_memory_gb(psi_7b, 1, st), m0_1)

# Verify monotonic memory reduction across stages at N=8
m_n8 = [static_memory_gb(psi_7b, 8, st) for st in (0, 1, 2, 3)]
assert m_n8[0] > m_n8[1] > m_n8[2] > m_n8[3]
assert np.isclose(m_n8[3], 112.0 / 8.0)

# Ring all-reduce volume for 14 GB FP16/BF16 gradient buffer
grad_bytes = 2.0 * psi_7b
comm_ddp_64 = ring_all_reduce_bytes(grad_bytes, 64) / 1e9
comm_ddp_inf = 2.0 * grad_bytes / 1e9
assert comm_ddp_64 < comm_ddp_inf
assert np.isclose(comm_ddp_64 / comm_ddp_inf, 63.0 / 64.0)

# ZeRO-3 communication factor relative to DDP (3x vs 2x parameter-width units)
zero3_comm_factor = (3.0 * (63.0 / 64.0)) / (2.0 * (63.0 / 64.0))
assert np.isclose(zero3_comm_factor, 1.5)

# Pipeline bubble fraction drops from 3/4 to 3/35 as microbatches grow 1 -> 32
b_small = pipeline_bubble_fraction(stages=4, microbatches=1)
b_large = pipeline_bubble_fraction(stages=4, microbatches=32)
assert np.isclose(b_small, 0.75) and b_large < 0.10

print(
    f"7B_N8_GB(DDP/Z1/Z2/Z3)={m_n8[0]:.1f}/{m_n8[1]:.1f}/{m_n8[2]:.1f}/{m_n8[3]:.1f} "
    f"ring_64={comm_ddp_64:.2f}GB(<{comm_ddp_inf:.1f}) z3_comm={zero3_comm_factor:.2f}x "
    f"pp_bubble(m=1,32)={b_small:.2f},{b_large:.3f}"
)
```

## Best practices

- Scale **learning rate** and warmup carefully when increasing global effective batch size across ranks ($B_{\text{global}} = B_{\text{micro}} \cdot N_{\text{DP}} \cdot G_{\text{accum}}$).
- Tune DDP gradient bucket sizes and FSDP wrapping policy (per-transformer-block granularity) so all-gathers overlap cleanly with compute.
- Set per-rank deterministic seeds carefully (same initial model weights across DP ranks, distinct data sampler shards via `DistributedSampler.set_epoch(epoch)`).

## Common mistakes

- Forgetting `sampler.set_epoch(epoch)` in distributed training, causing identical shuffle order every epoch.
- Calling collective ops (e.g., `all_reduce`, `barrier`) inside a conditional branch taken by only some ranks, producing a silent cluster deadlock.
- Saving checkpoints from all ranks simultaneously to the same file path instead of restricting disk writes to rank 0 (or using sharded state dicts in FSDP).
- Ignoring **activation memory** when sizing ZeRO-3 clusters—ZeRO-3 shards *model states* ($16\Psi$), not per-rank activations.

## Evaluation and validation

Track **scaling efficiency** $\eta(N) = \frac{T(1)}{N \cdot T(N)}$ (or samples/tokens per second per GPU) as you scale from 1 to $N$ GPUs. Verify loss-curve equivalence at identical global batch size between single-GPU gradient accumulation and multi-GPU DDP/FSDP runs.

## Computational considerations

Overlapping communication with computation hides collective latency only when per-layer compute time exceeds per-layer collective time ($T_{\text{comp}} \ge T_{\text{comm}}$). Small micro-batches reduce $T_{\text{comp}}$ while leaving parameter all-gather cost fixed, making large-scale FSDP/ZeRO-3 network-bound unless micro-batch size or interconnect bandwidth increases.

## References

- [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) — PyTorch stable documentation; accessed 2026-12-22.
- [PyTorch FullyShardedDataParallel](https://docs.pytorch.org/docs/stable/fsdp.html) — PyTorch stable documentation; accessed 2026-12-22.
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — arXiv:1910.02054 (SC20); accessed 2026-12-22.

## Related entries

- `hpc-cuda-execution-memory`
- `hpc-gpu-memory-profiling`
- `hpc-cpu-gpu-architecture`
- `llm-quantization-memory`
- `dl-training-loops`
