---
{
  "id": "opt-edge-ai-deployment",
  "title": "Edge AI deployment constraints and sizing",
  "domain": "model-optimization",
  "subdomain": "Edge AI Deployment",
  "tags": [
    "edge-ai",
    "latency-budget",
    "memory-footprint",
    "power-envelope",
    "depthwise-separable",
    "quantized-deployment"
  ],
  "aliases": [
    "on-device ML deployment",
    "edge inference budgeting",
    "embedded AI sizing",
    "offline model deployment"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "opt-quantization-calibration",
    "opt-inference-compilation"
  ],
  "related_entries": [
    "opt-compression-pruning",
    "opt-quantization-calibration",
    "opt-knowledge-distillation",
    "opt-inference-compilation",
    "edge-computing-federated-iot",
    "mlops-model-serving"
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
      "title": "ONNX Introduction",
      "url": "https://onnx.ai/onnx/intro/",
      "version": "ONNX official documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Portable graph intermediate representations enable deploying models trained in high-level frameworks across heterogeneous edge runtimes."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "ONNX Runtime Documentation",
      "url": "https://onnxruntime.ai/docs/",
      "version": "ONNX Runtime official documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Edge and mobile runtimes rely on execution providers and graph/quantization optimizations to satisfy constrained memory and latency budgets."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch Quantization Documentation",
      "url": "https://docs.pytorch.org/docs/stable/quantization.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Lower-precision quantized representations reduce weight/activation storage and memory traffic relative to FP32."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1; pure analytical sizing and latency simulation; no external runtime dependencies."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable NumPy sizing and latency budget simulator passed feasibility and depthwise-separable MAC reduction assertions.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Edge AI deployment constraints and sizing

## Summary

Edge AI deployment executes machine learning models directly on resource-constrained devices—microcontrollers, mobile phones, cameras, robots, and gateways—where hard ceilings on RAM, storage, latency, thermal power, and connectivity dictate architecture and optimization choices. Feasible edge systems pair lightweight backbones (such as depthwise separable convolutions) with quantization, pruning, distillation, and portable runtimes verified against end-to-end latency and energy budgets.

## Definition

Unlike cloud inference (horizontal scaling, abundant AC power, network hops), **edge inference** operates under five coupled constraints:

1. **Latency ($t_{\text{SLA}}$)**: strict per-frame or per-utterance deadline (e.g., $\le 33.3\text{ ms}$ for 30 FPS video, $\le 10\text{ ms}$ for control loops).
2. **Memory ($M_{\text{RAM}}, M_{\text{flash}}$)**: static weights plus runtime workspace and peak activation arena must fit completely inside physical DRAM/SRAM without swapping.
3. **Power and thermals ($P_{\max}, E_{\text{inf}}$)**: battery capacity and passive cooling cap sustained watts; thermal throttling degrades latency under continuous load.
4. **Offline autonomy**: models must function reliably without cloud connectivity, keeping raw sensor data local for privacy and resilience.
5. **Portability**: heterogeneous ISAs (ARM, RISC-V, x86, DSP/NPU) require portable IRs (e.g., ONNX/vendor compilers) with verified operator coverage.

## Mathematical foundations

### Memory sizing

For a model with $N_{\text{param}}$ parameters stored at $b_w$ bytes per parameter, quantization metadata overhead $M_{\text{meta}}$ (per-channel scales/zero-points), peak activation arena $M_{\text{act}}$ (bytes at activation width $b_a$), and runtime framework overhead $M_{\text{rt}}$:

$$M_{\text{flash}} \ge N_{\text{param}}\,b_w + M_{\text{meta}}, \qquad M_{\text{RAM}} \ge M_{\text{weights\_resident}} + M_{\text{act}} + M_{\text{rt}}.$$

On microcontrollers executing directly from flash (XIP), weights may skip DRAM residency; on typical Linux/mobile SoCs, resident weights and activation arenas share DRAM.

### First-order latency and energy budget

Let $W$ be total model FLOPs, $P_{\text{eff}}$ the sustained effective device throughput (FLOP/s, accounting for utilization $\eta \in (0, 1]$), $Q$ the total memory traffic (bytes read + written), and $B_{\text{mem}}$ the sustained memory bandwidth (bytes/s). A lower-bound end-to-end latency estimate combines preprocessing $t_{\text{pre}}$, compute/memory execution, and postprocessing $t_{\text{post}}$:

$$t_{\text{total}} \approx t_{\text{pre}} + \max\!\left(\frac{W}{P_{\text{eff}}},\; \frac{Q}{B_{\text{mem}}}\right) + t_{\text{post}}, \qquad E_{\text{inf}} = P_{\text{sustained}} \cdot t_{\text{exec}}.$$

### Depthwise separable convolution efficiency

Replacing a standard $K \times K$ convolution ($C_{\text{in}} \to C_{\text{out}}$) with a depthwise $K \times K$ spatial filter plus a $1 \times 1$ pointwise projection reduces MACs by:

$$\frac{\text{MACs}_{\text{DSConv}}}{\text{MACs}_{\text{StdConv}}} = \frac{H_{\text{out}} W_{\text{out}} C_{\text{in}} K^2 + H_{\text{out}} W_{\text{out}} C_{\text{in}} C_{\text{out}}}{H_{\text{out}} W_{\text{out}} C_{\text{in}} C_{\text{out}} K^2} = \frac{1}{C_{\text{out}}} + \frac{1}{K^2}.$$

For $K = 3$ and $C_{\text{out}} = 128$, compute drops to $\approx 11.9\%$ ($\approx 8.4\times$ reduction).

## Mechanism

### Typical edge optimization pipeline

1. **Right-size the architecture first**: select mobile-friendly blocks (depthwise separable convs, inverted residuals, small encoders) before compressing a massive server model.
2. **Distill**: train the lightweight student using soft logits from a stronger server teacher.
3. **Prune structurally** (optional): trim redundant channels/heads so standard dense kernels shrink immediately.
4. **Quantize & calibrate**: move to INT8 (W8A8) or INT4 weight-only (W4A16) matching accelerator capabilities; run QAT if PTQ exceeds accuracy tolerance.
5. **Compile & verify on target**: lower through a portable IR/runtime (e.g., ONNX Runtime with target execution provider, TensorRT for Jetson-class GPUs, OpenVINO for Intel edge, or MCU runtimes) and benchmark sustained thermal performance.

## When to use

- Latency SLAs, bandwidth costs, intermittent connectivity, or privacy mandates make cloud round-trips impractical.
- Fleet economics favor one-time embedded hardware over continuous per-token/per-frame cloud GPU billing.
- Deterministic offline operation is required in safety-adjacent or industrial environments.

## When not to use

- Workloads need rapidly changing, massive foundation models that exceed local memory and power budgets without heavy degradation.
- Hardware heterogeneity is extreme and you lack CI automation to validate quantized operators across each SKU.
- Network bandwidth is reliable and low latency, and centralized updates/observability outweigh device compute savings.

## Implementation

The deterministic NumPy simulator sizes a convolutional edge model across FP32, FP16, INT8, and INT4 precision targets, compares standard vs. depthwise separable convolutions, checks hard RAM and latency SLAs on an illustrative edge SoC, and reports energy per inference.

```python
import numpy as np


def dsconv_mac_ratio(k: int, c_out: int) -> float:
    return (1.0 / c_out) + (1.0 / (k * k))


def simulate_deployment(
    name: str,
    params: int,
    macs: int,
    peak_act_elems: int,
    weight_bytes: float,
    act_bytes: float,
    device_tops: float,
    util: float,
    bw_gbps: float,
    power_w: float,
    ram_budget_mb: float,
    sla_ms: float,
    pre_post_ms: float = 2.0,
    runtime_mb: float = 6.0,
) -> dict[str, float | bool | str]:
    weights_mb = (params * weight_bytes) / (1024 ** 2)
    act_mb = (peak_act_elems * act_bytes) / (1024 ** 2)
    # 0.5% metadata overhead heuristic for per-channel/group quantization scales
    meta_mb = weights_mb * (0.005 if weight_bytes <= 1.0 else 0.0)
    total_ram_mb = weights_mb + meta_mb + act_mb + runtime_mb

    flops = 2.0 * macs
    eff_ops_per_s = device_tops * 1e12 * util
    compute_ms = (flops / eff_ops_per_s) * 1e3

    # Lower-bound memory traffic: read weights once + read/write peak activation buffer
    traffic_bytes = params * weight_bytes + 2.0 * peak_act_elems * act_bytes
    mem_ms = (traffic_bytes / (bw_gbps * 1e9)) * 1e3

    exec_ms = max(compute_ms, mem_ms)
    total_ms = pre_post_ms + exec_ms
    energy_mj = power_w * exec_ms  # W * ms = mJ
    feasible = (total_ram_mb <= ram_budget_mb) and (total_ms <= sla_ms)

    return {
        "name": name,
        "ram_mb": total_ram_mb,
        "compute_ms": compute_ms,
        "mem_ms": mem_ms,
        "total_ms": total_ms,
        "energy_mj": energy_mj,
        "bottleneck": "mem" if mem_ms >= compute_ms else "compute",
        "feasible": feasible,
    }


# Illustrative edge SoC: 2 TOPS nominal INT8/FP16-equiv, 35% util, 16 GB/s LPDDR, 5 W, 32 MB RAM, 20 ms SLA
params_base = 12_000_000
macs_std = 600_000_000
ds_ratio = dsconv_mac_ratio(k=3, c_out=128)
macs_ds = int(round(macs_std * ds_ratio))
params_ds = int(round(params_base * ds_ratio))
peak_acts = 1_200_000

configs = [
    ("std_fp32", params_base, macs_std, 4.0, 4.0, 0.25),
    ("std_int8", params_base, macs_std, 1.0, 1.0, 0.35),
    ("ds_fp16", params_ds, macs_ds, 2.0, 2.0, 0.35),
    ("ds_int8", params_ds, macs_ds, 1.0, 1.0, 0.35),
    ("ds_int4w_a8", params_ds, macs_ds, 0.5, 1.0, 0.30),
]

results = [
    simulate_deployment(
        name=n,
        params=p,
        macs=m,
        peak_act_elems=peak_acts,
        weight_bytes=wb,
        act_bytes=ab,
        device_tops=2.0,
        util=u,
        bw_gbps=16.0,
        power_w=5.0,
        ram_budget_mb=32.0,
        sla_ms=20.0,
    )
    for n, p, m, wb, ab, u in configs
]

by_name = {r["name"]: r for r in results}
assert not by_name["std_fp32"]["feasible"]
assert by_name["ds_int8"]["feasible"]
assert np.isclose(ds_ratio, 1.0 / 128 + 1.0 / 9.0, rtol=1e-9)
assert by_name["ds_int8"]["energy_mj"] < by_name["std_int8"]["energy_mj"]

feasible_names = [r["name"] for r in results if r["feasible"]]
summary_bits = ", ".join(
    f"{r['name']}={r['ram_mb']:.1f}MB/{r['total_ms']:.2f}ms({r['bottleneck']})"
    for r in results
)
print(f"ds_mac_ratio={ds_ratio:.4f} feasible={feasible_names} | {summary_bits}")
```

## Best practices

- Budget **end-to-end** latency including camera/audio decode, resize/normalize preprocessing, NMS/postprocessing, and IPC—not just the neural network forward pass.
- Benchmark sustained load (e.g., 10–30 minutes in an enclosure) to catch DVFS thermal throttling before signing off on SLAs.
- Include atomic over-the-air (OTA) model rollback and on-device smoke tests (golden input checksums) to handle corrupted downloads or runtime regressions.
- Check NPU operator fallback tables early: one unsupported op can force costly CPU/NPU tensor copies every inference.

## Common mistakes

- Sizing memory from parameter bytes alone while ignoring the peak activation arena, allocator fragmentation, OS overhead, and runtime library footprint.
- Assuming vendor peak TOPS ratings translate directly to achieved throughput (sustained utilization on small/depthwise models is frequently 10–40%).
- Ignoring memory bandwidth on small-batch inference: weight-read latency often dominates compute time.
- Optimizing exclusively on a laptop CPU/GPU instead of profiling on the actual target SoC.

## Evaluation and validation

Validate accuracy, latency distributions (p50/p95/p99), peak RSS/SRAM, power draw (watts and mJ/inference), and steady-state junction temperature **on target hardware** after every compression or runtime change. Maintain a golden regression suite verifying outputs within tolerance across supported devices.

## Computational considerations

Analytical Roofline/budget calculators are useful in early architecture selection ($O(1)$ runtime) to eliminate infeasible candidates before investing in training. However, true edge latency depends on cache sizes, DMA alignment, operator fusion, and thermal governors, so analytical models must always be calibrated with on-device measurements.

## References

- [ONNX Introduction](https://onnx.ai/onnx/intro/) — ONNX official documentation; accessed 2026-12-22.
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/) — ONNX Runtime official documentation; accessed 2026-12-22.
- [PyTorch Quantization Documentation](https://docs.pytorch.org/docs/stable/quantization.html) — PyTorch stable documentation; accessed 2026-12-22.

## Related entries

- `opt-compression-pruning`
- `opt-quantization-calibration`
- `opt-knowledge-distillation`
- `opt-inference-compilation`
- `edge-computing-federated-iot`
- `mlops-model-serving`
