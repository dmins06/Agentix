---
{
  "id": "opt-inference-compilation",
  "title": "Inference graph optimization and compilation",
  "domain": "model-optimization",
  "subdomain": "Graph Optimization and Compilation",
  "tags": [
    "inference-optimization",
    "operator-fusion",
    "constant-folding",
    "torch-compile",
    "inference-mode",
    "onnx-runtime"
  ],
  "aliases": [
    "kernel fusion",
    "conv batchnorm folding",
    "torch.inference_mode",
    "inference compilation backends"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-checkpoints-inference",
    "dl-tensors-autograd"
  ],
  "related_entries": [
    "opt-quantization-calibration",
    "opt-edge-ai-deployment",
    "hpc-cpu-gpu-architecture",
    "mlops-model-serving",
    "dl-checkpoints-inference"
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
      "title": "PyTorch torch.compile Tutorial",
      "url": "https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "torch.compile traces Python code via TorchDynamo, generates fused kernels through TorchInductor, and amortizes compile time over repeated inference calls."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "PyTorch TorchScript Documentation",
      "url": "https://docs.pytorch.org/docs/stable/jit.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "TorchScript is the legacy PyTorch graph serialization path with restricted Python subset support compared with torch.compile and torch.export."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "ONNX Introduction",
      "url": "https://onnx.ai/onnx/intro/",
      "version": "ONNX official documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "ONNX defines a portable open intermediate representation for machine learning computation graphs across frameworks and runtimes."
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
        "ONNX Runtime applies graph optimizations and delegates subgraphs to pluggable execution providers for CPU, GPU, and edge targets."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "NVIDIA TensorRT Documentation",
      "url": "https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html",
      "version": "TensorRT latest documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "TensorRT compiles neural network graphs into NVIDIA GPU engines via layer fusion, precision calibration, and kernel auto-tuning."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; ONNX, ONNX Runtime, TensorRT, and OpenVINO are NOT installed locally and are discussed conceptually only."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable PyTorch CPU snippet verified Conv+BN folding equivalence and timed eager grad vs torch.inference_mode; no onnx import and no torch.compile Inductor execution.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Inference graph optimization and compilation

## Summary

Inference optimization eliminates training overhead and reduces kernel launches and memory round-trips through graph transformations such as constant folding, operator fusion, and target-specific kernel compilation. In PyTorch, combining `eval()` with `torch.inference_mode()` removes autograd tracking immediately, while compilers and runtimes such as `torch.compile`, ONNX Runtime, TensorRT, and OpenVINO fuse operations ahead of execution.

## Definition

A trained neural network executed eagerly dispatches one framework operator and kernel launch per layer, reading and writing intermediate activation tensors to main memory between every step. An **inference compiler** lowers the model into an intermediate representation (IR), applies semantics-preserving graph rewrites, and emits specialized kernels tuned for a target CPU, GPU, or NPU.

Note on local environment: in this workspace, only PyTorch `2.9.1+cu128`, NumPy `2.5.1`, and SciPy `1.18.0` are installed. **ONNX, ONNX Runtime, TensorRT, OpenVINO, and Triton are not installed locally**; those ecosystems are compared conceptually below.

## Mathematical foundations

### Exact Conv2d + BatchNorm2d folding

During evaluation, BatchNorm applies a fixed affine map using running mean $\mu$, running variance $\sigma^2$, epsilon $\epsilon$, scale $\gamma$, and shift $\beta$ to convolution output $z = W * x + b$:

$$\hat{z}_c = \gamma_c \frac{z_c - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c.$$

Define per-output-channel factor $a_c = \gamma_c / \sqrt{\sigma_c^2 + \epsilon}$. Folding BatchNorm directly into the convolution parameters eliminates the BatchNorm kernel and intermediate tensor completely:

$$W'_c = a_c \cdot W_c, \qquad b'_c = a_c \cdot (b_c - \mu_c) + \beta_c.$$

The same algebraic identity applies to `Linear + BatchNorm1d`, turning a two-layer sequence into a single matrix multiplication with zero numerical approximation (up to floating-point rounding).

### Why kernel fusion speeds up memory-bound ops

If $k$ elementwise operations each read and write a tensor of $B$ bytes in memory, eager execution transfers $2k B$ bytes. Fusing all $k$ ops into a single kernel keeps intermediates in registers and transfers only $2B$ bytes—reducing memory traffic by a factor of $k$.

## Mechanism

### Core graph transformations

- **Constant folding**: precomputes subgraphs whose inputs are all static constants (e.g., shape calculations, fixed positional embeddings, frozen scales) at compile time.
- **Operator/layer fusion**: merges adjacent ops such as `Conv + BatchNorm + ReLU` or `Linear + Bias + GELU` into one kernel.
- **Dead-code elimination**: removes training-only branches, identity ops, and unused outputs.
- **Memory planning**: reuses static activation buffers for tensors with non-overlapping lifetimes, lowering peak RAM/VRAM.

### Runtime controls in PyTorch

- **`model.eval()`**: switches Dropout off and tells BatchNorm to use running statistics instead of batch statistics. Independent of autograd!
- **`torch.inference_mode()`**: disables both autograd graph construction and version-counter tracking on tensors, strictly lower overhead than `torch.no_grad()` for pure inference (tensors created inside cannot later participate in autograd).
- **`torch.compile` (conceptual)**: traces Python frames with **TorchDynamo**, builds functional graphs via **AOTAutograd**, decomposes ops through **PrimTorch**, and emits fused code via **TorchInductor** (C++/OpenMP on CPU or Triton on GPU). First calls incur compilation latency and shape guards; recompilation occurs whenever dynamic shapes break guards unless `dynamic=True` is configured.
- **TorchScript (legacy note)**: `torch.jit.trace` / `torch.jit.script` is PyTorch's older graph export path. PyTorch recommends migrating new workflows toward `torch.compile` and `torch.export`, though legacy deployments still encounter TorchScript archives.

### Conceptual runtime ecosystem comparison

| Runtime / Format | Scope | Target Hardware | Strengths | Main Caveats |
| --- | --- | --- | --- | --- |
| `torch.compile` | PyTorch-native JIT compiler | CPU, NVIDIA/AMD GPUs | Minimal code changes, dynamic Python fallback | Compile warmup overhead; shape-guard recompilations |
| ONNX (IR) | Open interchange format | Cross-framework | Decouples training from deployment runtime | Custom/dynamic ops may fail export or opset checks |
| ONNX Runtime (ORT) | Portable inference engine | CPU, GPU, mobile, NPU | Rich execution providers, graph fusions, INT8 support | Optimal speed depends on choosing the right EP |
| TensorRT | NVIDIA engine compiler | NVIDIA GPUs | Aggressive layer fusion, FP16/INT8/FP8 auto-tuning | Hardware- and version-locked serialized engines |
| OpenVINO | Intel inference toolkit | Intel CPUs, iGPUs, NPUs | Strong x86 vectorization and quantized CPU kernels | Primarily optimized for Intel hardware |

### Static vs. dynamic shapes

Compilers generate the fastest kernels when batch size and sequence/image dimensions are fixed (**static shapes**), enabling exact buffer reuse and optimal tile sizes. **Dynamic shapes** avoid rebuilding engines for every input size but require min/opt/max shape profiles (e.g., TensorRT optimization profiles) or symbolic guards that can leave performance on the table.

## When to use

- Production inference serves repetitive traffic where compile/export warmup is amortized over thousands or millions of requests.
- Profiling shows kernel-launch overhead or memory-bandwidth pressure from unfused elementwise/normalization sequences.
- You need framework-independent deployment artifacts (e.g., exporting PyTorch models to C++, mobile, or vendor-specific accelerators via ONNX).

## When not to use

- One-off experiments, tiny scripts, or workloads dominated by Python data loading / network I/O where compilation time exceeds total runtime.
- Highly dynamic control flow or unconstrained variable shapes trigger constant recompilations unless padded or bucketed.
- You do not have numerical tolerance tests comparing the compiled/fused artifact against the eager reference model.

## Implementation

The self-contained CPU-only example (1) verifies exact mathematical `Conv2d + BatchNorm2d` folding with `torch.testing.assert_close`, and (2) benchmarks eager autograd-enabled execution against `eval() + torch.inference_mode()` on CPU. `torch.compile` and `onnx` are intentionally not executed here to avoid Inductor/missing-package dependencies.

```python
import time
import torch
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    assert not conv.training and not bn.training, "Set both modules to eval() before folding"
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    w = conv.weight.detach()
    b = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype)
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    scale = gamma / torch.sqrt(var + bn.eps)

    fused.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((b - mean) * scale + beta)
    fused.eval()
    return fused


block = nn.Sequential(
    nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(),
)
# Populate non-trivial running stats
block.train()
_ = block(torch.randn(8, 16, 16, 16))
block.eval()

x = torch.randn(4, 16, 32, 32)
fused_conv = fold_conv_bn(block[0], block[1])
fused_block = nn.Sequential(fused_conv, nn.ReLU()).eval()

with torch.inference_mode():
    y_ref = block(x)
    y_fused = fused_block(x)
torch.testing.assert_close(y_ref, y_fused, rtol=1e-5, atol=1e-6)


def bench(fn, warmup: int = 5, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


# Compare eager grad-enabled vs inference_mode + folded Conv+BN
x_grad = x.detach().clone()
ms_grad = bench(lambda: block(x_grad).sum())


def run_inf_unfused():
    with torch.inference_mode():
        return block(x)


def run_inf_fused():
    with torch.inference_mode():
        return fused_block(x)


ms_inf = bench(run_inf_unfused)
ms_fused = bench(run_inf_fused)
assert ms_fused > 0.0 and ms_inf > 0.0

print(
    f"fold_max_diff={(y_ref - y_fused).abs().max().item():.2e} "
    f"eager_grad_ms={ms_grad:.3f} inf_mode_ms={ms_inf:.3f} "
    f"inf_fused_ms={ms_fused:.3f} speedup_vs_grad={ms_grad/ms_fused:.2f}x"
)
```

## Best practices

- Always pair `model.eval()` with `torch.inference_mode()` during pure inference, and run warmup iterations before measuring steady-state latency.
- Bucket variable input shapes (e.g., padding sequences to multiples of 64/128) when deploying static-shape compiled engines.
- Version-pin compiler, opset, and driver versions alongside serialized engine artifacts, and validate numerical parity on golden inputs after every upgrade.
- Profile before optimizing: focus compilation effort on the bottleneck subgraph rather than cold utility code.

## Common mistakes

- Calling `torch.inference_mode()` without `model.eval()`, leaving BatchNorm or Dropout in training behavior.
- Timing the **first** compiled call (which includes graph tracing and kernel compilation) and reporting it as steady-state inference latency.
- Folding `BatchNorm` while the module is still in `train()` mode or before loading the final checkpoint.
- Assuming a TensorRT engine compiled on one GPU architecture/version will load on a different GPU generation.

## Evaluation and validation

Verify functional equivalence against the eager FP32/BF16 reference across representative shapes (including minimum, typical, and maximum bucket sizes) using explicit tolerances (`rtol`, `atol`). Report compile/load time separately from steady-state p50/p95/p99 latency, throughput, and peak memory.

## Computational considerations

Graph compilation shifts work from runtime to build/warmup time: compilation can take seconds to minutes, while steady-state inference drops by reducing memory traffic and kernel-launch overhead. Keep a deterministic fallback path (eager execution) for rare dynamic shapes if strict SLA latency prevents online recompilation.

## References

- [PyTorch torch.compile Tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) — PyTorch stable documentation; accessed 2026-12-22.
- [PyTorch TorchScript Documentation](https://docs.pytorch.org/docs/stable/jit.html) — PyTorch stable documentation; accessed 2026-12-22.
- [ONNX Introduction](https://onnx.ai/onnx/intro/) — ONNX official documentation; accessed 2026-12-22.
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/) — ONNX Runtime official documentation; accessed 2026-12-22.
- [NVIDIA TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html) — TensorRT latest documentation; accessed 2026-12-22.

## Related entries

- `opt-quantization-calibration`
- `opt-edge-ai-deployment`
- `hpc-cpu-gpu-architecture`
- `mlops-model-serving`
- `dl-checkpoints-inference`
