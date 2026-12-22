---
{
  "id": "opt-compression-pruning",
  "title": "Model compression and neural network pruning",
  "domain": "model-optimization",
  "subdomain": "Compression and Pruning",
  "tags": [
    "model-compression",
    "pruning",
    "sparsity",
    "structured-pruning",
    "unstructured-pruning",
    "flops-macs"
  ],
  "aliases": [
    "neural network pruning",
    "magnitude pruning",
    "structured vs unstructured sparsity",
    "iterative pruning"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-training-loops",
    "dl-pytorch-cnn",
    "math-linear-maps"
  ],
  "related_entries": [
    "opt-quantization-calibration",
    "opt-knowledge-distillation",
    "opt-inference-compilation",
    "opt-edge-ai-deployment",
    "dl-pytorch-cnn"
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
      "title": "PyTorch Pruning Tutorial",
      "url": "https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "torch.nn.utils.prune applies unstructured and structured pruning masks via forward pre-hooks with weight_orig and weight_mask.",
        "Calling prune.remove makes pruning permanent in the weight parameter tensor and removes re-parameterization hooks."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding",
      "url": "https://arxiv.org/abs/1510.00149",
      "version": "arXiv:1510.00149 (ICLR 2016)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Iterative magnitude pruning followed by retraining removes redundant connections with minimal accuracy loss.",
        "Pruning combines with quantization and entropy coding to yield higher end-to-end compression ratios than pruning alone."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; synthetic local data; no network calls."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable PyTorch CPU example passed deterministic assertions for unstructured, structured, and iterative pruning plus MAC accounting.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Model compression and neural network pruning

## Summary

Model compression reduces parameter storage, memory bandwidth, and arithmetic cost while preserving task quality. Pruning removes redundant weights, neurons, channels, or filters by zeroing entries under a binary mask, trading controlled sparsity for smaller dense or sparse models; however, unstructured zeros stored in dense tensors do not accelerate standard dense GEMM or convolution kernels without specialized sparse formats or hardware.

## Definition

Let a parameterized neural network have learnable weight tensors $\{W^{(\ell)}\}_{\ell=1}^{L}$ with total parameter count $P = \sum_{\ell=1}^{L} |W^{(\ell)}|$, where $|W^{(\ell)}|$ denotes the number of scalar elements in layer $\ell$. A pruning operator applies a binary mask $M^{(\ell)} \in \{0, 1\}^{|W^{(\ell)}|}$ to produce the effective weight tensor $\tilde{W}^{(\ell)} = M^{(\ell)} \odot W^{(\ell)}$, where $\odot$ is elementwise multiplication.

The layer sparsity $s^{(\ell)} \in [0, 1]$ is the fraction of zeroed weights, $s^{(\ell)} = 1 - \|M^{(\ell)}\|_0 / |W^{(\ell)}|$, and the global compression ratio $R_{\text{comp}}$ compares the original encoded footprint $B_{\text{orig}}$ (in bytes) to the compressed footprint $B_{\text{comp}}$:

$$R_{\text{comp}} = \frac{B_{\text{orig}}}{B_{\text{comp}}}.$$

In dense floating-point storage with $b$ bytes per parameter, $B_{\text{orig}} = b \cdot P$. Storing zeros explicitly leaves $B_{\text{comp}} = B_{\text{orig}}$ ($R_{\text{comp}} = 1.0$) unless weights are either physically removed (structured pruning) or packed into a sparse index format (unstructured pruning).

## Mathematical foundations

### Arithmetic cost (MACs and FLOPs)

A multiply-accumulate operation (MAC) computes $a \leftarrow a + w \cdot x$ and is commonly counted as 2 floating-point operations (FLOPs: one multiply and one add). For a dense linear layer mapping $C_{\text{in}}$ inputs to $C_{\text{out}}$ outputs for batch size $1$ (ignoring bias adds):

$$\text{MACs}_{\text{linear}} = C_{\text{in}} \cdot C_{\text{out}}, \qquad \text{FLOPs}_{\text{linear}} \approx 2\,C_{\text{in}} \cdot C_{\text{out}}.$$

For a 2D convolution with output spatial dimensions $(H_{\text{out}}, W_{\text{out}})$, kernel size $(K_h, K_w)$, input channels $C_{\text{in}}$, output channels $C_{\text{out}}$, and groups $g$:

$$\text{MACs}_{\text{conv2d}} = H_{\text{out}} \cdot W_{\text{out}} \cdot C_{\text{out}} \cdot \frac{C_{\text{in}}}{g} \cdot K_h \cdot K_w.$$

### Sparse storage break-even

In Compressed Sparse Row (CSR) format for a matrix with $m$ rows, $n$ columns, $\text{nnz} = (1-s)mn$ nonzeros, $b_v$ bytes per value, and $b_i$ bytes per index (column indices plus $m+1$ row pointers), storage is:

$$B_{\text{CSR}} = \text{nnz} \cdot (b_v + b_i) + (m + 1)\,b_i.$$

For FP32 values and INT32 indices ($b_v = b_i = 4$), CSR only beats dense FP32 storage when sparsity exceeds roughly $s > 0.50$ (ignoring row pointers), and dense-versus-sparse runtime break-even is typically much higher ($s > 0.85$–$0.95$) due to irregular memory gathering.

## Mechanism

### Unstructured vs. structured pruning

- **Unstructured (elementwise) pruning** zeros individual entries, typically by smallest magnitude $|W^{(\ell)}_j|$ (local per-layer or global across layers). It achieves the highest sparsity for a given accuracy budget, but leaves irregular zero patterns.
- **Structured pruning** zeros entire architectural units—output channels/filters ($L_1$ or $L_2$ norm per filter), attention heads, or rows/columns. Once pruned channels are physically sliced out of the layer and the following layer's input dimension, standard dense kernels run faster immediately with zero sparse-index overhead.
- **Semi-structured ($N{:}M$) sparsity** constrains every group of $M$ contiguous weights to keep at most $N$ nonzeros (e.g., 2:4 sparsity). Certain accelerators include dedicated hardware instructions to skip those zeros while preserving predictable memory layouts.

### One-shot vs. iterative pruning

One-shot pruning applies the entire target sparsity $s_{\text{target}}$ in one step before fine-tuning. Iterative magnitude pruning (Han et al., 2015) alternates small sparsity increments with retraining/fine-tuning cycles (often using a cubic schedule or constant survival ratio per round), allowing surviving weights to compensate for removed connections.

### PyTorch re-parameterization workflow

`torch.nn.utils.prune` implements pruning non-destructively by moving the original tensor to `<name>_orig`, registering a binary buffer `<name>_mask`, and attaching a forward pre-hook that computes `<name> = <name>_orig * <name>_mask` on each forward pass. Note that this hook **increases** memory and overhead during development until `prune.remove(module, "weight")` folds the mask into `weight` permanently and removes the hook.

## When to use

- Deployable models are constrained by storage, flash size, or RAM, and you can physically remove pruned channels (structured) or pack weights into sparse/entropy-coded artifacts (as in Deep Compression alongside quantization).
- You have a fine-tuning or calibration dataset to recover accuracy after pruning.
- You target an inference runtime or accelerator with native structured channel slicing or semi-structured (e.g., 2:4) sparse kernel support.

## When not to use

- You expect automatic latency speedups on standard CPU/GPU dense BLAS kernels merely from calling `prune.l1_unstructured` and `prune.remove` without slicing tensors or changing kernels.
- The model is already bottlenecked by tiny parameter counts, preprocessing, or memory bandwidth of activations rather than weights.
- Fine-tuning data is unavailable and even low one-shot sparsity degrades validation metrics unacceptably.

## Implementation

The following deterministic CPU-only PyTorch snippet applies iterative unstructured L1 pruning and structured L2 filter pruning via `torch.nn.utils.prune`, verifies mask folding with `prune.remove`, computes exact parameter counts, dense byte sizes, theoretical CSR byte break-even, and MACs for a small convolutional classifier.

```python
import numpy as np
import torch
from torch import nn
import torch.nn.utils.prune as prune

torch.manual_seed(42)
np.random.seed(42)

model = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
    nn.ReLU(),
    nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(32, 10, bias=False),
)


def count_params_and_sparsity(mod: nn.Module) -> tuple[int, int, float]:
    total = 0
    zeros = 0
    for m in mod.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.detach()
            total += w.numel()
            zeros += int((w == 0).sum().item())
    return total, zeros, zeros / total


def conv_linear_macs(mod: nn.Module, input_shape: tuple[int, ...]) -> int:
    macs = 0
    hooks = []

    def make_hook(m: nn.Module):
        def hook(_mod, _inp, out):
            nonlocal macs
            if isinstance(m, nn.Conv2d):
                _, c_out, h_out, w_out = out.shape
                k_h, k_w = m.kernel_size
                macs += h_out * w_out * c_out * (m.in_channels // m.groups) * k_h * k_w
            elif isinstance(m, nn.Linear):
                macs += m.in_features * m.out_features

        return hook

    for m in mod.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(make_hook(m)))
    with torch.inference_mode():
        mod(torch.zeros(*input_shape))
    for h in hooks:
        h.remove()
    return macs


def csr_bytes_fp32_int32(rows: int, cols: int, sparsity: float) -> int:
    nnz = int(round(rows * cols * (1.0 - sparsity)))
    return nnz * (4 + 4) + (rows + 1) * 4


x = torch.randn(4, 3, 16, 16)
base_macs = conv_linear_macs(model, (1, 3, 16, 16))
total_p, zeros_0, sp_0 = count_params_and_sparsity(model)
dense_bytes = total_p * 4

# 1. Iterative unstructured global L1 pruning on Conv2d layers (2 rounds)
conv_layers = [(model[0], "weight"), (model[2], "weight")]
for _round in range(2):
    prune.global_unstructured(
        conv_layers,
        pruning_method=prune.L1Unstructured,
        amount=0.5,  # prunes 50% of REMAINING unpruned weights per round -> ~75% total
    )

# 2. Structured L2 output-neuron pruning on Linear layer (prune 50% of classes/rows)
prune.ln_structured(model[6], name="weight", amount=0.5, n=2, dim=0)

# Materialize masks into dense weight tensors and drop hooks
for m in (model[0], model[2], model[6]):
    prune.remove(m, "weight")

total_p_after, zeros_after, sp_after = count_params_and_sparsity(model)
dense_bytes_after = total_p_after * 4
assert total_p_after == total_p
assert dense_bytes_after == dense_bytes  # zeros do not shrink dense storage
assert 0.70 <= sp_after <= 0.80, f"Unexpected sparsity: {sp_after}"

# Verify structured linear layer has 5 completely zeroed output rows
lin_row_norms = model[6].weight.detach().norm(dim=1)
zero_rows = int((lin_row_norms == 0).sum().item())
assert zero_rows == 5, f"Expected 5 zero rows, got {zero_rows}"

# Compare dense vs theoretical CSR bytes on the larger Conv2d reshaped as (C_out, C_in*Kh*Kw)
w2 = model[2].weight.detach()
w2_sp = float((w2 == 0).sum().item() / w2.numel())
dense_w2 = w2.numel() * 4
csr_w2 = csr_bytes_fp32_int32(w2.shape[0], w2.numel() // w2.shape[0], w2_sp)
assert csr_w2 < dense_w2

# Verify physically sliced dense Linear weight halves dense bytes for that layer
kept_idx = (lin_row_norms > 0).nonzero(as_tuple=True)[0]
sliced_lin = nn.Linear(model[6].in_features, kept_idx.numel(), bias=False)
sliced_lin.weight.data.copy_(model[6].weight.data[kept_idx])
assert sliced_lin.weight.numel() == model[6].weight.numel() // 2

with torch.inference_mode():
    y = model(x)
    assert y.shape == (4, 10)

print(
    f"params={total_p} dense_bytes={dense_bytes}->{dense_bytes_after} "
    f"global_sparsity={sp_after:.3f} conv2_csr_ratio={dense_w2/csr_w2:.2f}x "
    f"zero_linear_rows={zero_rows} base_macs={base_macs}"
)
```

## Best practices

- Report **both** nominal sparsity (fraction of zeros) and **physical** compression (actual serialized bytes, non-masked dense parameter count, and measured wall-clock latency).
- Prefer structured pruning (followed by physically constructing narrower layers) when targeting general-purpose CPUs and GPUs without specialized sparse kernels.
- Always call `prune.remove` before checkpointing or benchmarking so forward pre-hooks and duplicate `*_orig` / `*_mask` tensors do not pollute latency or memory measurements.
- Combine pruning with quantization and/or knowledge distillation during recovery fine-tuning rather than pushing a single axis past its accuracy cliff.

## Common mistakes

- Assuming 80% unstructured sparsity cuts FLOPs or wall-clock latency by $5\times$ in standard dense PyTorch eager mode—it keeps dense tensor shapes and unchanged runtime unless exported to a sparse-aware backend.
- Calling `prune.global_unstructured` repeatedly with `amount=0.5` expecting 50% total sparsity; PyTorch applies `amount` to the remaining unpruned weights (two rounds yield $1 - 0.5^2 = 75\%$).
- Pruning bias tensors or the final classification head's output rows unintentionally (changing output class semantics).
- Forgetting to measure CSR/COO index overhead; at low sparsity ($s < 50\%$), sparse FP32+INT32 matrices occupy **more** bytes than dense FP32.

## Evaluation and validation

Evaluate pruned models on the same held-out validation split and preprocessing pipeline as the dense baseline. Track: (1) task quality delta (accuracy, F1, perplexity), (2) actual dense vs packed byte size, (3) parameter and effective MAC counts after physical slicing, and (4) p50/p99 latency on the target runtime. Per-layer sensitivity analysis (sweeping sparsity per layer while keeping others dense) catches bottleneck layers such as first convolutions and final projections early.

## Computational considerations

Pruning itself is cheap—magnitude scoring takes $O(P)$ time and sorting takes $O(P \log P)$ (or linear-time quantile selection). The dominant cost is recovery fine-tuning across iterative rounds, which scales with the number of pruning stages times fine-tuning epochs. At inference time, structured pruning reduces both FLOPs and activation memory traffic, whereas unstructured pruning reduces parameter memory traffic only when backed by compressed weight formats and sparse-capable kernels.

## References

- [PyTorch Pruning Tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) — PyTorch stable documentation; accessed 2026-12-22.
- [Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding](https://arxiv.org/abs/1510.00149) — arXiv:1510.00149 (ICLR 2016); accessed 2026-12-22.

## Related entries

- `opt-quantization-calibration`
- `opt-knowledge-distillation`
- `opt-inference-compilation`
- `opt-edge-ai-deployment`
- `dl-pytorch-cnn`
