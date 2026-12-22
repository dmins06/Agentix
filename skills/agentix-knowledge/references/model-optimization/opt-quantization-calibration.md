---
{
  "id": "opt-quantization-calibration",
  "title": "Quantization, scaling schemes, and calibration",
  "domain": "model-optimization",
  "subdomain": "Quantization and Calibration",
  "tags": [
    "quantization",
    "calibration",
    "ptq",
    "qat",
    "int8",
    "int4",
    "bf16",
    "per-channel-quantization"
  ],
  "aliases": [
    "post-training quantization",
    "quantization-aware training",
    "symmetric vs asymmetric quantization",
    "scale and zero-point"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-stable-numerics",
    "dl-tensors-autograd"
  ],
  "related_entries": [
    "llm-quantization-memory",
    "opt-compression-pruning",
    "opt-inference-compilation",
    "opt-edge-ai-deployment",
    "math-stable-numerics"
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
      "title": "PyTorch Quantization Documentation",
      "url": "https://docs.pytorch.org/docs/stable/quantization.html",
      "version": "PyTorch stable documentation",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "PyTorch documents eager-mode, FX graph mode, and PT2E quantization workflows as well as scale/zero-point affine mappings and observer calibration.",
        "Per-channel quantization uses distinct scale and zero-point parameters per output channel, improving accuracy when weight distributions vary across channels."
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
        "Weight quantization drastically reduces parameter storage and memory bandwidth with small accuracy impact when calibrated appropriately."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; synthetic local data; no network calls."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URLs verified HTTP 200. Executable NumPy/PyTorch fake-quantization snippet passed SQNR and MSE assertions on CPU without using deprecated torch.ao.quantization runtime APIs.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Quantization, scaling schemes, and calibration

## Summary

Quantization maps high-precision floating-point weights and activations into lower-bit numerical representations (FP16, BF16, INT8, INT4) to shrink memory footprints, lower bandwidth pressure, and enable faster low-precision hardware units. Uniform affine quantization parameterizes tensors with scale and zero-point constants calibrated either after training (PTQ) or simulated during training (QAT), with per-channel scaling protecting against cross-channel outliers.

## Definition

Quantization converts a real-valued tensor $x \in \mathbb{R}^{n}$ into a discrete code $q \in [q_{\min}, q_{\max}]$ over a fixed bit-width $b$ (for signed integers, $q_{\min} = -2^{b-1}$ and $q_{\max} = 2^{b-1} - 1$; for unsigned integers, $q_{\min} = 0$ and $q_{\max} = 2^{b} - 1$).

### Floating-point vs. integer formats

| Format | Total bits | Sign / Exp / Mantissa | Typical use | Key trade-off |
| --- | ---: | --- | --- | --- |
| FP32 | 32 | 1 / 8 / 23 | Master weights, numerically sensitive ops | Full baseline range and precision; largest footprint |
| FP16 | 16 | 1 / 5 / 10 | Inference & mixed-precision training | High mantissa precision, narrow dynamic range (risk of overflow/underflow) |
| BF16 | 16 | 1 / 8 / 7 | Modern training & LLM inference | Matches FP32 dynamic range, coarser mantissa precision |
| INT8 | 8 | Fixed-point (uniform) | PTQ/QAT weights & activations | $4\times$ smaller than FP32; requires calibration and scales |
| INT4 | 4 | Fixed-point (uniform/grouped) | Weight-only LLM/edge compression | $8\times$ smaller than FP32; sensitive to outliers without grouping |

Note on PyTorch 2.9.1: the legacy `torch.ao.quantization` namespace remains importable in `2.9.1+cu128`, but eager/FX workflows are transitioning toward `torch.export`-based PT2E flows and standalone TorchAO libraries. Prefer verifying current backend support and avoiding deprecated eager APIs in new production pipelines.

## Mathematical foundations

### Uniform affine (asymmetric) quantization

Given real clipping range $[x_{\min}, x_{\max}]$ extended to include zero ($\tilde{x}_{\min} = \min(x_{\min}, 0)$, $\tilde{x}_{\max} = \max(x_{\max}, 0)$), integer range $[q_{\min}, q_{\max}]$, positive floating-point **scale** $s > 0$, and integer **zero-point** $z \in [q_{\min}, q_{\max}]$ (representing exact real $0.0$):

$$s = \frac{\tilde{x}_{\max} - \tilde{x}_{\min}}{q_{\max} - q_{\min}}, \qquad z = \operatorname{clip}\!\left(\operatorname{round}\!\left(q_{\min} - \frac{\tilde{x}_{\min}}{s}\right),\, q_{\min},\, q_{\max}\right).$$

The quantize and dequantize operators are:

$$q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\, q_{\min},\, q_{\max}\right), \qquad \hat{x} = s \cdot (q - z).$$

### Symmetric quantization

Symmetric quantization enforces $z = 0$ by centering the real range around zero using $\alpha = \max(|x_{\min}|, |x_{\max}|)$. For signed $b$-bit integers using full symmetric bounds $[-q_{\max}, q_{\max}]$ where $q_{\max} = 2^{b-1}-1$:

$$s = \frac{\alpha}{q_{\max}}, \qquad q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right),\, -q_{\max},\, q_{\max}\right), \qquad \hat{x} = s \cdot q.$$

Symmetric schemes eliminate zero-point cross-terms inside integer GEMMs, lowering compute overhead, while asymmetric schemes better utilize the integer range for skewed activations (e.g., post-ReLU tensors where $x \ge 0$).

### Quantization error metrics

Let $e = \hat{x} - x$ be the reconstruction error. Common metrics are mean squared error $\text{MSE} = \frac{1}{n}\sum_i e_i^2$, maximum absolute error $\|e\|_\infty$, and signal-to-quantization-noise ratio (SQNR) in decibels:

$$\text{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\sum_{i=1}^n x_i^2}{\sum_{i=1}^n (\hat{x}_i - x_i)^2}\right).$$

Inside the clipping range, uniform rounding error behaves approximately like $U(-s/2, s/2)$ with variance $s^2 / 12$; each additional bit roughly doubles the number of levels and improves SQNR by $\approx 6.02\text{ dB}$ for well-scaled signals.

## Mechanism

### Granularity: per-tensor, per-channel, and grouped

- **Per-tensor**: a single $(s, z)$ covers the entire tensor. Cheapest to store, but one outlier element inflates $s$ for every other element.
- **Per-channel**: distinct $(s_c, z_c)$ values are computed per output channel $c$ of a weight matrix/kernel. Almost free inside linear/conv kernels because channel scales broadcast along the output axis.
- **Group-wise (block)**: splits each channel/row into fixed blocks (e.g., 64 or 128 elements), essential for INT4 weight-only compression where single-row ranges are still skewed.

### Calibration, PTQ, QAT, and weight-only modes

- **Post-Training Quantization (PTQ)** freezes trained weights and estimates activation ranges using a small representative calibration set (typically 100–1,000 unlabeled samples). Common range observers include **min-max**, **percentile clipping** (ignoring extreme tails such as $99.99\%$), **MSE minimization**, and **KL-divergence** matching between FP32 and quantized histograms.
- **Quantization-Aware Training (QAT)** inserts *fake-quantization* nodes (quantize then immediately dequantize in float) during training so the network adapts weights to quantization noise. Because $\operatorname{round}(\cdot)$ has zero derivative almost everywhere, gradients flow via the **straight-through estimator (STE)**, passing $\partial \hat{x}/\partial x \approx 1$ inside the clipping range and $0$ outside.
- **Weight-only quantization** (e.g., W4A16 or W8A16) stores weights in INT4/INT8 and dequantizes on the fly into FP16/BF16 during GEMM—effective for memory-bandwidth-bound autoregressive decoding—whereas **weight+activation** quantization (W8A8) targets compute-bound throughput using integer tensor/matrix units.

## When to use

- Memory footprint or memory bandwidth limits serving latency, batch size, or edge deployment capacity.
- Target hardware provides accelerated INT8, FP16, or BF16 compute units (e.g., tensor cores, vector dot-product instructions, NPUs).
- Representative calibration data (for PTQ) or fine-tuning budget (for QAT) is available to validate quality deltas.

## When not to use

- Your target runtime lacks low-precision kernels and falls back to slow FP32 emulation (causing net slowdown despite smaller weights).
- Very small models or numerically ill-conditioned layers (e.g., final regression heads, sensitive normalization layers) suffer unacceptable accuracy loss under INT8/INT4; keep those layers in FP16/BF16/FP32.
- You rely on deprecated `torch.ao.quantization` eager APIs without checking backend support in the deployed PyTorch version.

## Implementation

The self-contained CPU-only example implements symmetric and asymmetric fake-quantization in NumPy and PyTorch, demonstrating (1) why per-channel scaling dramatically outperforms per-tensor scaling when one output channel has an outlier, (2) asymmetric advantage on ReLU-skewed activations, and (3) the ~6 dB/bit SQNR gain from INT4 to INT8.

```python
import numpy as np
import torch

rng = np.random.default_rng(7)
torch.manual_seed(7)


def fake_quant_symmetric(x: np.ndarray, num_bits: int, axis: int | None = None):
    qmax = (1 << (num_bits - 1)) - 1
    if axis is None:
        alpha = np.max(np.abs(x))
        scale = np.maximum(alpha / qmax, 1e-12)
        q = np.clip(np.round(x / scale), -qmax, qmax)
    else:
        keep_axes = tuple(i for i in range(x.ndim) if i != axis)
        alpha = np.max(np.abs(x), axis=keep_axes, keepdims=True)
        scale = np.maximum(alpha / qmax, 1e-12)
        q = np.clip(np.round(x / scale), -qmax, qmax)
    return q * scale, scale


def fake_quant_asymmetric(x: np.ndarray, num_bits: int):
    qmin, qmax = 0, (1 << num_bits) - 1
    xmin, xmax = float(np.min(x)), float(np.max(x))
    # Include 0 in the representable range for zero-padding correctness
    xmin, xmax = min(xmin, 0.0), max(xmax, 0.0)
    scale = max((xmax - xmin) / (qmax - qmin), 1e-12)
    zp = int(np.clip(np.round(qmin - xmin / scale), qmin, qmax))
    q = np.clip(np.round(x / scale) + zp, qmin, qmax)
    return (q - zp) * scale, scale, zp


def metrics(x: np.ndarray, x_hat: np.ndarray) -> tuple[float, float]:
    err = x_hat - x
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.sum(x ** 2))
    err_pow = max(float(np.sum(err ** 2)), 1e-30)
    sqnr_db = 10.0 * np.log10(sig_pow / err_pow)
    return mse, sqnr_db


# Weight matrix (64 output channels x 128 inputs) with one heavy outlier channel
w = rng.normal(0.0, 0.2, size=(64, 128)).astype(np.float32)
w[0] *= 25.0

w_pt8, _ = fake_quant_symmetric(w, num_bits=8, axis=None)
w_pc8, _ = fake_quant_symmetric(w, num_bits=8, axis=0)
w_pc4, _ = fake_quant_symmetric(w, num_bits=4, axis=0)

mse_pt8, sqnr_pt8 = metrics(w, w_pt8)
mse_pc8, sqnr_pc8 = metrics(w, w_pc8)
mse_pc4, sqnr_pc4 = metrics(w, w_pc4)

assert mse_pc8 < mse_pt8
assert sqnr_pc8 > sqnr_pt8 + 10.0
assert sqnr_pc8 - sqnr_pc4 > 20.0  # ~4 bits * 6.02 dB ~= 24 dB

# Skewed ReLU activation: asymmetric unsigned INT8 uses full 256 levels vs 128 positive levels
a = np.maximum(0.0, rng.normal(0.5, 1.0, size=(256, 64)).astype(np.float32))
a_sym, _ = fake_quant_symmetric(a, num_bits=8, axis=None)
a_asym, a_scale, a_zp = fake_quant_asymmetric(a, num_bits=8)
mse_sym, sqnr_sym = metrics(a, a_sym)
mse_asym, sqnr_asym = metrics(a, a_asym)
assert mse_asym < mse_sym and a_zp == 0

# Quick PyTorch fake-quant STE sanity check
x_t = torch.linspace(-1.0, 1.0, 9, requires_grad=True)
s_t = torch.tensor(0.25)
x_scaled = x_t / s_t
x_ste = (torch.round(x_scaled) - x_scaled).detach() + x_scaled  # STE identity gradient
y_t = (x_ste.clamp(-127, 127) * s_t).sum()
y_t.backward()
assert torch.allclose(x_t.grad, torch.ones_like(x_t))

print(
    f"pt8_sqnr={sqnr_pt8:.1f}dB pc8_sqnr={sqnr_pc8:.1f}dB pc4_sqnr={sqnr_pc4:.1f}dB "
    f"relu_sym={sqnr_sym:.1f}dB relu_asym={sqnr_asym:.1f}dB ste_grad_ok=True"
)
```

## Best practices

- Use **per-channel** symmetric quantization for convolution and linear weights, and keep sensitive first/last layers in higher precision if error degrades accuracy.
- Always ensure the real value `0.0` maps exactly to an integer code (`zp`) when padding convolutions or attention masks rely on zero semantics.
- Calibrate activation ranges on a representative subset matching real production input distributions; avoid calibrating on random noise or train-only augmentations.
- Measure end-to-end **task metrics** (not only layer-wise MSE), because errors accumulate nonlinearly across deep stacks.

## Common mistakes

- Using symmetric INT8 on strictly non-negative post-ReLU activations, wasting half the representable integer codes (negative codes unused).
- Computing calibration scales from single extreme outliers instead of testing percentile or MSE clipping observers.
- Quantizing activations with dynamic ranges wildly shifting across batches without per-token or dynamic scaling.
- Confusing weight-only storage reduction (`W4A16`) with compute speedup—it accelerates memory-bound decoding, not large-batch compute-bound prefills unless quantized matrix units are used.

## Evaluation and validation

Compare the quantized model against the FP32/BF16 reference on identical evaluation splits, reporting absolute and relative accuracy deltas, worst-case slice metrics, calibration-set sensitivity, serialized artifact size, and actual runtime latency on the target hardware backend. Layer-by-layer SQNR profiling highlights which layers dominate quantization error.

## Computational considerations

Fake-quantization simulation adds elementwise scaling, rounding, and clamping overhead during QAT, increasing training step time without reducing memory. True runtime gains require integer packing, fused dequantize/GEMM kernels, and calibrated scale propagation (e.g., folding scales into adjacent layers) executed on hardware with native low-precision throughput.

## References

- [PyTorch Quantization Documentation](https://docs.pytorch.org/docs/stable/quantization.html) — PyTorch stable documentation; accessed 2026-12-22.
- [Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding](https://arxiv.org/abs/1510.00149) — arXiv:1510.00149 (ICLR 2016); accessed 2026-12-22.

## Related entries

- `llm-quantization-memory`
- `opt-compression-pruning`
- `opt-inference-compilation`
- `opt-edge-ai-deployment`
- `math-stable-numerics`
