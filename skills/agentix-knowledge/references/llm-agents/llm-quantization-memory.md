---
{
  "id": "llm-quantization-memory",
  "title": "Quantization (FP16, BF16, INT8, INT4/NF4) and conservative GPU VRAM budgeting",
  "domain": "llm-agents",
  "subdomain": "Fine-tuning and model adaptation",
  "tags": [
    "quantization",
    "vram-budget",
    "gradient-checkpointing",
    "gradient-accumulation",
    "bf16",
    "int4-nf4"
  ],
  "aliases": [
    "GPU memory estimation",
    "FP32 FP16 BF16 INT8 INT4",
    "CUDA VRAM memory budgeting",
    "QAT vs PTQ"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-peft-lora",
    "math-stable-numerics"
  ],
  "related_entries": [
    "llm-peft-lora",
    "llm-inference-selection",
    "agent-memory-architectures"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
      "url": "https://arxiv.org/abs/2305.14314",
      "version": "arXiv:2305.14314 (NeurIPS 2023)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "4-bit NF4 weight quantization, memory breakdown of base weights, optimizer states and activations."
      ],
      "reuse": "Original summary and local PyTorch quantization/gradient-accumulation check; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU (3.68 GiB VRAM); PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic quantization-error, VRAM-estimator and gradient-accumulation fixture."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative symmetric INT8 quantization error, conservative VRAM estimator (showing 7B full fine-tuning exceeds 4GB RTX 3050), and exact gradient-accumulation equivalence executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Quantization (FP16, BF16, INT8, INT4/NF4) and conservative GPU VRAM budgeting

## Summary

Estimate total GPU VRAM conservatively across weights, gradients, optimizer states, activations, KV cache, and allocator overhead before launching training or inference—using BF16/FP16, INT8/INT4/NF4 quantization, gradient checkpointing, gradient accumulation, and CPU offloading to stay safely within hardware limits (such as 4GB RTX 3050 VRAM).

## Definition and memory accounting

- **Numeric precisions:** **FP32** (4 B/param), **FP16** (2 B, narrow exponent range → needs loss scaling), **BF16** (2 B, FP32 dynamic range → preferred on Ampere+ GPUs), **INT8** (1 B), **INT4 / NF4** (0.5 B + small blockwise scale overhead). **PTQ** (Post-Training Quantization) quantizes after training; **QAT** (Quantization-Aware Training) simulates rounding during training for lower accuracy drop.
- **Training memory breakdown (rule of thumb for AdamW full fine-tuning of \(N\) params):**
  - Weights (FP16/BF16): \(2N\) bytes; FP32 master weights: \(4N\) bytes; Gradients: \(2N\)–\(4N\) bytes; AdamW 1st + 2nd moments (FP32): \(8N\) bytes → **~16–18 bytes per trainable parameter** *before* activations and CUDA context (~0.3–0.5 GiB)!
  - **4GB RTX 3050 reality check:** A 7B model needs ~14 GB just for FP16 weights and >110 GB for full AdamW fine-tuning; even in 4-bit (~3.5 GB weights alone), KV cache + activations exceed 3.68 GiB usable VRAM. Never claim a model fits 4GB VRAM without summing *all* components!
- **Memory reduction levers:** **Gradient checkpointing** recomputes activations during backward (cuts activation RAM dramatically for ~25–30% extra compute). **Gradient accumulation** sums micro-batch gradients over \(K\) steps to match effective batch size \(K \cdot B_{\text{micro}}\) at \(1/K\) activation memory. **CPU offloading** moves optimizer states or inactive layers to host RAM at PCIe transfer cost.
- **Disambiguation:** GPU/CUDA **memory** (VRAM bytes) is completely distinct from **Agent Memory** (`agent-memory-architectures`).

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying symmetric INT8 quantization error, conservative VRAM estimation, and exact gradient-accumulation equivalence:

```python
import os
import torch
from torch import nn

torch.manual_seed(31)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

# 1. Symmetric per-tensor INT8 quantization & dequantization error check
w = torch.randn(64, 64, device=device)
scale = w.abs().max() / 127.0
q_int8 = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
w_deq = q_int8.float() * scale
max_err = float((w - w_deq).abs().max().item())
assert max_err <= float(scale.item()) * 0.501

# 2. Conservative VRAM estimator (GiB)
def estimate_training_gib(params_b, bytes_per_param=16.0, act_gib=1.0, overhead_gib=0.5):
    return (params_b * 1e9 * bytes_per_param) / (1024 ** 3) + act_gib + overhead_gib

assert estimate_training_gib(7.0, 16.0) > 100.0  # 7B full AdamW never fits 4GB VRAM!
assert estimate_training_gib(0.05, 16.0, act_gib=0.5) < 3.5

# 3. Exact gradient accumulation (2 micro-batches of 4 == 1 batch of 8)
x = torch.randn(8, 16, device=device)
y = torch.randn(8, 4, device=device)
m1 = nn.Linear(16, 4).to(device)
m2 = nn.Linear(16, 4).to(device)
m2.load_state_dict(m1.state_dict())

nn.functional.mse_loss(m1(x), y).backward()
for i in range(2):
    loss_micro = nn.functional.mse_loss(m2(x[i*4:(i+1)*4]), y[i*4:(i+1)*4]) / 2.0
    loss_micro.backward()
torch.testing.assert_close(m1.weight.grad, m2.weight.grad, rtol=1e-5, atol=1e-5)
```

## Validation

Measure actual peak VRAM with `torch.cuda.max_memory_allocated()` on target sequence lengths and verify quantized model accuracy against FP16/FP32 baselines.

## References

- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — arXiv:2305.14314 (NeurIPS 2023); accessed 2026-12-22.

## Related knowledge entries

- `llm-peft-lora`
- `llm-inference-selection`
- `agent-memory-architectures`
