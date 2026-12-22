---
{
  "id": "llm-peft-lora",
  "title": "Fine-tuning and PEFT: SFT, LoRA, QLoRA, adapter merging and versioning",
  "domain": "llm-agents",
  "subdomain": "Fine-tuning and model adaptation",
  "tags": [
    "fine-tuning",
    "peft",
    "lora",
    "qlora",
    "adapters",
    "catastrophic-forgetting"
  ],
  "aliases": [
    "LoRA vs QLoRA",
    "low-rank adaptation",
    "adapter merging and versioning",
    "prefix prompt tuning"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-training-alignment",
    "math-svd-pca"
  ],
  "related_entries": [
    "llm-training-alignment",
    "llm-quantization-memory",
    "math-svd-pca"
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
      "title": "LoRA: Low-Rank Adaptation of Large Language Models",
      "url": "https://arxiv.org/abs/2106.09685",
      "version": "arXiv:2106.09685 (ICLR 2022)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Frozen base weight W0 augmented by trainable low-rank update (alpha/r) * B @ A with zero-initialized B and lossless post-training merge."
      ],
      "reuse": "Original summary and local PyTorch LoRA fixture; no paper redistributed."
    },
    {
      "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
      "url": "https://arxiv.org/abs/2305.14314",
      "version": "arXiv:2305.14314 (NeurIPS 2023)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "4-bit NormalFloat (NF4) frozen base weights, double quantization and paged optimizers enabling low-VRAM adapter fine-tuning."
      ],
      "reuse": "Original summary only; no paper redistributed."
    },
    {
      "title": "PEFT — Hugging Face Documentation",
      "url": "https://huggingface.co/docs/peft/index",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "PEFT families (LoRA, prefix/prompt tuning, adapters), target_modules selection and adapter checkpoint management."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; lightweight synthetic LoRA layer equivalence and parameter count check."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative LoRA frozen-base gradient isolation, parameter reduction, synthetic training step, and exact merged-weight forward equivalence executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Fine-tuning and PEFT: SFT, LoRA, QLoRA, adapter merging and versioning

## Summary

Adapt pretrained LLMs efficiently with Parameter-Efficient Fine-Tuning (PEFT)—primarily **LoRA** and 4-bit **QLoRA**—freezing base weights to cut optimizer-state memory and mitigate catastrophic forgetting while keeping adapters modular, versioned, and mergeable into base weights for zero-overhead inference.

## Definition and mathematical foundations

- **Full fine-tuning vs PEFT:** Full fine-tuning updates all \(N\) parameters (high optimizer VRAM and higher risk of catastrophic forgetting on small datasets). **PEFT** freezes base weights \(W_0\) and trains a tiny fraction (<1–5%) of parameters (adapters, prefix/prompt tuning, or LoRA).
- **LoRA (Low-Rank Adaptation):** Constrains weight update \(\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\) to rank \(r \ll \min(d_{\text{in}}, d_{\text{out}})\):
\[
h = W_0 x + \frac{\alpha}{r} B A x, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r},
\]
with \(A\) random Gaussian and \(B = 0\) at init so \(\Delta W = 0\) initially. Trainable parameters drop from \(d_{\text{in}} d_{\text{out}}\) to \(r(d_{\text{in}} + d_{\text{out}})\). After training, merging \(W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A\) eliminates all adapter inference latency!
- **QLoRA:** Quantizes frozen \(W_0\) to 4-bit NormalFloat (NF4) with double quantization while training BF16/FP16 LoRA adapters, slashing base-weight memory ~4× (dequantizing on the fly during forward/backward).
- **Target modules & versioning:** Applying LoRA to both attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP projections typically outperforms `q_proj`/`v_proj` alone. Version every adapter with exact `(base_model_id, base_rev, rank, alpha, target_modules, dataset_hash)`.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying LoRA frozen base isolation, parameter reduction, a synthetic gradient update, and exact forward equivalence after merging \(W_0 + \frac{\alpha}{r} B A\):

```python
import os
import torch
from torch import nn

torch.manual_seed(29)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class LoRALinear(nn.Module):
    def __init__(self, d_in, d_out, r=4, alpha=8.0):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=True)
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.05)
        self.B = nn.Parameter(torch.zeros(d_out, r))  # zero-init -> exact base at step 0
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.B @ self.A) * self.scale

layer = LoRALinear(64, 64, r=4, alpha=8.0).to(device)
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in layer.parameters() if not p.requires_grad)
assert trainable == 512 and frozen == 4160 and trainable < 0.15 * frozen

x = torch.randn(4, 64, device=device)
y = torch.randn(4, 64, device=device)
# At init (B=0), LoRA output equals base output exactly
torch.testing.assert_close(layer(x), layer.base(x))

opt = torch.optim.AdamW([layer.A, layer.B], lr=1e-2)
opt.zero_grad()
loss = nn.functional.mse_loss(layer(x), y)
loss.backward()
assert layer.base.weight.grad is None and layer.B.grad is not None
opt.step()

# Post-update merged weight produces identical output to unmerged LoRA forward pass
with torch.inference_mode():
    unmerged = layer(x)
    merged = nn.functional.linear(x, layer.merged_weight(), layer.base.bias)
torch.testing.assert_close(unmerged, merged, rtol=1e-5, atol=1e-5)
```

## Validation

Always evaluate before-and-after SFT/LoRA on both target tasks and general regression benchmarks to detect catastrophic forgetting, and verify merged-vs-unmerged numerical equivalence.

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — arXiv:2106.09685 (ICLR 2022); accessed 2026-12-22.
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — arXiv:2305.14314 (NeurIPS 2023); accessed 2026-12-22.
- [PEFT — Hugging Face Documentation](https://huggingface.co/docs/peft/index) — latest accessed 2026-12-22.

## Related knowledge entries

- `llm-training-alignment`
- `llm-quantization-memory`
- `math-svd-pca`
