---
{
  "id": "llm-architecture-scaling",
  "title": "LLM architecture: causal GQA/MQA, RMSNorm, RoPE, ALiBi and Mixture of Experts",
  "domain": "llm-agents",
  "subdomain": "Large language models",
  "tags": [
    "llm-architecture",
    "gqa",
    "rope",
    "rmsnorm",
    "moe",
    "causal-attention"
  ],
  "aliases": [
    "Multi-Query and Grouped-Query Attention",
    "Rotary Positional Embeddings RoPE",
    "Mixture of Experts MoE",
    "dense vs sparse LLM"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-transformer",
    "dl-attention",
    "nlp-pretrained-transformers"
  ],
  "related_entries": [
    "dl-transformer",
    "llm-inference-selection",
    "llm-tokenization"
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
      "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding",
      "url": "https://arxiv.org/abs/2104.09864",
      "version": "arXiv:2104.09864 (Neurocomputing 2024)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Relative position encoding via 2D rotation matrices applied to Query and Key vectors."
      ],
      "reuse": "Original summary and local PyTorch example; no paper redistributed."
    },
    {
      "title": "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
      "url": "https://arxiv.org/abs/2305.13245",
      "version": "arXiv:2305.13245 (EMNLP 2023)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Sharing Key/Value heads across query head groups cuts KV-cache memory bandwidth while preserving near-MHA quality."
      ],
      "reuse": "Original summary and local PyTorch example; no paper redistributed."
    },
    {
      "title": "Mixtral of Experts",
      "url": "https://arxiv.org/abs/2401.04088",
      "version": "arXiv:2401.04088v1 (2024)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Sparse top-k router Mixture-of-Experts FFN decoupling total parameter capacity from active per-token FLOPs."
      ],
      "reuse": "Original summary only; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; lightweight synthetic RMSNorm, RoPE and GQA fixture."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative RMSNorm, norm-preserving 2D RoPE rotation, and causal Grouped-Query Attention (GQA) forward pass executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# LLM architecture: causal GQA/MQA, RMSNorm, RoPE, ALiBi and Mixture of Experts

## Summary

Modern decoder-only LLMs pair pre-norm **RMSNorm**, **Rotary Positional Embeddings (RoPE)**, **Grouped-Query Attention (GQA)** to shrink KV-cache memory, gated SwiGLU FFNs, and optional sparse **Mixture of Experts (MoE)** routing to scale parameter capacity faster than per-token FLOPs.

## Definition and mathematical foundations

- **Autoregressive language modeling:** Predicts \(P_\theta(x_t \mid x_{<t})\) with causal attention masks (`dl-transformer`).
- **MHA vs MQA vs GQA:** Standard Multi-Head Attention uses \(H\) query, key, and value heads. Multi-Query Attention (MQA) shares 1 K/V head across all \(H\) query heads (smallest KV cache, slight quality loss). **Grouped-Query Attention (GQA)** uses \(G\) K/V heads (\(1 < G < H\)) shared across \(H/G\) query groups, reducing KV-cache size by \(H/G\) with near-MHA quality.
- **RMSNorm:** Drops mean-centering from LayerNorm: \(\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \varepsilon}} \odot \gamma\).
- **RoPE & ALiBi:** **RoPE** rotates adjacent \((q_{2i}, q_{2i+1})\) pairs by angle \(m \theta_i\) at position \(m\), preserving vector norms while making \(q_m^T k_n\) depend only on relative distance \(m - n\). **ALiBi** adds a linear negative distance bias \(-m_h |i - j|\) to attention logits without positional embeddings.
- **Dense vs Sparse MoE:** Replaces each dense FFN with \(E\) experts and a learned router activating top-\(k\) experts per token (`y = sum_{i in TopK} g_i(x) FFN_i(x)`). MoE reduces active FLOPs per token, **but all \(E\) experts still reside in GPU/system memory** (requiring high VRAM despite fast inference).

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying RMSNorm, norm-preserving RoPE rotation, and causal Grouped-Query Attention (4 Q heads sharing 2 KV heads):

```python
import os
import torch
from torch import nn

torch.manual_seed(13)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

def apply_rope(x):
    # x: (B, H, T, D) with even D; 2D rotation preserves L2 norm
    T, D = x.shape[2], x.shape[3]
    pos = torch.arange(T, device=x.device, dtype=x.dtype)[:, None]
    freqs = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D))
    angles = pos * freqs
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

# Verify RMSNorm unit RMS and RoPE norm invariance
h = torch.randn(2, 4, 6, 8, device=device)
hn = rms_norm(h)
torch.testing.assert_close(hn.pow(2).mean(dim=-1), torch.ones(2, 4, 6, device=device), rtol=1e-4, atol=1e-4)
hr = apply_rope(h)
torch.testing.assert_close(hr.norm(dim=-1), h.norm(dim=-1), rtol=1e-5, atol=1e-5)

# Causal GQA: 4 Q heads, 2 KV heads (2x KV cache reduction)
q = apply_rope(torch.randn(2, 4, 6, 8, device=device))
k = apply_rope(torch.randn(2, 2, 6, 8, device=device)).repeat_interleave(2, dim=1)
v = torch.randn(2, 2, 6, 8, device=device).repeat_interleave(2, dim=1)
out = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
assert out.shape == (2, 4, 6, 8) and torch.isfinite(out).all()
```

## Validation

Verify RoPE norm invariance, relative-offset dot-product invariance, causal mask future-independence, and KV-head sharing ratios.

## References

- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — arXiv:2104.09864; accessed 2026-12-22.
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) — arXiv:2305.13245 (EMNLP 2023); accessed 2026-12-22.
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) — arXiv:2401.04088v1 (2024); accessed 2026-12-22.

## Related knowledge entries

- `dl-transformer`
- `llm-inference-selection`
- `llm-tokenization`
