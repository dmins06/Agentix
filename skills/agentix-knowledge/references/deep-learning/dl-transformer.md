---
{
  "id": "dl-transformer",
  "title": "Transformer architecture and sequence masks",
  "domain": "deep-learning",
  "subdomain": "Transformer",
  "tags": [
    "transformer",
    "positional-encoding",
    "encoder-decoder"
  ],
  "aliases": [
    "Transformer architecture",
    "encoder decoder transformer"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-attention",
    "dl-mlp-backprop"
  ],
  "related_entries": [
    "dl-attention",
    "dl-mlp-backprop"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Transformer — PyTorch 2.9 documentation — Architecture parameters, forward masks and shape contract",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Transformer.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Reference encoder/decoder structure, normalization order and blocking masks."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic local data; no dataset downloads."
  ],
  "verification_notes": "Listed source sections manually reviewed; authored example assertions passed separately on CPU and CUDA. Representative behavior only; no cross-device bitwise, universal correctness or human acceptance claim.",
  "promotion_approval": "User Phase 2.4 brief authorizes scoped reviewed entries; human acceptance remains pending."
}
---

# Transformer architecture and sequence masks

## Summary

Combine multihead attention, positional information, feed-forward blocks, residual paths and normalization without leaking future targets.

## Problem, notation and mechanism

A Transformer block combines attention with a positionwise feed-forward function \(\operatorname{FFN}(x)=W_2\phi(W_1x+b_1)+b_2\). Residual paths add a sublayer update to its input; layer normalization controls feature-scale statistics. Multiple attention heads use separate projections and concatenate outputs. A model dimension must be compatible with the number of heads in the reference implementation.

An encoder contextualizes source tokens; a decoder uses masked self-attention and cross-attention to source representations. Positional information distinguishes sequence order because unmasked self-attention alone is permutation equivariant. Autoregressive training supplies shifted targets and a causal mask. Merely choosing a decoder class does not establish causal correctness.

## Implementation and decision guidance

Define batch/time/feature layout, source padding, target padding and causal visibility explicitly. Add embeddings and positional information outside the reference nn.Transformer, which does not provide them for you. Select pre-norm or post-norm deliberately. The fixture adds simple position vectors, uses a target causal mask, and asserts that perturbing the last target cannot change earlier outputs in eval mode.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
m=nn.Transformer(d_model=8,nhead=2,num_encoder_layers=1,num_decoder_layers=1,dim_feedforward=16,dropout=0.,batch_first=True).to(device).eval()
src=torch.randn(2,3,8,device=device)+torch.arange(3,device=device)[None,:,None]/10
tgt=torch.randn(2,4,8,device=device)+torch.arange(4,device=device)[None,:,None]/10
mask=nn.Transformer.generate_square_subsequent_mask(4,device=device)
with torch.no_grad():
 a=m(src,tgt,tgt_mask=mask)
 t2=tgt.clone();t2[:,-1,0]+=20
 b2=m(src,t2,tgt_mask=mask)
assert a.shape==(2,4,8) and torch.isfinite(a).all()
torch.testing.assert_close(a[:,:-1],b2[:,:-1],rtol=1e-5,atol=1e-6)
```

## Common mistakes, failure modes and limitations

Passing unshifted ground-truth targets leaks the answer. Mask Boolean semantics differ between nn.Transformer and functional attention. Dropout can invalidate repeated-output comparisons in training mode. This small architecture check does not validate tokenizer design, generation caches, large-model scaling or task quality.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Transformer — PyTorch 2.9 documentation — Architecture parameters, forward masks and shape contract](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Transformer.html) — 2.9 documentation; accessed 2026-12-21.
