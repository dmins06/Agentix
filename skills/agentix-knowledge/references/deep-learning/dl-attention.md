---
{
  "id": "dl-attention",
  "title": "Attention and self-attention mechanisms",
  "domain": "deep-learning",
  "subdomain": "Attention",
  "tags": [
    "attention",
    "self-attention",
    "causal-mask"
  ],
  "aliases": [
    "self attention",
    "scaled dot product attention"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-stable-numerics",
    "math-linear-maps"
  ],
  "related_entries": [
    "math-stable-numerics",
    "math-linear-maps"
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
      "title": "torch.nn.functional.scaled_dot_product_attention — PyTorch 2.9 documentation — Equivalent computation, mask and dropout warnings",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Scaled score equation, Boolean allowed mask and explicit evaluation dropout."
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

# Attention and self-attention mechanisms

## Summary

Compute content-dependent weighted values with explicit query/key dimensions, masking semantics and evaluation dropout behavior.

## Problem, notation and mechanism

Let Q contain query vectors, K key vectors, V value vectors and \(d_k\) the query/key dimension. Attention is \(A=\operatorname{softmax}(QK^T/\sqrt{d_k}+M)\), followed by output AV. The additive mask M is zero for permitted interactions and negative infinity for blocked ones. Row normalization makes each output a weighted mixture of visible values. Self-attention derives all three from the same sequence; cross-attention uses a different source for keys and values.

Scaling tempers dot-product magnitude as dimension grows. Causal masking excludes future positions, while padding masks exclude absent tokens. These restrictions solve different problems. Dense attention requires quadratic score storage in sequence length unless a backend avoids materializing it; efficient implementations still must preserve the intended mask.

## Implementation and decision guidance

Assert shape compatibility and define allowed positions before choosing an API. For PyTorch scaled_dot_product_attention, a Boolean True means allowed; this differs from some module masks. Set dropout_p=0 explicitly during evaluation. The fixture compares the fused API to a direct masked softmax and tests that changing a future value cannot affect the first output.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
import math
q=torch.randn(1,1,3,4,device=device);k=torch.randn_like(q);v=torch.randn_like(q)
allowed=torch.ones(3,3,dtype=torch.bool,device=device).tril()
scores=(q@k.transpose(-2,-1))/math.sqrt(4)
expected=scores.masked_fill(~allowed,float("-inf")).softmax(-1)@v
actual=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
v2=v.clone();v2[:,:,2]+=100
changed=F.scaled_dot_product_attention(q,k,v2,is_causal=True,dropout_p=0.)
torch.testing.assert_close(actual[:,:,0],changed[:,:,0],rtol=1e-5,atol=1e-6)
```

## Common mistakes, failure modes and limitations

A transposed softmax axis, reversed Boolean mask or forgotten scaling changes the model. A fully masked row needs a deliberate policy; naive softmax of all negative infinity is undefined. Attention weights alone are not a causal explanation of a prediction.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [torch.nn.functional.scaled_dot_product_attention — PyTorch 2.9 documentation — Equivalent computation, mask and dropout warnings](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) — 2.9 documentation; accessed 2026-12-21.
