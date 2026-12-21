---
{
  "id": "dl-convolution",
  "title": "CNN convolution, padding, stride and pooling",
  "domain": "deep-learning",
  "subdomain": "CNN",
  "tags": [
    "cnn",
    "convolution",
    "pooling",
    "padding",
    "stride"
  ],
  "aliases": [
    "CNN convolution",
    "convolution shape"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-linear-maps",
    "dl-mlp-backprop"
  ],
  "related_entries": [
    "math-linear-maps",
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
      "title": "MaxPool2d — PyTorch 2.9 documentation — Window definition and shapes",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.MaxPool2d.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Local maximum pooling and output shape."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Conv2d — PyTorch 2.9 documentation — Cross-correlation, parameters and output shape",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv2d.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Weight sharing, layout and convolution dimension formula."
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

# CNN convolution, padding, stride and pooling

## Summary

Track convolution shapes and receptive fields explicitly and validate spatial operations against hand-computed windows.

## Problem, notation and mechanism

For input height H, symmetric padding p, kernel width k, dilation d and stride s, output height is \(\lfloor(H+2p-d(k-1)-1)/s+1\rfloor\); the width follows the same rule. PyTorch Conv2d computes cross-correlation, sharing weights across spatial positions and summing input channels. Its usual tensor layout is batch, channels, height, width.

Pooling aggregates a local window without learning a filter; max pooling selects the largest response, while average pooling summarizes it. Striding reduces spatial resolution and may discard fine features. Stacking filters and nonlinearities expands effective receptive fields; padding controls edge treatment and can introduce boundary artifacts.

## Implementation and decision guidance

Write expected dimensions before constructing the network. Choose channel counts and kernel size for the task, and preserve meaningful spatial axes. Test one known filter on a small image, then check gradient shape and finiteness. The fixture uses an all-one 2x2 filter whose four sums are known exactly, followed by max pooling; it also verifies padded stride arithmetic. The existing CNN seed covers a broader task-level checklist.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
x=torch.arange(1.,10.,device=device).reshape(1,1,3,3).requires_grad_()
c=nn.Conv2d(1,1,2,bias=False).to(device)
with torch.no_grad():c.weight.fill_(1.)
y=c(x)
torch.testing.assert_close(y,torch.tensor([[[[12.,16.],[24.,28.]]]],device=device),rtol=1e-6,atol=1e-6)
assert F.max_pool2d(y,2).item()==28.
y.sum().backward();assert x.grad.shape==x.shape and torch.isfinite(x.grad).all()
z=nn.Conv2d(1,2,3,stride=2,padding=1).to(device)(x.detach())
assert z.shape==(1,2,2,2)
```

## Common mistakes, failure modes and limitations

Confusing NHWC with NCHW may pass some dimensions while mixing semantics. Flattening a spatial representation too early can destroy useful structure. Pooling is not exact translation invariance. GPU kernels and precision may change numerical tolerances; the example does not establish image-classification quality.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [MaxPool2d — PyTorch 2.9 documentation — Window definition and shapes](https://docs.pytorch.org/docs/2.9/generated/torch.nn.MaxPool2d.html) — 2.9 documentation; accessed 2026-12-21.
- [Conv2d — PyTorch 2.9 documentation — Cross-correlation, parameters and output shape](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv2d.html) — 2.9 documentation; accessed 2026-12-21.
