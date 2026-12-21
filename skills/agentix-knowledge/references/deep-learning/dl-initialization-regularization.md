---
{
  "id": "dl-initialization-regularization",
  "title": "Initialization, normalization and regularization",
  "domain": "deep-learning",
  "subdomain": "Regularization",
  "tags": [
    "initialization",
    "normalization",
    "dropout",
    "regularization"
  ],
  "aliases": [
    "weight initialization",
    "batch normalization",
    "dropout"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "dl-mlp-backprop"
  ],
  "related_entries": [
    "stats-probability",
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
      "title": "torch.nn.init — PyTorch 2.9 documentation — Xavier and Kaiming initialization",
      "url": "https://docs.pytorch.org/docs/2.9/nn.init.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Fan-dependent initialization and activation gain."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "BatchNorm1d — PyTorch 2.9 documentation — Formula and running-statistic semantics",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm1d.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Training/evaluation statistics and normalization parameters."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Dropout — PyTorch 2.9 documentation — Training scaling and evaluation identity",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Dropout.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Inverted dropout behavior."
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

# Initialization, normalization and regularization

## Summary

Choose initialization for the activation and fan geometry, then verify normalization and regularization behavior in training and inference modes.

## Problem, notation and mechanism

For a ReLU layer with input fan-in d, Kaiming initialization uses variance approximately \(2/d\) under its signal-propagation assumptions. Xavier scaling uses both input and output fan sizes for suitable activations. These heuristics reduce early scale problems but do not prove trainability.

Batch normalization applies learned scale \(\gamma\) and offset \(\beta\) to \((x-\mu)/\sqrt{v+\epsilon}\), using batch statistics during training and typically running statistics at evaluation. Layer normalization instead normalizes selected feature axes per example. Inverted dropout keeps a unit with probability \(1-p\) and scales surviving values by \(1/(1-p)\), preserving its expectation during training; evaluation is the identity.

## Implementation and decision guidance

Choose fan conventions consistently with matrix orientation and initialize before optimizer state exists. For tiny or nonstationary batches, consider normalization that does not rely on running batch estimates. Check train/eval explicitly. The fixture verifies initialization finiteness, the normalized training-batch mean, frozen running statistics in evaluation, and dropout scaling. Compare regularization strength using held-out metrics.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
w=torch.empty(64,16,device=device);nn.init.kaiming_normal_(w,nonlinearity="relu")
assert torch.isfinite(w).all() and w.std().item()>0
bn=nn.BatchNorm1d(2,affine=False,momentum=1.).to(device)
x=torch.tensor([[1.,2.],[3.,6.],[5.,10.]],device=device)
z=bn(x);torch.testing.assert_close(z.mean(0),torch.zeros(2,device=device),rtol=1e-5,atol=1e-6)
mean=bn.running_mean.clone();bn.eval();bn(x+100)
torch.testing.assert_close(bn.running_mean,mean)
d=nn.Dropout(.5).to(device);ones=torch.ones(100,device=device)
out=d(ones);assert ((out==0)|(out==2)).all()
d.eval();torch.testing.assert_close(d(ones),ones)
```

## Common mistakes, failure modes and limitations

Normalization may obscure data scale mistakes rather than fix them. Small batches make running estimates noisy. Leaving dropout active at inference changes predictions. Weight decay and dropout regularize different mechanisms; neither replaces leakage control or sufficient data.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [torch.nn.init — PyTorch 2.9 documentation — Xavier and Kaiming initialization](https://docs.pytorch.org/docs/2.9/nn.init.html) — 2.9 documentation; accessed 2026-12-21.
- [BatchNorm1d — PyTorch 2.9 documentation — Formula and running-statistic semantics](https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm1d.html) — 2.9 documentation; accessed 2026-12-21.
- [Dropout — PyTorch 2.9 documentation — Training scaling and evaluation identity](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Dropout.html) — 2.9 documentation; accessed 2026-12-21.
