---
{
  "id": "dl-training-diagnostics",
  "title": "Training diagnostics and numerical debugging",
  "domain": "deep-learning",
  "subdomain": "Loss functions",
  "tags": [
    "training-debugging",
    "nan",
    "gradient-clipping",
    "loss"
  ],
  "aliases": [
    "training diagnostics",
    "NaN loss",
    "exploding gradients"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-stable-numerics",
    "dl-tensors-autograd",
    "dl-training-loops"
  ],
  "related_entries": [
    "math-stable-numerics",
    "dl-tensors-autograd",
    "dl-training-loops"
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
      "title": "Autograd mechanics — PyTorch 2.9 documentation — Division by zero; gradient modes",
      "url": "https://docs.pytorch.org/docs/2.9/notes/autograd.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Invalid graph operations can affect backward even after masking."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "torch.nn.utils.clip_grad_norm_ — PyTorch 2.9 documentation — Global norm and error_if_nonfinite",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.clip_grad_norm_.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Clipping changes gradients and can reject nonfinite norms."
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

# Training diagnostics and numerical debugging

## Summary

Locate the first invalid value and verify loss/target contracts before changing optimization hyperparameters.

## Problem, notation and mechanism

Let g collect all parameter gradients and c be a positive clipping limit. Global norm clipping replaces g by approximately \(g\min(1,c/\|g\|_2)\). This bounds a gradient norm; it does not repair a nonfinite derivative or guarantee bounded optimizer updates when optimizer state is involved.

Stable loss implementations avoid separately computing unstable probabilities and logarithms. For logits z and class index y, cross-entropy is \(\operatorname{logsumexp}(z)-z_y\). Finite forward output does not imply a finite backward path: masking after division by zero can leave invalid graph operations. Inspect inputs, activations, loss, gradients and optimizer state in that order.

## Implementation and decision guidance

First validate target dtype/range, output shape and loss reduction. Overfit a tiny batch with augmentation disabled, then compare analytical or finite-difference gradients for a small subproblem. Record gradient norms and learning rate; lower the rate only after checking the graph. The fixture checks extreme-logit loss, analytical gradient, finite norm clipping and deliberate rejection of a nonfinite gradient.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
z=torch.tensor([[1000.,-1000.]],device=device,requires_grad=True)
loss=F.cross_entropy(z,torch.tensor([1],device=device));loss.backward()
assert torch.isfinite(loss) and abs(loss.item()-2000.)<1e-4
torch.testing.assert_close(z.grad,torch.tensor([[1.,-1.]],device=device))
p=nn.Parameter(torch.zeros(2,device=device));p.grad=torch.tensor([3.,4.],device=device)
old=nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
assert abs(old.item()-5.)<1e-5 and p.grad.norm().item()<=1.00001
p.grad=torch.tensor([float("nan"),0.],device=device)
try:nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
except RuntimeError:pass
else:raise AssertionError('Nonfinite gradient was accepted')
```

## Common mistakes, failure modes and limitations

Do not replace NaNs with zeros and claim training is fixed. Clipping after an optimizer step is too late. Mixed precision needs scale-aware ordering, including unscaling before gradient clipping. Debugging changes should be isolated so the cause of improvement remains attributable.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Autograd mechanics — PyTorch 2.9 documentation — Division by zero; gradient modes](https://docs.pytorch.org/docs/2.9/notes/autograd.html) — 2.9 documentation; accessed 2026-12-21.
- [torch.nn.utils.clip_grad_norm_ — PyTorch 2.9 documentation — Global norm and error_if_nonfinite](https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.clip_grad_norm_.html) — 2.9 documentation; accessed 2026-12-21.
