---
{
  "id": "dl-tensors-autograd",
  "title": "PyTorch tensors, autograd and device management",
  "domain": "deep-learning",
  "subdomain": "PyTorch",
  "tags": [
    "pytorch",
    "tensors",
    "autograd",
    "cuda"
  ],
  "aliases": [
    "PyTorch tensors",
    "autograd",
    "device management"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-calculus-backprop",
    "dl-mlp-backprop"
  ],
  "related_entries": [
    "math-calculus-backprop",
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
      "title": "Autograd mechanics — PyTorch 2.9 documentation — Grad modes; in-place operations; reverse graph",
      "url": "https://docs.pytorch.org/docs/2.9/notes/autograd.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Leaf gradient accumulation, inference/eval distinction and storage concerns."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "CUDA semantics — PyTorch 2.9 documentation — Device operations; asynchronous execution",
      "url": "https://docs.pytorch.org/docs/2.9/notes/cuda.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Device placement, transfers and timing synchronization."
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

# PyTorch tensors, autograd and device management

## Summary

Keep dtype, shape, device and gradient ownership explicit when moving a computation between CPU and CUDA.

## Problem, notation and mechanism

A tensor carries shape, dtype, device and storage layout; those properties affect valid operations independently of its numerical values. If scalar loss L depends on leaf tensor x, autograd accumulates \(\partial L/\partial x\) in x.grad after backward. A tensor view may share storage; a detached tensor stops gradient history but can still share storage. Clone when independent mutable storage is required.

Reverse-mode differentiation records executed operations. No-grad and inference contexts control graph recording; eval changes module behavior and does not itself disable gradients. CUDA operations are normally asynchronous with respect to the host, so timing requires synchronization or device events. Moving a model does not automatically move its input or an unrelated tensor created later.

## Implementation and decision guidance

Create or move all operands to a chosen device, check dtypes before arithmetic, and move the model before constructing its optimizer. Check torch.cuda.is_available before requesting CUDA; retain a CPU path. Avoid hidden host-device transfers in a training loop. The fixture verifies an analytical derivative, gradient accumulation/reset, detached cloning and the selected device.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
x=torch.tensor([1.,2.,3.],device=device,requires_grad=True)
(x.square().sum()).backward();torch.testing.assert_close(x.grad,2*x.detach())
(x.square().sum()).backward();torch.testing.assert_close(x.grad,4*x.detach())
x.grad=None
(x.sum()).backward();torch.testing.assert_close(x.grad,torch.ones_like(x))
y=x.detach().clone();y.add_(10)
torch.testing.assert_close(x.detach(),torch.tensor([1.,2.,3.],device=device))
with torch.inference_mode():z=x*2
assert not z.requires_grad and z.device.type==device.type
```

## Common mistakes, failure modes and limitations

Calling item or transferring to CPU inside every step can synchronize execution. Non-leaf gradients are not retained by default. In-place edits may invalidate values saved for backward. A CUDA build alone does not supply a working system driver; exact reproducibility across devices is not guaranteed.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Autograd mechanics — PyTorch 2.9 documentation — Grad modes; in-place operations; reverse graph](https://docs.pytorch.org/docs/2.9/notes/autograd.html) — 2.9 documentation; accessed 2026-12-21.
- [CUDA semantics — PyTorch 2.9 documentation — Device operations; asynchronous execution](https://docs.pytorch.org/docs/2.9/notes/cuda.html) — 2.9 documentation; accessed 2026-12-21.
