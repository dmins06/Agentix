---
{
  "id": "dl-mlp-backprop",
  "title": "MLP forward propagation and backpropagation",
  "domain": "deep-learning",
  "subdomain": "MLP",
  "tags": [
    "mlp",
    "backpropagation",
    "gradients"
  ],
  "aliases": [
    "MLP",
    "multilayer perceptron"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-calculus-backprop",
    "ml-learning-foundations"
  ],
  "related_entries": [
    "math-calculus-backprop",
    "ml-learning-foundations"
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
      "title": "Linear — PyTorch 2.9 documentation — Affine definition and weight/input shapes",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Linear layer orientation and shape contract."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Autograd mechanics — PyTorch 2.9 documentation — Reverse graph and gradient accumulation",
      "url": "https://docs.pytorch.org/docs/2.9/notes/autograd.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Executed computation graph and reverse chain rule."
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

# MLP forward propagation and backpropagation

## Summary

Compose affine layers and nonlinearities, verify reverse-mode gradients and distinguish optimization success from generalization.

## Problem, notation and mechanism

Let a row-batch input X have d features, first-layer weights \(W_1\), bias \(b_1\), activation \(\phi\), and second-layer parameters \(W_2,b_2\). An MLP computes \(H=\phi(XW_1^T+b_1)\) and \(Y=HW_2^T+b_2\). Without nonlinear activations the composition remains affine regardless of depth. A scalar loss connects the output to the training target.

Backpropagation applies the chain rule in reverse order, accumulating contributions when a parameter influences multiple paths. It computes gradients of the executed operations; it does not choose an optimizer or guarantee convergence. PyTorch stores Linear weights as output-by-input. Gradients accumulate in parameter buffers until cleared.

## Implementation and decision guidance

Check batch and feature dimensions first. Choose output/loss together: unnormalized class logits with cross-entropy, or a real output with an appropriate regression loss. Start with a tiny deterministic batch. The fixture compares an affine squared-loss gradient with an analytical result, then verifies that a nonlinear network can reduce a small regression loss. Use a separate validation set for actual model selection.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
x=torch.tensor([[1.,2.],[3.,4.]],device=device,dtype=torch.float64)
w=torch.tensor([[.2,-.1]],device=device,dtype=torch.float64,requires_grad=True)
y=x@w.T;loss=(y*y).mean();loss.backward()
torch.testing.assert_close(w.grad,2*y.T@x/len(x),rtol=1e-10,atol=1e-10)
m=nn.Sequential(nn.Linear(1,8),nn.Tanh(),nn.Linear(8,1)).to(device)
a=torch.linspace(-1,1,20,device=device).reshape(-1,1);target=2*a
opt=torch.optim.SGD(m.parameters(),lr=.08)
initial=F.mse_loss(m(a),target).item()
for _ in range(100):
 opt.zero_grad(set_to_none=True);loss=F.mse_loss(m(a),target);loss.backward();opt.step()
assert F.mse_loss(m(a),target).item() < initial*.1
assert m(a).shape==target.shape
```

## Common mistakes, failure modes and limitations

Applying softmax before a logits loss, forgetting zero_grad, detaching an intermediate, or accidentally broadcasting targets can silently change optimization. A decreasing training loss does not show generalization; a finite gradient does not prove it is the desired gradient.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Linear — PyTorch 2.9 documentation — Affine definition and weight/input shapes](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html) — 2.9 documentation; accessed 2026-12-21.
- [Autograd mechanics — PyTorch 2.9 documentation — Reverse graph and gradient accumulation](https://docs.pytorch.org/docs/2.9/notes/autograd.html) — 2.9 documentation; accessed 2026-12-21.
