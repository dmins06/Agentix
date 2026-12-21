---
{
  "id": "dl-recurrent-networks",
  "title": "RNN, LSTM and GRU sequence modeling",
  "domain": "deep-learning",
  "subdomain": "RNN",
  "tags": [
    "rnn",
    "lstm",
    "gru",
    "sequences"
  ],
  "aliases": [
    "RNN",
    "LSTM",
    "GRU"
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
      "title": "RNN — PyTorch 2.9 documentation — Recurrence and input/output shapes",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.RNN.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Simple RNN recurrence and sequence layout."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "LSTM — PyTorch 2.9 documentation — Gates, cell state and hidden shapes",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTM.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "LSTM recurrence and state continuation."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "GRU — PyTorch 2.9 documentation — Gates and implementation notes",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRU.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "GRU gates and framework-specific conventions."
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

# RNN, LSTM and GRU sequence modeling

## Summary

Use recurrent state to process ordered observations, preserve sequence boundaries and check hidden-state layouts explicitly.

## Problem, notation and mechanism

For input \(x_t\) and hidden state \(h_t\), a simple RNN computes \(h_t=\tanh(W_xx_t+W_hh_{t-1}+b)\). Backpropagation through time multiplies Jacobians across steps, which can shrink or magnify gradients. LSTM adds cell state \(c_t=f_t\odot c_{t-1}+i_t\odot g_t\) and output \(h_t=o_t\odot\tanh(c_t)\). The gates i, f and o lie in [0,1]; g is a candidate update and the product is elementwise.

GRU instead blends old state and a candidate with an update gate and uses a reset gate when computing that candidate. These architectures offer different parameter/memory tradeoffs; neither guarantees indefinite memory. With batch_first=True the sequence tensor is batch-by-time-by-feature, but hidden states retain layer/direction-by-batch-by-hidden layout.

## Implementation and decision guidance

Preserve temporal splits and reset state between unrelated sequences. Mask padded targets or use packed sequences so padding does not become supervision. For streaming, explicitly carry state; for truncated backpropagation detach at documented boundaries. The fixture checks all three module layouts and LSTM chunked execution against a full sequence in evaluation mode.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
x=torch.randn(2,5,3,device=device)
for cls in (nn.RNN,nn.LSTM,nn.GRU):
 m=cls(3,4,batch_first=True).to(device).eval()
 out,state=m(x)
 assert out.shape==(2,5,4)
 h=state[0] if isinstance(state,tuple) else state
 assert h.shape==(1,2,4) and torch.isfinite(out).all()
m=nn.LSTM(3,4,batch_first=True).to(device).eval()
full,_=m(x);first,state=m(x[:,:2]);last,_=m(x[:,2:],state)
torch.testing.assert_close(torch.cat([first,last],dim=1),full,rtol=1e-5,atol=1e-6)
```

## Common mistakes, failure modes and limitations

Bidirectional models use future sequence context and are unsuitable for some online forecasts. Taking the last padded timestep as a representation can be wrong. Reusing state across shuffled independent samples leaks information. Gate conventions differ across frameworks, so copying weights requires more than matching shapes.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [RNN — PyTorch 2.9 documentation — Recurrence and input/output shapes](https://docs.pytorch.org/docs/2.9/generated/torch.nn.RNN.html) — 2.9 documentation; accessed 2026-12-21.
- [LSTM — PyTorch 2.9 documentation — Gates, cell state and hidden shapes](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTM.html) — 2.9 documentation; accessed 2026-12-21.
- [GRU — PyTorch 2.9 documentation — Gates and implementation notes](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRU.html) — 2.9 documentation; accessed 2026-12-21.
