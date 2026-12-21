---
{
  "id": "dl-checkpoints-inference",
  "title": "Reproducibility, checkpoints and inference correctness",
  "domain": "deep-learning",
  "subdomain": "PyTorch",
  "tags": [
    "checkpoints",
    "reproducibility",
    "inference",
    "eval"
  ],
  "aliases": [
    "checkpoint resume",
    "inference correctness",
    "reproducible checkpoints"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-training-loops",
    "dl-initialization-regularization",
    "stats-monte-carlo"
  ],
  "related_entries": [
    "dl-training-loops",
    "dl-initialization-regularization",
    "stats-monte-carlo"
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
      "title": "Reproducibility — PyTorch 2.9 documentation — Sources of randomness; deterministic algorithms; DataLoader",
      "url": "https://docs.pytorch.org/docs/2.9/notes/randomness.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Reproducibility boundaries across versions/devices and RNG sources."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "torch.load — PyTorch 2.9 documentation — map_location and weights_only",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.load.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Explicit device remapping and restricted loading semantics."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Saving and Loading Models — PyTorch Tutorials 2.16.0+cu132 documentation — General checkpoint; inference state dictionaries",
      "url": "https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html",
      "version": "2.16.0+cu132 tutorial site; page last updated 2025-06-26",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Optimizer state and eval mode during restoration."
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

# Reproducibility, checkpoints and inference correctness

## Summary

Save the state needed for the intended recovery boundary and verify that restored inference and the next training step match.

## Problem, notation and mechanism

A model state dictionary contains parameters and registered buffers. Resuming an optimizer such as momentum SGD also requires its velocity state; saving only model weights changes the next update. Exact stochastic continuation additionally needs RNG states, sampler position, scheduler/scaler state and the relevant data/preprocessing configuration.

Inference computes the trained function in evaluation mode and a no-grad context. These controls are independent: eval disables dropout or changes normalization statistics, while inference_mode prevents graph recording. Mapping checkpoint tensors to CPU supports machines without the original accelerator, followed by explicit placement on the desired device.

## Implementation and decision guidance

Record package/hardware versions and split identifiers with the checkpoint. Use state dictionaries and explicit map_location; load only trusted artifacts with the restricted weights_only path where applicable. The fixture saves a tiny model and momentum optimizer into an in-memory buffer, restores both, compares evaluation outputs and verifies the same next update. This is a controlled deterministic boundary, not an exact-resume guarantee for arbitrary multiprocess loaders.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
import io
m=nn.Linear(2,1).to(device);o=torch.optim.SGD(m.parameters(),lr=.05,momentum=.9)
x=torch.tensor([[1.,2.],[2.,-1.]],device=device);y=torch.tensor([[1.],[0.]],device=device)
def step(model,opt):
 model.train();opt.zero_grad(set_to_none=True);loss=F.mse_loss(model(x),y);loss.backward();opt.step()
step(m,o)
buf=io.BytesIO();torch.save({"model":m.state_dict(),"optimizer":o.state_dict()},buf);buf.seek(0)
state=torch.load(buf,map_location=device,weights_only=True)
r=nn.Linear(2,1).to(device);r.load_state_dict(state["model"])
ro=torch.optim.SGD(r.parameters(),lr=.05,momentum=.9);ro.load_state_dict(state["optimizer"])
m.eval();r.eval()
with torch.inference_mode():torch.testing.assert_close(m(x),r(x),rtol=1e-6,atol=1e-7)
step(m,o);step(r,ro)
for a,b2 in zip(m.parameters(),r.parameters()):torch.testing.assert_close(a,b2,rtol=1e-6,atol=1e-7)
```

## Common mistakes, failure modes and limitations

An alias to state_dict can change as training continues; serialize or deep-copy a best checkpoint. CPU and GPU need not be bit-identical even with the same seed. A checkpoint cannot reconstruct unavailable preprocessing or data. Restricted loading reduces allowed object types but is not a reason to trust unknown files.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Reproducibility — PyTorch 2.9 documentation — Sources of randomness; deterministic algorithms; DataLoader](https://docs.pytorch.org/docs/2.9/notes/randomness.html) — 2.9 documentation; accessed 2026-12-21.
- [torch.load — PyTorch 2.9 documentation — map_location and weights_only](https://docs.pytorch.org/docs/2.9/generated/torch.load.html) — 2.9 documentation; accessed 2026-12-21.
- [Saving and Loading Models — PyTorch Tutorials 2.16.0+cu132 documentation — General checkpoint; inference state dictionaries](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) — 2.16.0+cu132 tutorial site; page last updated 2025-06-26; accessed 2026-12-21.
