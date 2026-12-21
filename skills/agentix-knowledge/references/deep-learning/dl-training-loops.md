---
{
  "id": "dl-training-loops",
  "title": "Dataset, DataLoader and training loops",
  "domain": "deep-learning",
  "subdomain": "PyTorch",
  "tags": [
    "dataloader",
    "training-loop",
    "minibatches"
  ],
  "aliases": [
    "DataLoader",
    "training loop",
    "mini batch training"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-tensors-autograd",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "dl-tensors-autograd",
    "ml-leakage-pipelines"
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
      "title": "torch.utils.data — PyTorch 2.9 documentation — Dataset types; data order; batching; worker replicas",
      "url": "https://docs.pytorch.org/docs/2.9/data.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Dataset/DataLoader contracts and multiprocessing duplication."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Autograd mechanics — PyTorch 2.9 documentation — Evaluation mode and grad modes",
      "url": "https://docs.pytorch.org/docs/2.9/notes/autograd.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Validation mode is separate from disabling graph recording."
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

# Dataset, DataLoader and training loops

## Summary

Build an auditable minibatch loop with seeded ordering, aligned inputs/targets, correct mode changes and sample-weighted metrics.

## Problem, notation and mechanism

For a minibatch B of size m, mean loss is \(L_B=m^{-1}\sum_{i\in B}L_i\). The usual update clears old gradients, evaluates this loss, backpropagates and takes an optimizer step. When batch sizes differ, epoch mean loss must weight batch means by m; an unweighted average over batches overweights the short last batch.

Map-style datasets expose indexed records; iterable datasets stream observations and need explicit sharding across workers. DataLoader controls batching and order. With multiple workers, random generators and augmentation states need deliberate seeding. A deterministic single-worker fixture is a useful first correctness check before increasing concurrency.

## Implementation and decision guidance

Split indices before building loaders, keep transformations tied to training state and inspect one batch manually. Use train for updates and eval plus no_grad/inference_mode for validation. Transfer each batch once to the chosen device. The fixture checks shuffled record coverage and repeatable ordering, then learns an affine synthetic relation with a short final batch and correct loss accounting.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
from torch.utils.data import TensorDataset,DataLoader
x=torch.linspace(-1,1,23).reshape(-1,1);y=3*x-1
ids=torch.arange(len(x));ds=TensorDataset(x,y,ids)
def loader():
 return DataLoader(ds,batch_size=6,shuffle=True,generator=torch.Generator().manual_seed(9),num_workers=0)
a=torch.cat([i for _,_,i in loader()]);b2=torch.cat([i for _,_,i in loader()])
assert torch.equal(a,b2) and torch.equal(a.sort().values,ids)
m=nn.Linear(1,1).to(device);opt=torch.optim.SGD(m.parameters(),lr=.1)
for _ in range(35):
 m.train();total=0.;count=0
 for xb,yb,_ in loader():
  xb,yb=xb.to(device),yb.to(device);opt.zero_grad(set_to_none=True)
  loss=F.mse_loss(m(xb),yb);loss.backward();opt.step()
  total+=loss.item()*len(xb);count+=len(xb)
 assert count==23 and total/count>=0
m.eval()
with torch.inference_mode():err=F.mse_loss(m(x.to(device)),y.to(device)).item()
assert err < 1e-4
```

## Common mistakes, failure modes and limitations

Duplicate iterable-worker streams, mismatched label ordering or dropping the last validation batch distort metrics. Validation must not update optimizer or running normalization statistics. More workers and GPU transfer pinning can help throughput but should follow measurement; this example uses num_workers=0 for portable execution.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [torch.utils.data — PyTorch 2.9 documentation — Dataset types; data order; batching; worker replicas](https://docs.pytorch.org/docs/2.9/data.html) — 2.9 documentation; accessed 2026-12-21.
- [Autograd mechanics — PyTorch 2.9 documentation — Evaluation mode and grad modes](https://docs.pytorch.org/docs/2.9/notes/autograd.html) — 2.9 documentation; accessed 2026-12-21.
