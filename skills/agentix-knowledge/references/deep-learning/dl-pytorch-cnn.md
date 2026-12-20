---
{
  "id": "dl-pytorch-cnn",
  "title": "PyTorch CNN classification and CUDA memory checks",
  "domain": "deep-learning",
  "subdomain": "CNN training",
  "tags": [
    "cnn",
    "pytorch",
    "gpu",
    "cuda",
    "fashionmnist",
    "out-of-memory"
  ],
  "aliases": [
    "convnet",
    "CUDA OOM",
    "FashionMNIST CNN"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Tensor shapes",
    "Supervised classification"
  ],
  "related_entries": [
    "cv-coco-metrics"
  ],
  "technology_versions": {
    "pytorch": [
      "2.9"
    ],
    "torchvision": [
      "0.24"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "PyTorch Conv2d",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv2d.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Convolution consumes NCHW tensors and produces output channels."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    },
    {
      "title": "PyTorch CrossEntropyLoss",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.CrossEntropyLoss.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Classification loss accepts logits and integer class targets."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    },
    {
      "title": "PyTorch CUDA semantics",
      "url": "https://docs.pytorch.org/docs/2.9/notes/cuda.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Allocated versus reserved memory; empty_cache does not free live tensors."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    },
    {
      "title": "Torchvision FashionMNIST",
      "url": "https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.FashionMNIST.html",
      "version": "0.24",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Dataset train flag selects training or test split; transforms convert samples."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    }
  ],
  "environment": [
    "Python with compatible PyTorch/torchvision installations; CPU or CUDA-capable environment",
    "Source API scope only; no local training or GPU run"
  ],
  "verification_notes": "Substantive guidance checked against the cited accessible sources on 2026-12-20. Examples and suggested evaluation procedures have not been executed; no performance or task-correctness claim.",
  "promotion_approval": "The user explicitly requested verified representative seed entries in Phase 2 current execution scope."
}
---

# PyTorch CNN classification and CUDA memory checks

## Summary

Use a CNN with explicit tensor shapes and class logits for image classification. Inspect allocated versus reserved CUDA memory when diagnosing GPU out-of-memory errors. FashionMNIST is a small teaching dataset for this workflow.

## Mechanism

Conv2d receives batched NCHW tensors. For integer class labels, CrossEntropyLoss consumes unnormalized class logits and targets in the valid class range; a separate softmax is unnecessary. The FashionMNIST dataset exposes a train/test selector and a transform hook. See the versioned sources below.

## Implementation

Illustrative shape/loss check for a one-channel image batch; not an executed training recipe:

```python
import torch
from torch import nn

model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 10))
images = torch.zeros(4, 1, 28, 28)
targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
logits = model(images)
loss = nn.CrossEntropyLoss()(logits, targets)
assert logits.shape == (4, 10)
```

## Troubleshooting

Distinguish `torch.cuda.memory_allocated()` from `memory_reserved()`: unused caching-allocator memory may appear occupied in external GPU tools. `empty_cache()` releases unused cache, not live tensor storage. Inspect allocation statistics before choosing a remedy; this note does not establish a universal OOM fix.

## Evaluation and validation

Source APIs were checked; the snippet, dataset download and training were not run. For an actual assignment, add optimizer/data-loader logic, validate shapes and loss on a small batch, then measure held-out performance. No accuracy or memory-saving result is claimed.

## References

[Conv2d](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv2d.html), [classification loss](https://docs.pytorch.org/docs/2.9/generated/torch.nn.CrossEntropyLoss.html), [CUDA memory](https://docs.pytorch.org/docs/2.9/notes/cuda.html), [FashionMNIST](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.FashionMNIST.html).
