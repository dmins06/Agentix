---
{
  "id": "cv-transfer-learning",
  "title": "Transfer learning, fine-tuning and class imbalance in computer vision",
  "domain": "computer-vision",
  "subdomain": "Image classification",
  "tags": [
    "transfer-learning",
    "fine-tuning",
    "class-imbalance",
    "image-classification",
    "overfitting"
  ],
  "aliases": [
    "linear probing",
    "backbone freezing",
    "CV fine-tuning",
    "diagnose overfitting image classification"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cv-classification-architectures",
    "ml-imbalance-calibration",
    "dl-training-diagnostics"
  ],
  "related_entries": [
    "cv-classification-architectures",
    "ml-imbalance-calibration",
    "dl-training-diagnostics",
    "dl-checkpoints-inference"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Models and pre-trained weights — Torchvision 0.29 documentation",
      "url": "https://docs.pytorch.org/vision/stable/models.html",
      "version": "0.29 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Pretrained backbone weight loading, classifier head replacement and associated input preprocessing transforms."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation",
      "url": "https://scikit-learn.org/1.9/modules/model_evaluation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Precision, recall, macro/weighted F1 and confusion matrices for imbalanced multi-class evaluation."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic local tensors."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative frozen-backbone vs fine-tuned parameter-gradient checks and class-weighted cross-entropy executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Transfer learning, fine-tuning and class imbalance in computer vision

## Summary

Adapt pretrained vision backbones by starting with frozen-backbone linear probing before unfreezing layers with lower learning rates, and counter class imbalance using stratified splits, class-weighted losses, and macro-F1 evaluation.

## Definition and mathematical foundations

Given a pretrained feature extractor \(f_\theta: \mathcal{X} \to \mathbb{R}^d\) and a new task head \(g_\phi: \mathbb{R}^d \to \mathbb{R}^K\):
- **Feature extraction (linear probing):** Freeze \(\theta\) (\(\nabla_\theta \mathcal{L} = 0\)) and optimize only \(\phi\).
- **Fine-tuning:** Jointly optimize \(\theta\) and \(\phi\), often with discriminative learning rates \(\eta_\theta \ll \eta_\phi\) (e.g., \(10\times\) smaller for backbone layers) to prevent catastrophic forgetting of pretrained features.

For imbalanced classes with frequencies \(n_k\), inverse-frequency weighted cross-entropy weights class \(k\) by \(w_k \propto N / (K n_k)\):
\[
\mathcal{L}_{\text{wCE}} = -\frac{1}{\sum_i w_{y_i}} \sum_{i=1}^{B} w_{y_i} \log p_\theta(y_i \mid x_i).
\]

## Mechanism and assumptions

- **Domain similarity vs dataset size:** Small target datasets similar to ImageNet benefit most from frozen backbones plus strong augmentation. Larger or domain-shifted datasets (e.g., medical or satellite imagery) require unfreezing deeper or all stages.
- **BatchNorm during freezing:** Keeping frozen BatchNorm layers in `.train()` updates running statistics on small target batches, which can degrade pretrained features; explicitly set frozen BN layers to `.eval()` when freezing the backbone.
- **Overfitting diagnosis:** Rising validation loss alongside falling training loss indicates overfitting; check augmentation strength, weight decay, dropout, label smoothing, and whether too many backbone layers were unfrozen too early.

## When to use and when not to use

- **Use** transfer learning as the default starting point for nearly all supervised CV tasks with limited labeled data.
- **Avoid** unfreezing the entire backbone at a high learning rate on epoch 1 with a randomly initialized head; large initial head gradients can destabilize pretrained convolutional filters.
- **Computational requirements:** Freezing the backbone eliminates backward-pass activation storage for frozen layers, cutting VRAM usage substantially on 4GB GPUs.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying frozen-backbone gradient isolation, discriminative parameter groups, and class-weighted cross-entropy:

```python
import os
import torch
from torch import nn

torch.manual_seed(11)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()).to(device)
head = nn.Linear(8, 3).to(device)

# Stage 1: Freeze backbone (feature extraction)
for p in backbone.parameters():
    p.requires_grad = False
backbone.eval()

x = torch.randn(6, 3, 16, 16, device=device)
y = torch.tensor([0, 0, 0, 0, 1, 2], device=device)  # imbalanced batch
class_weights = torch.tensor([1.0, 4.0, 4.0], device=device)
loss_fn = nn.CrossEntropyLoss(weight=class_weights)

opt_head = torch.optim.AdamW(head.parameters(), lr=1e-2)
opt_head.zero_grad()
loss = loss_fn(head(backbone(x)), y)
loss.backward()
assert all(p.grad is None for p in backbone.parameters())
assert all(p.grad is not None for p in head.parameters())
opt_head.step()

# Stage 2: Unfreeze with discriminative learning rates
for p in backbone.parameters():
    p.requires_grad = True
backbone.train()
opt_ft = torch.optim.AdamW([
    {"params": backbone.parameters(), "lr": 1e-4},
    {"params": head.parameters(), "lr": 1e-3},
])
opt_ft.zero_grad()
loss2 = loss_fn(head(backbone(x)), y)
loss2.backward()
assert all(p.grad is not None for p in backbone.parameters())
opt_ft.step()
```

## Best practices, common errors and troubleshooting

- **Forgetting to freeze BatchNorm:** Leaving `backbone.train()` active while `requires_grad=False` corrupts pretrained running mean/variance.
- **Using accuracy on imbalanced classes:** A majority-class predictor can achieve 95% accuracy while missing all minority-class defects; track per-class recall, macro-F1, and PR-AUC.
- **Preprocessing mismatch:** Fine-tuning with `[0, 255]` pixels when the pretrained backbone expects ImageNet-normalized `[0, 1]` inputs stalls convergence.

## Evaluation and validation

Always report stratified validation macro-F1 and confusion matrices alongside top-1 accuracy, and verify training vs validation loss curves to diagnose overfitting versus underfitting.

## References

- [Models and pre-trained weights — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/models.html) — 0.29 documentation; accessed 2026-12-21.
- [3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/model_evaluation.html) — 1.9.1 documentation; accessed 2026-12-21.

## Related knowledge entries

- `cv-classification-architectures`
- `ml-imbalance-calibration`
- `dl-training-diagnostics`
- `dl-checkpoints-inference`
