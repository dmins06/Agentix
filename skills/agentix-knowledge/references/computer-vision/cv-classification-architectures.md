---
{
  "id": "cv-classification-architectures",
  "title": "Image classification architectures: CNN families and Vision Transformers",
  "domain": "computer-vision",
  "subdomain": "Image classification",
  "tags": [
    "image-classification",
    "resnet",
    "mobilenet",
    "efficientnet",
    "vision-transformer",
    "cnn"
  ],
  "aliases": [
    "LeNet AlexNet VGG ResNet DenseNet",
    "ViT vs CNN",
    "Vision Transformer"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-convolution",
    "dl-transformer",
    "dl-pytorch-cnn"
  ],
  "related_entries": [
    "dl-convolution",
    "dl-transformer",
    "dl-pytorch-cnn",
    "cv-transfer-learning"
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
      "title": "Deep Residual Learning for Image Recognition",
      "url": "https://arxiv.org/abs/1512.03385",
      "version": "arXiv:1512.03385 (CVPR 2016)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Residual skip connections y = F(x) + x mitigate optimization degradation in deep CNNs."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications",
      "url": "https://arxiv.org/abs/1704.04861",
      "version": "arXiv:1704.04861v1 (2017)",
      "accessed_at": "2026-12-21",
      "kind": "original-research-preprint",
      "claims": [
        "Depthwise separable convolutions factorize spatial and channel mixing to cut FLOPs and parameters."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
      "url": "https://arxiv.org/abs/1905.11946",
      "version": "arXiv:1905.11946 (ICML 2019)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Compound scaling balances network depth, width and input resolution jointly."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
      "url": "https://arxiv.org/abs/2010.11929",
      "version": "arXiv:2010.11929 (ICLR 2021)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Patch tokenization with positional embeddings and Transformer encoder for image classification; weaker spatial inductive bias than CNNs."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Models and pre-trained weights — Torchvision 0.29 documentation",
      "url": "https://docs.pytorch.org/vision/stable/models.html",
      "version": "0.29 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Canonical classification model families (ResNet, DenseNet, MobileNet, EfficientNet, ViT) and multi-weight API."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM); PyTorch 2.9.1+cu128 / CUDA 12.8; lightweight synthetic architectures."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative lightweight Residual block, Depthwise-Separable block and Patch-ViT forward passes executed on CPU and CUDA; no ImageNet weights downloaded.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Image classification architectures: CNN families and Vision Transformers

## Summary

Choose image classification backbones by balancing spatial inductive bias, data regime, and compute/VRAM budget: residual and depthwise-separable CNNs excel on smaller datasets and tight hardware, while Vision Transformers scale strongly with large-scale pretraining.

## Definition and mathematical foundations

Image classification maps an image \(I \in \mathbb{R}^{C \times H \times W}\) to class logits \(z \in \mathbb{R}^{K}\), trained with cross-entropy loss (see `math-information-theory`). Key architectural building blocks:
- **Residual block (ResNet):** \(y = \mathcal{F}(x; W) + W_s x\), where identity/projection skip connections preserve gradient flow across depth.
- **Dense connectivity (DenseNet):** \(x_\ell = H_\ell([x_0, x_1, \dots, x_{\ell-1}])\), concatenating feature maps for feature reuse.
- **Depthwise separable convolution (MobileNet):** Replaces standard \(k \times k\) conv (\(O(k^2 C_{\text{in}} C_{\text{out}} HW)\)) with depthwise \(k \times k\) per channel plus \(1 \times 1\) pointwise mixing (\(O((k^2 + C_{\text{out}}) C_{\text{in}} HW)\)).
- **Vision Transformer (ViT):** Splits \(I\) into \(N = (H/P)(W/P)\) non-overlapping \(P \times P\) patches, linearly projects each patch to \(D\) dimensions, adds learned positional embeddings, prepends a `[CLS]` token (or applies global average pooling), and processes with \(L\) Transformer encoder blocks (\(O(N^2 D)\) self-attention complexity).

## Mechanism and assumptions

- **Evolution of CNNs:** LeNet established conv-pool-FC hierarchies; AlexNet scaled with ReLU/dropout/GPUs; VGG standardized stacked \(3\times 3\) filters (high parameter/activation cost); ResNet solved deep optimization degradation via skip connections; MobileNet and EfficientNet optimized FLOPs/accuracy via depthwise separable convolutions and compound depth-width-resolution scaling.
- **CNN vs ViT inductive bias:** CNNs embed translation equivariance and spatial locality natively. Pure ViTs lack strong local inductive bias, so training ViT from scratch on small datasets typically underperforms ResNet unless strong augmentation/distillation or large-scale pretraining is used.

## When to use and when not to use

- **Use MobileNetV3 / EfficientNet-B0 / ResNet-18** on limited VRAM (e.g., 4GB RTX 3050) or edge targets.
- **Use pretrained ViT** when strong pretrained checkpoints are available and global context matters, keeping input resolution and batch size within VRAM limits.
- **Avoid VGG** for new deployments due to heavy fully connected parameter count and memory footprint.
- **Computational requirements:** ViT attention scales quadratically with patch count \(N\); doubling image resolution quadruples \(N\) and increases attention memory \(16\times\).

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) comparing parameter count of a standard conv vs depthwise-separable block, a residual block, and a minimal Vision Transformer forward pass:

```python
import os
import torch
from torch import nn

torch.manual_seed(7)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))
x = torch.randn(2, 3, 32, 32, device=device)

# Depthwise separable conv vs standard conv parameter efficiency
std_conv = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
dw_sep = nn.Sequential(
    nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=16, bias=False),
    nn.Conv2d(16, 32, kernel_size=1, bias=False),
)
assert sum(p.numel() for p in dw_sep.parameters()) < sum(p.numel() for p in std_conv.parameters())

# Minimal Residual block + classifier
class MiniResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
    def forward(self, t):
        return torch.relu(self.net(t) + t)

cnn = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), MiniResBlock(16), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 5)).to(device).eval()

# Minimal Patch-ViT (patch_size=8 -> 16 patches, d_model=16)
class MiniViT(nn.Module):
    def __init__(self, patch=8, d=16, classes=5):
        super().__init__()
        self.proj = nn.Conv2d(3, d, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, (32 // patch) ** 2, d) * 0.02)
        self.enc = nn.TransformerEncoderLayer(d_model=d, nhead=2, dim_feedforward=32, dropout=0.0, batch_first=True)
        self.head = nn.Linear(d, classes)
    def forward(self, t):
        tok = self.proj(t).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.enc(tok).mean(dim=1))

vit = MiniViT().to(device).eval()
with torch.inference_mode():
    y_cnn, y_vit = cnn(x), vit(x)
assert y_cnn.shape == (2, 5) and y_vit.shape == (2, 5)
assert torch.isfinite(y_cnn).all() and torch.isfinite(y_vit).all()
```

## Best practices, common errors and troubleshooting

- **Training ViT from scratch on small data:** Often overfits severely; prefer pretrained backbones or CNNs with strong regularization.
- **Resolution mismatch with fixed ViT positional embeddings:** Changing input resolution requires interpolating positional embeddings.
- **Forgetting `model.eval()` / `torch.inference_mode()`:** Causes BatchNorm running-stat drift and unnecessary activation memory retention.

## Evaluation and validation

Compare candidate backbones under identical data splits, augmentation, and input resolution; report top-1 accuracy, macro-F1 (for imbalanced data), parameter count, and peak GPU memory.

## References

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — arXiv:1512.03385 (CVPR 2016); accessed 2026-12-21.
- [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861) — arXiv:1704.04861v1 (2017); accessed 2026-12-21.
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946) — arXiv:1905.11946 (ICML 2019); accessed 2026-12-21.
- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — arXiv:2010.11929 (ICLR 2021); accessed 2026-12-21.
- [Models and pre-trained weights — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/models.html) — 0.29 documentation; accessed 2026-12-21.

## Related knowledge entries

- `dl-convolution`
- `dl-transformer`
- `dl-pytorch-cnn`
- `cv-transfer-learning`
