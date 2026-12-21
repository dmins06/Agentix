---
{
  "id": "cv-segmentation-architectures",
  "title": "Image segmentation: semantic, instance, panoptic and core architectures",
  "domain": "computer-vision",
  "subdomain": "Image segmentation",
  "tags": [
    "image-segmentation",
    "u-net",
    "deeplab",
    "mask-rcnn",
    "fcn",
    "sam"
  ],
  "aliases": [
    "semantic instance panoptic segmentation",
    "U-Net architecture",
    "promptable segmentation"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-convolution",
    "cv-detection-architectures"
  ],
  "related_entries": [
    "dl-convolution",
    "cv-segmentation-metrics",
    "cv-detection-architectures"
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
      "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation",
      "url": "https://arxiv.org/abs/1505.04597",
      "version": "arXiv:1505.04597 (MICCAI 2015)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Symmetric encoder-decoder with spatial skip connections preserving fine localization."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Rethinking Atrous Convolution for Semantic Image Segmentation",
      "url": "https://arxiv.org/abs/1706.05587",
      "version": "arXiv:1706.05587v3 (2017)",
      "accessed_at": "2026-12-21",
      "kind": "original-research-preprint",
      "claims": [
        "DeepLabv3 atrous (dilated) convolutions and Atrous Spatial Pyramid Pooling (ASPP) for multi-scale dense context."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Mask R-CNN",
      "url": "https://arxiv.org/abs/1703.06870",
      "version": "arXiv:1703.06870 (ICCV 2017)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "RoIAlign and parallel per-instance binary mask branch added to Faster R-CNN."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Segment Anything",
      "url": "https://arxiv.org/abs/2304.02643",
      "version": "arXiv:2304.02643 (ICCV 2023)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Promptable segmentation using an image encoder, prompt encoder (points/boxes/masks) and lightweight mask decoder."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic local tensors."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative lightweight U-Net encoder-decoder with skip connection forward pass executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Image segmentation: semantic, instance, panoptic and core architectures

## Summary

Match segmentation architectures to whether pixels need class labels only (semantic), distinct object masks (instance), both (panoptic), or interactive prompts: U-Net and DeepLab excel at semantic masks, Mask R-CNN separates instances, and promptable models generalize zero-shot with spatial prompts.

## Definition and mathematical foundations

Image segmentation assigns dense predictions to every pixel \((y, x)\) of an image \(I \in \mathbb{R}^{C \times H \times W}\):
- **Semantic segmentation:** Predicts a class label \(\hat{c}_{y,x} \in \{1, \dots, K\}\) per pixel without distinguishing separate instances of the same class.
- **Instance segmentation:** Predicts a binary mask \(M_i \in \{0, 1\}^{H \times W}\) and class label for each countable object ("thing").
- **Panoptic segmentation:** Unifies semantic segmentation for amorphous background ("stuff") and instance segmentation for countable objects ("things"), assigning every pixel a unique `(class_id, instance_id)` pair.

Atrous (dilated) convolution with dilation rate \(r\) expands receptive field without downsampling: \((I *_r K)[y, x] = \sum_{u, v} I[y + r u, x + r v] K[u, v]\).

## Mechanism and assumptions

- **FCN (Fully Convolutional Network):** Replaces classifier fully connected layers with \(1\times 1\) convolutions and upsampling to produce dense score maps.
- **U-Net:** Symmetric contracting encoder + expanding decoder with channel-concatenated skip connections that recover high-resolution spatial edges lost during downsampling.
- **DeepLab (v3/v3+):** Maintains higher feature-map resolution using dilated convolutions and aggregates multi-scale context via Atrous Spatial Pyramid Pooling (ASPP).
- **Mask R-CNN:** Extends Faster R-CNN with `RoIAlign` (bilinear interpolation avoiding quantization misalignment) and a decoupled per-class binary mask FCN head per detected RoI.
- **Promptable segmentation (SAM):** Separates a heavy image encoder (run once per image) from a fast prompt encoder (points, boxes, rough masks) and mask decoder.

## When to use and when not to use

- **Use U-Net** for biomedical, industrial inspection, and small-to-medium semantic segmentation datasets requiring sharp boundaries.
- **Use DeepLabv3** for natural-scene semantic segmentation with large scale variation.
- **Use Mask R-CNN** when overlapping instances of the same class must be counted or separated.
- **Use promptable segmentation** for interactive annotation or zero-shot mask extraction from boxes/points; **avoid** running a large ViT-H image encoder per frame on a 4GB GPU without a distilled/mobile encoder.
- **Computational requirements:** Dense decoder feature maps at full resolution consume high VRAM; prefer patch/tile cropping or reduced resolution on 4GB GPUs.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) of a minimal U-Net with encoder-decoder skip connection verifying exact spatial resolution preservation:

```python
import os
import torch
from torch import nn

torch.manual_seed(19)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class MiniUNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=3):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, 8, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, num_classes, 1))

    def forward(self, x):
        s1 = self.enc1(x)
        b = self.bottleneck(self.pool(s1))
        u = self.up(b)
        return self.dec1(torch.cat([u, s1], dim=1))

net = MiniUNet(in_ch=3, num_classes=3).to(device).eval()
x = torch.randn(2, 3, 32, 32, device=device)
with torch.inference_mode():
    logits = net(x)
assert logits.shape == (2, 3, 32, 32) and torch.isfinite(logits).all()
```

## Best practices, common errors and troubleshooting

- **Odd spatial dimensions in U-Net:** Downsampling odd heights/widths causes skip-connection concatenation shape mismatches; pad inputs to multiples of \(2^d\) (where \(d\) is downsampling depth).
- **Checkerboard upsampling artifacts:** Transposed convolutions with mismatched kernel/stride can create grid artifacts; bilinear upsampling followed by \(3\times 3\) convolution avoids them.
- **Class imbalance in pixel loss:** Background often dominates >90% of pixels; combine cross-entropy with Dice loss (see `cv-segmentation-metrics`).

## Evaluation and validation

Evaluate semantic segmentation with per-class IoU, mIoU, and Dice (not raw pixel accuracy alone), and inspect predicted masks overlaid on validation images for boundary alignment.

## References

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) — arXiv:1505.04597 (MICCAI 2015); accessed 2026-12-21.
- [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587) — arXiv:1706.05587v3 (2017); accessed 2026-12-21.
- [Mask R-CNN](https://arxiv.org/abs/1703.06870) — arXiv:1703.06870 (ICCV 2017); accessed 2026-12-21.
- [Segment Anything](https://arxiv.org/abs/2304.02643) — arXiv:2304.02643 (ICCV 2023); accessed 2026-12-21.

## Related knowledge entries

- `dl-convolution`
- `cv-segmentation-metrics`
- `cv-detection-architectures`
