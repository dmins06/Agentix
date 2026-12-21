---
{
  "id": "cv-detection-architectures",
  "title": "Object detection architectures: Faster R-CNN, SSD, YOLO and DETR",
  "domain": "computer-vision",
  "subdomain": "Object detection",
  "tags": [
    "object-detection",
    "faster-rcnn",
    "yolo",
    "ssd",
    "detr",
    "limited-vram"
  ],
  "aliases": [
    "anchor-based vs anchor-free",
    "RPN Region Proposal Network",
    "object detection limited VRAM",
    "two-stage vs one-stage detector"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cv-detection-foundations",
    "cv-classification-architectures"
  ],
  "related_entries": [
    "cv-detection-foundations",
    "cv-coco-metrics",
    "cv-classification-architectures",
    "dl-transformer"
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
      "title": "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
      "url": "https://arxiv.org/abs/1506.01497",
      "version": "arXiv:1506.01497 (NeurIPS 2015)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Two-stage detection with shared convolutional features, Region Proposal Network (RPN) and RoI classification/regression."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "You Only Look Once: Unified, Real-Time Object Detection",
      "url": "https://arxiv.org/abs/1506.02640",
      "version": "arXiv:1506.02640 (CVPR 2016)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Single-stage dense grid regression of bounding boxes and class probabilities in one forward pass."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "End-to-End Object Detection with Transformers",
      "url": "https://arxiv.org/abs/2005.12872",
      "version": "arXiv:2005.12872 (ECCV 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Set-based Transformer detection with learned object queries and bipartite Hungarian matching eliminating anchors and NMS."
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
        "Canonical detector families available in TorchVision (Faster R-CNN, FCOS, RetinaNet, SSD)."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM); PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic local tensors."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative lightweight single-stage anchor-free detection head forward pass executed on CPU and CUDA; architecture concepts distinguished from framework APIs.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Object detection architectures: Faster R-CNN, SSD, YOLO and DETR

## Summary

Select object detectors by latency, small-object accuracy, and VRAM budget: compact single-stage anchor-free YOLO/SSD-style models fit 4GB GPUs and real-time inference best, two-stage Faster R-CNN remains strong for dense small objects, and DETR removes anchors/NMS via Hungarian set prediction.

## Definition and mathematical foundations

Object detection jointly predicts class probabilities \(p_i \in \Delta^K\) and box coordinates \(b_i \in \mathbb{R}^4\) with composite loss:
\[
\mathcal{L} = \mathcal{L}_{\text{cls}}(p, y) + \lambda_{\text{reg}} \mathcal{L}_{\text{box}}(b, b^*),
\]
where \(\mathcal{L}_{\text{cls}}\) is cross-entropy or focal loss (addressing extreme foreground-background imbalance) and \(\mathcal{L}_{\text{box}}\) is Smooth-L1 or IoU-based loss (GIoU/DIoU/CIoU).

- **Anchor-based (Faster R-CNN, SSD, early YOLO):** Regresses offsets \((\Delta x, \Delta y, \Delta w, \Delta h)\) relative to predefined multi-scale anchor boxes.
- **Anchor-free (FCOS, modern YOLO families):** Predicts distances \((l, t, r, b)\) from each feature-map location directly to box edges, removing anchor hyperparameter tuning.
- **Set prediction (DETR):** Uses a CNN backbone + Transformer encoder-decoder with \(Q\) learned object queries and bipartite Hungarian matching \(\hat{\sigma} = \arg\min_{\sigma} \sum_i \mathcal{L}_{\text{match}}(y_i, \hat{y}_{\sigma(i)})\), producing one-to-one predictions without NMS.

## Mechanism and assumptions

- **Two-stage (R-CNN → Fast R-CNN → Faster R-CNN):** Stage 1 (Region Proposal Network, RPN) proposes foreground regions over a shared FPN backbone; Stage 2 pools features (`RoIAlign`) per proposal for refined classification and regression.
- **Single-stage (SSD, YOLO):** Predicts classes and boxes directly across multi-scale feature maps in a single forward pass for lower latency.
- **DETR trade-offs:** Clean end-to-end design without NMS, but standard DETR converges slower and needs higher compute/memory on high-resolution feature maps (mitigated by deformable/multi-scale variants).

## When to use and when not to use

- **Limited VRAM (e.g., 4GB RTX 3050) / real-time inference:** Prefer compact single-stage models (small/nano anchor-free YOLO-style or SSD-MobileNet / FCOS with lightweight backbone), moderate input resolution (e.g., 416–640 px), small batch size (2–8), and gradient accumulation.
- **High accuracy on small/crowded objects with moderate latency budget:** Two-stage Faster R-CNN with FPN.
- **Avoid** vanilla DETR on tiny datasets from scratch or tight 4GB VRAM budgets without a lightweight backbone and pretrained weights.
- **Computational requirements:** Activation memory grows quadratically with input image resolution; reducing input size from \(1024^2\) to \(512^2\) cuts spatial activation memory by roughly \(4\times\).

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) of a minimal single-stage anchor-free detection head predicting per-cell class logits and positive \((l, t, r, b)\) box offsets:

```python
import os
import torch
from torch import nn

torch.manual_seed(13)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class MiniAnchorFreeDetector(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.cls_head = nn.Conv2d(32, num_classes, 1)
        self.box_head = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        feat = self.backbone(x)
        cls_logits = self.cls_head(feat)                 # (B, K, H/4, W/4)
        ltrb = torch.nn.functional.softplus(self.box_head(feat))  # positive distances
        return cls_logits, ltrb

model = MiniAnchorFreeDetector(num_classes=4).to(device).eval()
imgs = torch.randn(2, 3, 32, 32, device=device)
with torch.inference_mode():
    cls_logits, ltrb = model(imgs)
assert cls_logits.shape == (2, 4, 8, 8)
assert ltrb.shape == (2, 4, 8, 8)
assert (ltrb >= 0).all() and torch.isfinite(cls_logits).all()
```

## Best practices, common errors and troubleshooting

- **OOM on 4GB GPU during detection training:** Lower input resolution or batch size, freeze early backbone stages initially, and use gradient accumulation; avoid high-resolution multi-scale FPN backbones with large batches.
- **Small objects disappearing:** Aggressive backbone stride (e.g., stride 32 only) erases small targets; use multi-scale feature pyramids (FPN) with stride 8/16 levels.
- **Conflating architecture concepts with framework APIs:** Pin exact library versions (e.g., TorchVision vs Ultralytics) because label normalization, anchor priors, and post-processing defaults differ across implementations.

## Evaluation and validation

Benchmark candidate detectors on the same validation split with identical input resolution, reporting COCO `AP@[.50:.95]`, `AP50`, small-object `AP_S`, median inference latency, and peak VRAM.

## References

- [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497) — arXiv:1506.01497 (NeurIPS 2015); accessed 2026-12-21.
- [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640) — arXiv:1506.02640 (CVPR 2016); accessed 2026-12-21.
- [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) — arXiv:2005.12872 (ECCV 2020); accessed 2026-12-21.
- [Models and pre-trained weights — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/models.html) — 0.29 documentation; accessed 2026-12-21.

## Related knowledge entries

- `cv-detection-foundations`
- `cv-coco-metrics`
- `cv-classification-architectures`
- `dl-transformer`
