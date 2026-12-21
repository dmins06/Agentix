---
{
  "id": "cv-segmentation-metrics",
  "title": "Segmentation evaluation metrics and Dice loss",
  "domain": "computer-vision",
  "subdomain": "Image segmentation",
  "tags": [
    "segmentation-metrics",
    "dice-coefficient",
    "dice-loss",
    "miou",
    "pixel-accuracy",
    "boundary-evaluation"
  ],
  "aliases": [
    "Mean IoU",
    "Jaccard index segmentation",
    "choose segmentation metrics",
    "soft Dice loss"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cv-segmentation-architectures",
    "ml-classification-metrics"
  ],
  "related_entries": [
    "cv-segmentation-architectures",
    "cv-detection-foundations",
    "ml-classification-metrics"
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
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation",
      "url": "https://arxiv.org/abs/1606.04797",
      "version": "arXiv:1606.04797 (3DV 2016)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Differentiable Dice objective for foreground-background imbalanced segmentation."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual",
      "url": "https://docs.scipy.org/doc/scipy/reference/ndimage.html",
      "version": "1.18.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Binary morphological boundary extraction (mask XOR eroded mask) and distance transforms."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0; synthetic local masks."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative Dice, IoU, mIoU, soft Dice loss, pixel accuracy contrast, and boundary F1 checks executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Segmentation evaluation metrics and Dice loss

## Summary

Evaluate segmentation with class-balanced overlap metrics (IoU/mIoU and Dice) plus boundary metrics when edge precision matters, rather than raw pixel accuracy which is inflated by dominant background classes.

## Definition and mathematical foundations

For binary ground-truth mask \(Y \in \{0, 1\}^{H \times W}\) and predicted mask \(\hat{Y} \in \{0, 1\}^{H \times W}\) with pixel counts \(\text{TP}, \text{FP}, \text{FN}\):
- **Pixel accuracy:** \((\text{TP} + \text{TN}) / (H W)\).
- **IoU (Jaccard index):** \(\operatorname{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}\).
- **Dice coefficient (F1):** \(\operatorname{Dice} = \frac{2\text{TP}}{2\text{TP} + \text{FP} + \text{FN}} = \frac{2 \operatorname{IoU}}{1 + \operatorname{IoU}}\).
- **Mean IoU (mIoU):** \(\frac{1}{K} \sum_{c=1}^{K} \operatorname{IoU}_c\), computed over dataset-level accumulated confusion matrix counts (preferred) or per-image averages.

For continuous predicted probabilities \(p_i \in [0, 1]\) and smoothing constant \(\varepsilon > 0\), differentiable **soft Dice loss** is:
\[
\mathcal{L}_{\text{Dice}}(p, y) = 1 - \frac{2 \sum_i p_i y_i + \varepsilon}{\sum_i p_i + \sum_i y_i + \varepsilon}.
\]
Boundary evaluation extracts 1-pixel contours \(\partial Y = Y \setminus (Y \ominus B)\) and measures contour precision/recall within tolerance radius \(d\) pixels (Boundary F1).

## Mechanism and assumptions

- **Dice vs IoU:** Both are monotonically related and penalize false positives and false negatives without counting true-negative background pixels; IoU penalizes single bad predictions more harshly than Dice.
- **Empty-mask convention:** When both \(Y\) and \(\hat{Y}\) are empty (\(\text{TP}=\text{FP}=\text{FN}=0\)), metric values are undefined unless a convention (e.g., score = 1.0 or excluded from class mean) is declared explicitly.
- **Dataset-level vs image-level mIoU:** Aggregating TP/FP/FN across the whole validation set before dividing avoids giving tiny 10-pixel occurrences the same weight as large objects.

## When to use and when not to use

- **Use mIoU** as the standard benchmark for multi-class semantic segmentation.
- **Use Dice coefficient and soft Dice loss (+ BCE/CE)** for severely imbalanced binary/medical segmentation where foreground occupies a small fraction of pixels.
- **Use Boundary F1** alongside mIoU when crisp object contours matter (e.g., matting, medical organ delineation).
- **Do not** rely on pixel accuracy alone when background exceeds ~80% of pixels.
- **Computational requirements:** Confusion-matrix mIoU runs in \(O(HW)\) per image; boundary distance transforms add \(O(HW)\) CPU cost via `scipy.ndimage.distance_transform_edt`.

## Implementation

Executable CPU example verifying Dice-IoU identity, pixel-accuracy failure under class imbalance, soft Dice loss bounds, and boundary F1:

```python
import numpy as np
from scipy import ndimage

# Imbalanced 20x20 mask: 4% foreground (16 pixels out of 400)
gt = np.zeros((20, 20), dtype=bool)
gt[8:12, 8:12] = True
# Empty prediction gets 96% pixel accuracy but 0.0 IoU and 0.0 Dice
empty_pred = np.zeros_like(gt)
pix_acc_empty = (empty_pred == gt).mean()
assert np.isclose(pix_acc_empty, 0.96)

# Shifted prediction: 12 overlapping pixels out of 16
pred = np.zeros((20, 20), dtype=bool)
pred[8:12, 9:13] = True
tp = np.logical_and(gt, pred).sum()
fp = np.logical_and(~gt, pred).sum()
fn = np.logical_and(gt, ~pred).sum()
iou = tp / (tp + fp + fn)
dice = 2 * tp / (2 * tp + fp + fn)
assert np.isclose(iou, 12.0 / 20.0)
assert np.isclose(dice, 2.0 * iou / (1.0 + iou))

# Soft Dice loss on probabilities
probs = np.where(pred, 0.9, 0.05)
eps = 1e-6
soft_dice_loss = 1.0 - (2.0 * np.sum(probs * gt) + eps) / (np.sum(probs) + np.sum(gt) + eps)
assert 0.0 < soft_dice_loss < 1.0

# Boundary extraction and tolerance-1 Boundary F1
b_gt = gt ^ ndimage.binary_erosion(gt)
b_pr = pred ^ ndimage.binary_erosion(pred)
dt_gt = ndimage.distance_transform_edt(~b_gt)
dt_pr = ndimage.distance_transform_edt(~b_pr)
b_prec = (dt_gt[b_pr] <= 1.0).mean()
b_rec = (dt_pr[b_gt] <= 1.0).mean()
b_f1 = 2 * b_prec * b_rec / (b_prec + b_rec)
assert 0.5 < b_f1 <= 1.0
```

## Best practices, common errors and troubleshooting

- **Reporting pixel accuracy on imbalanced masks:** Always pair with per-class IoU/Dice.
- **Unstable pure Dice loss:** Pure soft Dice loss can produce noisy gradients on empty-foreground batches; combine `0.5 * BCE/CE + 0.5 * DiceLoss`.
- **Silent empty-class NaNs:** Explicitly handle classes absent from a batch when computing per-batch metrics.

## Evaluation and validation

Report dataset-accumulated mIoU, per-class IoU/Dice, and whether empty masks are excluded or scored as 1.0.

## References

- [V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation](https://arxiv.org/abs/1606.04797) — arXiv:1606.04797 (3DV 2016); accessed 2026-12-21.
- [Multidimensional image processing (scipy.ndimage) — SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/ndimage.html) — 1.18.0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `cv-segmentation-architectures`
- `cv-detection-foundations`
- `ml-classification-metrics`
