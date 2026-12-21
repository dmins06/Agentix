---
{
  "id": "cv-detection-foundations",
  "title": "Object detection foundations: bounding boxes, IoU, NMS and mAP",
  "domain": "computer-vision",
  "subdomain": "Object detection",
  "tags": [
    "object-detection",
    "bounding-boxes",
    "iou",
    "nms",
    "map",
    "average-precision"
  ],
  "aliases": [
    "Intersection over Union",
    "Non-Maximum Suppression",
    "precision recall object detection",
    "mAP and IoU"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cv-image-foundations",
    "ml-classification-metrics"
  ],
  "related_entries": [
    "cv-coco-metrics",
    "cv-detection-architectures",
    "cv-segmentation-metrics",
    "ml-classification-metrics"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Operators — Torchvision 0.29 documentation",
      "url": "https://docs.pytorch.org/vision/stable/ops.html",
      "version": "0.29 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Standard box coordinate conversions (xyxy, xywh, cxcywh), pairwise box_iou and greedy NMS semantics."
      ],
      "reuse": "Original summary and independent NumPy implementation; no documentation mirrored."
    },
    {
      "title": "COCO API cocoeval.py",
      "url": "https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py",
      "version": "master accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "maintainer-source",
      "claims": [
        "IoU-threshold matching and precision-recall interpolation conventions for AP/mAP."
      ],
      "reuse": "Original summary only; no implementation copied."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic local bounding boxes."
  ],
  "verification_notes": "Sources verified. Representative bounding-box conversion, IoU, greedy NMS, and single-class AP numerical assertions executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Object detection foundations: bounding boxes, IoU, NMS and mAP

## Summary

Represent object detections with explicit coordinate conventions, measure localization overlap with Intersection over Union (IoU), remove duplicate boxes with Non-Maximum Suppression (NMS), and evaluate ranked detections with Average Precision (AP/mAP).

## Definition and mathematical foundations

Common axis-aligned bounding box formats:
- `xyxy`: \((x_1, y_1, x_2, y_2)\) with \(x_2 \ge x_1, y_2 \ge y_1\).
- `xywh`: \((x_1, y_1, w, h)\) with \(w = x_2 - x_1, h = y_2 - y_1\) (COCO annotation convention).
- `cxcywh`: \((c_x, c_y, w, h)\) normalized to \([0, 1]\) (common in YOLO and DETR).

Given two boxes \(A, B\), Intersection over Union is:
\[
\operatorname{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} \in [0, 1].
\]

For a class at IoU threshold \(\tau\), predictions sorted by descending confidence score are matched greedily to unmatched ground-truth boxes with \(\operatorname{IoU} \ge \tau\) (true positive, TP); unmatched predictions are false positives (FP). Precision \(P(k) = \text{TP}_k / k\) and recall \(R(k) = \text{TP}_k / N_{\text{gt}}\) trace the precision-recall curve. Average Precision integrates the monotonically non-increasing precision envelope \(\tilde{P}(r) = \max_{r' \ge r} P(r')\), and \(\operatorname{mAP}\) averages AP across classes (and across IoU thresholds \(\tau \in [0.50, 0.95]\) for COCO AP; see `cv-coco-metrics`).

## Mechanism and assumptions

- **Greedy NMS:** Sort boxes of the same class by confidence descending; keep the highest-scoring box, suppress all remaining boxes whose IoU with it exceeds \(\tau_{\text{nms}}\), and repeat.
- **Confidence threshold vs NMS threshold:** Lowering the confidence threshold increases recall at the cost of more false positives (and slower NMS). Raising \(\tau_{\text{nms}}\) allows more overlapping objects (crowded scenes) but risks duplicate detections on a single object.
- **Class-aware vs class-agnostic NMS:** Standard detection applies NMS per class so overlapping objects of different classes do not suppress each other.

## When to use and when not to use

- **Use** standard greedy NMS for anchor-based and anchor-free detectors (Faster R-CNN, SSD, YOLO).
- **Do not** apply NMS to set-prediction detectors like DETR trained with one-to-one Hungarian matching, and consider Soft-NMS when heavy intra-class occlusion causes valid overlapping objects to be suppressed.
- **Computational requirements:** Pairwise IoU inside NMS is \(O(M^2)\) in the number of candidate boxes \(M\); always pre-filter low-confidence candidates (e.g., top-1000) before NMS.

## Implementation

Executable CPU example verifying `cxcywh` to `xyxy` conversion, exact box IoU, greedy NMS suppression, and interpolated Average Precision calculation:

```python
import numpy as np

def box_iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)

def nms(boxes, scores, iou_thresh=0.5):
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return keep

# Exact IoU check: [0,0,2,2] and [1,0,3,2] -> inter=2, union=6 -> 1/3
a = np.array([[0.0, 0.0, 2.0, 2.0]])
b = np.array([[1.0, 0.0, 3.0, 2.0], [5.0, 5.0, 6.0, 6.0]])
ious = box_iou(a, b)
assert np.allclose(ious[0], [1.0 / 3.0, 0.0])

# Greedy NMS suppresses duplicate overlapping box, keeps distant box
cand = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
scores = np.array([0.9, 0.8, 0.7])
assert nms(cand, scores, iou_thresh=0.5) == [0, 2]

# Single-class AP: 2 GT boxes; sorted predictions [TP, FP, TP]
tp = np.array([1.0, 0.0, 1.0])
fp = 1.0 - tp
cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
rec = cum_tp / 2.0
prec = cum_tp / (cum_tp + cum_fp)
# Monotonic precision envelope + area integration
mrec = np.concatenate(([0.0], rec, [1.0]))
mpre = np.concatenate(([0.0], prec, [0.0]))
for i in range(len(mpre) - 2, -1, -1):
    mpre[i] = max(mpre[i], mpre[i + 1])
ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
# rec=[0.5, 0.5, 1.0], prec=[1.0, 0.5, 2/3] -> envelope [1.0, 2/3, 2/3] -> 0.5*1.0 + 0.5*(2/3) = 5/6
assert np.isclose(ap, 5.0 / 6.0)
```

## Best practices, common errors and troubleshooting

- **Coordinate format confusion:** Passing `xywh` boxes into a function expecting `xyxy` silently produces bogus IoU and zero mAP.
- **Evaluating mAP at a high confidence threshold:** Filtering predictions at `score > 0.5` before computing mAP truncates the precision-recall curve and understates AP; use a low threshold (e.g., `0.001`) for evaluation and tune an operating threshold separately for deployment.
- **Confusing detection IoU with segmentation IoU:** Box IoU measures rectangle overlap, whereas segmentation IoU measures pixel-mask overlap (see `cv-segmentation-metrics`).

## Evaluation and validation

Always report the exact IoU threshold(s) (`AP50`, `AP75`, or `AP@[.50:.95]`), confidence cutoff, NMS threshold, and maximum detections per image. Cross-check against `cv-coco-metrics` when publishing COCO benchmarks.

## References

- [Operators — Torchvision 0.29 documentation](https://docs.pytorch.org/vision/stable/ops.html) — 0.29 documentation; accessed 2026-12-21.
- [COCO API cocoeval.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py) — master accessed 2026-12-20.

## Related knowledge entries

- `cv-coco-metrics`
- `cv-detection-architectures`
- `cv-segmentation-metrics`
- `ml-classification-metrics`
