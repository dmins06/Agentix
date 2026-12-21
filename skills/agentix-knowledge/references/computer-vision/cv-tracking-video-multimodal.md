---
{
  "id": "cv-tracking-video-multimodal",
  "title": "Object tracking, optical flow, multimodal vision and edge CV",
  "domain": "computer-vision",
  "subdomain": "Video and advanced vision",
  "tags": [
    "object-tracking",
    "kalman-filter",
    "optical-flow",
    "pose-estimation",
    "ocr",
    "multimodal-vision"
  ],
  "aliases": [
    "SORT DeepSORT tracking",
    "CLIP vision-language",
    "video analytics",
    "edge computer vision"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "cv-detection-foundations",
    "math-linear-maps",
    "stats-probability"
  ],
  "related_entries": [
    "cv-detection-foundations",
    "cv-classification-architectures",
    "ts-arima-state-space",
    "nlp-embeddings-similarity"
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
      "title": "Simple Online and Realtime Tracking",
      "url": "https://arxiv.org/abs/1602.00763",
      "version": "arXiv:1602.00763 (ICIP 2016)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Tracking-by-detection using a constant-velocity Kalman filter and Hungarian IoU data association."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Learning Transferable Visual Models From Natural Language Supervision",
      "url": "https://arxiv.org/abs/2103.00020",
      "version": "arXiv:2103.00020 (ICML 2021)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Contrastive image-text dual-encoder embeddings enabling zero-shot visual classification and cross-modal retrieval."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0; synthetic local object tracks."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative constant-velocity Kalman prediction + Hungarian IoU association (SORT-style) executed on CPU; optical flow, OCR, pose and CLIP concepts documented.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Object tracking, optical flow, multimodal vision and edge CV

## Summary

Extend single-frame vision to video and multimodal tasks via tracking-by-detection (Kalman filter + Hungarian association in SORT/DeepSORT), brightness-constancy optical flow, specialized heads for pose/OCR, contrastive image-text embeddings (CLIP), and lightweight edge optimization.

## Definition and mathematical foundations

- **Kalman tracking (SORT):** Models each track state \(x_k = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^T\) (center, scale/area, aspect ratio, velocities) with linear transition \(x_k = F x_{k-1} + w_k\) and observation \(z_k = H x_k + v_k\). Data association matches predicted boxes to frame detections by solving the linear assignment problem (Hungarian algorithm, `scipy.optimize.linear_sum_assignment`) on pairwise IoU cost. DeepSORT adds appearance-embedding cosine distance to survive longer occlusions.
- **Optical flow:** Assumes brightness constancy \(I(x + \Delta x, y + \Delta y, t + \Delta t) \approx I(x, y, t)\), yielding the first-order constraint \(I_x u + I_y v + I_t = 0\) (solved via local windows in Lucas-Kanade or smoothness regularization in Horn-Schunck).
- **Contrastive vision-language embeddings (CLIP):** Encodes image \(v = f_I(I)\) and text \(t = f_T(T)\) into an \(L_2\)-normalized shared space and optimizes symmetric InfoNCE cross-entropy over scaled cosine similarities \(\tau^{-1} v_i^T t_j\).

## Mechanism and assumptions

- **Tracking-by-detection:** Accuracy is bounded by the per-frame detector. Constant-velocity Kalman filters assume smooth motion between frames and break down under abrupt camera cuts or prolonged full occlusions without re-identification embeddings.
- **Pose estimation & OCR:** Keypoint/pose estimators predict spatial heatmaps or coordinates per joint; OCR pipelines typically combine text detection (polygon/box localization) with sequence recognition (CTC or attention decoder).
- **Edge CV:** Combines compact backbones (MobileNet/nano detectors), static/dynamic quantization, operator fusion, and frame skipping/tracking to meet real-time latency and memory limits.

## When to use and when not to use

- **Use SORT** for fast, low-overhead multi-object tracking when detections are reliable and occlusions are brief; **use DeepSORT/appearance features** when objects cross paths frequently.
- **Use vision-language embeddings (CLIP)** for zero-shot classification, semantic image search, and open-vocabulary filtering; **avoid** relying on zero-shot VLMs alone for fine-grained medical/industrial defects without domain fine-tuning.
- **Computational requirements:** Running heavy detectors plus appearance ReID every frame can saturate 4GB GPUs; run detection at fixed intervals and propagate intermediate frames via Kalman prediction or optical flow when latency is tight.

## Implementation

Executable CPU example implementing a minimal 2D constant-velocity Kalman predictor and Hungarian IoU association across two synthetic frames:

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def box_iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)

# Two tracks at t=0 moving by (+2, 0) and (0, +3)
F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
states = np.array([[10.0, 10.0, 2.0, 0.0], [50.0, 50.0, 0.0, 3.0]])
pred_states = states @ F.T  # predicted centers at t=1: (12, 10) and (50, 53)
pred_boxes = np.column_stack([pred_states[:, 0] - 5, pred_states[:, 1] - 5,
                              pred_states[:, 0] + 5, pred_states[:, 1] + 5])

# Frame t=1 detections presented in reversed order with small measurement noise
dets = np.array([[45.5, 48.0, 55.5, 58.0], [7.2, 5.1, 17.2, 15.1]])
iou_mat = box_iou(pred_boxes, dets)
row_ind, col_ind = linear_sum_assignment(-iou_mat)
assert list(row_ind) == [0, 1] and list(col_ind) == [1, 0]
assert (iou_mat[row_ind, col_ind] > 0.8).all()
```

## Best practices, common errors and troubleshooting

- **ID switches during occlusion:** Pure IoU trackers lose identity when boxes separate after occlusion; add appearance embeddings and track-age thresholds (`max_age`, `min_hits`).
- **Evaluating tracking with detection mAP only:** Detection mAP ignores identity preservation; evaluate tracking with MOTA, IDF1, and HOTA.
- **Unnormalized CLIP embeddings:** Forgetting to \(L_2\)-normalize image and text embeddings before dot-product similarity biases retrieval toward high-norm vectors.

## Evaluation and validation

Validate trackers with MOTA/IDF1/ID-switch counts on continuous video sequences, optical flow with End-Point Error (EPE), OCR with Character/Word Error Rate (CER/WER), and edge pipelines with end-to-end FPS and peak memory.

## References

- [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763) — arXiv:1602.00763 (ICIP 2016); accessed 2026-12-21.
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — arXiv:2103.00020 (ICML 2021); accessed 2026-12-21.

## Related knowledge entries

- `cv-detection-foundations`
- `cv-classification-architectures`
- `ts-arima-state-space`
- `nlp-embeddings-similarity`
