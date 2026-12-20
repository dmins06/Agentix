---
{
  "id": "cv-coco-metrics",
  "title": "COCO object detection evaluation metrics",
  "domain": "computer-vision",
  "subdomain": "Object detection evaluation",
  "tags": [
    "object-detection",
    "coco",
    "average-precision",
    "iou"
  ],
  "aliases": [
    "mAP",
    "AP50",
    "AP75"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Bounding boxes",
    "Precision and recall"
  ],
  "related_entries": [
    "dl-pytorch-cnn"
  ],
  "technology_versions": {
    "cocoapi": [
      "master-accessed-2026-12-20"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "COCO API cocoeval.py",
      "url": "https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py",
      "version": "master accessed 2026-12-20; mutable branch, no immutable version claim",
      "accessed_at": "2026-12-20",
      "kind": "maintainer-source",
      "claims": [
        "Default IoU and recall thresholds, AP/AR summaries, area ranges and detection limits."
      ],
      "reuse": "Repository BSD-style license at https://raw.githubusercontent.com/cocodataset/cocoapi/master/license.txt; original paraphrase, no copied implementation."
    }
  ],
  "environment": [
    "COCO-compatible detection annotations and results; evaluator snapshot must be pinned for reproducibility"
  ],
  "verification_notes": "Substantive guidance checked against the cited accessible sources on 2026-12-20. Examples and suggested evaluation procedures have not been executed; no performance or task-correctness claim.",
  "promotion_approval": "The user explicitly requested verified representative seed entries in Phase 2 current execution scope."
}
---

# COCO object detection evaluation metrics

## Summary

COCO detection evaluation reports average precision across IoU thresholds as well as AP50, AP75 and size-specific results. Record the evaluation settings before comparing object detectors.

## Mechanism

Default bounding-box evaluation uses ten IoU thresholds from 0.50 to 0.95 in increments of 0.05, and 101 recall thresholds. AP50 and AP75 restrict the IoU threshold; they are not interchangeable with the aggregate AP. Default summaries also vary object area and maximum detections.

## Implementation

Load ground truth and detections, initialize COCOeval with `iouType="bbox"`, then call `evaluate()`, `accumulate()` and `summarize()`. This sequence was source-checked, not executed.

## Common mistakes

Do not compare numbers from different IoU settings, area ranges, detection limits or annotation splits as equivalent. Keypoint and segmentation evaluation are separate modes.

## Evaluation and validation

Record dataset split, evaluator revision and parameters. No detector was trained or scored. The accessed source uses a mutable branch; recheck before adopting a different revision.

## References

[Maintainer evaluator source](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py).
