---
{
  "id": "ml-classification-metrics",
  "title": "Classification metrics and decision thresholds",
  "domain": "machine-learning",
  "subdomain": "Evaluation metrics",
  "tags": [
    "classification",
    "precision",
    "recall",
    "thresholds"
  ],
  "aliases": [
    "classification metrics",
    "decision threshold",
    "precision recall"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-hypothesis-tests",
    "ml-linear-logistic"
  ],
  "related_entries": [
    "stats-hypothesis-tests",
    "ml-linear-logistic"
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
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Classification metrics: confusion matrix, precision/recall, ROC",
      "url": "https://scikit-learn.org/1.9/modules/model_evaluation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Metric denominators, class aggregation and score/decision distinctions."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU; synthetic or bundled local data; no dataset downloads."
  ],
  "verification_notes": "Listed source sections manually reviewed; authored CPU example assertions executed successfully. Representative behavior only; no human acceptance or universal correctness claim.",
  "promotion_approval": "User Phase 2.4 brief authorizes scoped reviewed entries; human acceptance remains pending."
}
---

# Classification metrics and decision thresholds

## Summary

Evaluate ranking, probabilities and thresholded decisions separately, using explicit positive labels and class prevalence.

## Problem, notation and mechanism

Let TP, FP and FN count true positives, false positives and false negatives. Precision is \(TP/(TP+FP)\), recall is \(TP/(TP+FN)\), and F1 is their harmonic mean when denominators are defined. A threshold t converts score p into decision \(p\ge t\). Lowering t usually increases recall and the number of positive predictions; precision need not change monotonically.

ROC-AUC evaluates pairwise ranking across positive and negative observations, not calibration. Precision-recall curves expose positive-class performance and depend strongly on prevalence. Macro averages weight classes equally; micro averages pool decisions. Log loss evaluates probabilities, whereas accuracy evaluates one thresholded decision rule.

## Implementation and decision guidance

Declare the positive label and handling of undefined divisions. Select a threshold on validation data using error costs or capacity constraints, then freeze it for final evaluation. Include a confusion matrix, prevalence and per-class metrics. The fixture derives TP/FP/FN by hand and shows how a lower threshold changes recall. Ranking scores do not imply a deployment-ready operating point.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score,roc_auc_score
y=np.array([0,0,1,1]);p=np.array([.1,.6,.4,.9]);pred=p>=.5
np.testing.assert_array_equal(confusion_matrix(y,pred),[[1,1],[1,1]])
assert precision_score(y,pred)==recall_score(y,pred)==f1_score(y,pred)==.5
assert recall_score(y,p>=.3)==1.
np.testing.assert_allclose(roc_auc_score(y,p),.75,atol=1e-12)
```

## Common mistakes, failure modes and limitations

Accuracy can hide failure on a rare class. Tuning thresholds on the test set biases results. Binary average precision is not COCO mAP: averaging units, matching and interpolation differ. Finite samples make tail performance uncertain; report counts alongside ratios.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Classification metrics: confusion matrix, precision/recall, ROC](https://scikit-learn.org/1.9/modules/model_evaluation.html) — 1.9.1 documentation; accessed 2026-12-21.
