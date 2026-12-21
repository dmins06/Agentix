---
{
  "id": "ml-imbalance-calibration",
  "title": "Imbalanced learning, calibration and sampling",
  "domain": "machine-learning",
  "subdomain": "Evaluation metrics",
  "tags": [
    "imbalance",
    "calibration",
    "class-weights",
    "sampling"
  ],
  "aliases": [
    "imbalanced learning",
    "probability calibration",
    "class weights"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-classification-metrics",
    "stats-bayesian",
    "ml-cross-validation"
  ],
  "related_entries": [
    "ml-classification-metrics",
    "stats-bayesian",
    "ml-cross-validation"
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
      "title": "1.16. Probability calibration — scikit-learn 1.9.1 documentation — Calibration curves; disjoint calibration; sigmoid/isotonic methods",
      "url": "https://scikit-learn.org/1.9/modules/calibration.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Reliability diagrams, probability scoring limitations and calibration data separation."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Balanced accuracy and classification scoring",
      "url": "https://scikit-learn.org/1.9/modules/model_evaluation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Imbalanced-class evaluation and explicit metric interpretation."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "compute_class_weight — scikit-learn 1.9.1 documentation — Balanced formula",
      "url": "https://scikit-learn.org/1.9/modules/generated/sklearn.utils.class_weight.compute_class_weight.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Balanced class weights and class-count denominator."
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

# Imbalanced learning, calibration and sampling

## Summary

Separate class weighting and resampling from probability calibration and threshold choice, keeping all fitted steps within training folds.

## Problem, notation and mechanism

Let \(p(x)\) be a predicted positive probability. Calibration asks whether events occur with frequency p among cases assigned probability p. The binary Brier loss averages \((p_i-y_i)^2\); it measures more than calibration alone because discrimination and irreducible uncertainty also contribute. Reliability diagrams compare binned probabilities with observed frequencies.

For n records and K classes with counts \(n_c\), balanced class weights use \(n/(Kn_c)\). Weighting changes the optimization objective; oversampling changes the empirical training distribution. Neither automatically estimates deployment probabilities. Under pure prior shift and invariant class-conditional densities, posterior odds can be adjusted by the ratio of deployment prior odds to training prior odds; those assumptions must be checked.

## Implementation and decision guidance

Keep validation/test prevalence representative. Apply resampling only inside training folds, never before splitting. Evaluate precision-recall and subgroup counts, then fit calibration on disjoint or cross-validated predictions. Sigmoid calibration is constrained; isotonic calibration is flexible but needs more data. Select the operating threshold after calibration. The fixture validates balanced weights and an exactly calibrated binned population without claiming a calibration procedure always improves scores.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
y=np.array([0]*8+[1]*2)
w=compute_class_weight(class_weight="balanced",classes=np.array([0,1]),y=y)
np.testing.assert_allclose(w,[.625,2.5],atol=1e-12)
y2=np.array([0,0,0,1,0,1,1,1]);p=np.array([.25]*4+[.75]*4)
frac,mean=calibration_curve(y2,p,n_bins=2,strategy="uniform")
np.testing.assert_allclose(frac,mean,atol=1e-12)
np.testing.assert_allclose(brier_score_loss(y2,p),.1875,atol=1e-12)
```

## Common mistakes, failure modes and limitations

Synthetic minority samples do not create independent information. Too few rare events makes validation noisy. Weighting plus resampling may overcorrect. Calibration learned on an old population can fail under shift; a lower Brier score alone does not prove improved calibration.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.16. Probability calibration — scikit-learn 1.9.1 documentation — Calibration curves; disjoint calibration; sigmoid/isotonic methods](https://scikit-learn.org/1.9/modules/calibration.html) — 1.9.1 documentation; accessed 2026-12-21.
- [3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Balanced accuracy and classification scoring](https://scikit-learn.org/1.9/modules/model_evaluation.html) — 1.9.1 documentation; accessed 2026-12-21.
- [compute_class_weight — scikit-learn 1.9.1 documentation — Balanced formula](https://scikit-learn.org/1.9/modules/generated/sklearn.utils.class_weight.compute_class_weight.html) — 1.9.1 documentation; accessed 2026-12-21.
