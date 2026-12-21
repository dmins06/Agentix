---
{
  "id": "ml-leakage-pipelines",
  "title": "Data leakage and reproducible pipelines",
  "domain": "data-science",
  "subdomain": "Data leakage",
  "tags": [
    "leakage",
    "pipelines",
    "train-test-separation"
  ],
  "aliases": [
    "data leakage",
    "reproducible pipeline"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-preprocessing-missing",
    "ml-feature-engineering",
    "stats-experiments"
  ],
  "related_entries": [
    "ml-preprocessing-missing",
    "ml-feature-engineering",
    "stats-experiments"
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
      "title": "12. Common pitfalls and recommended practices — scikit-learn 1.9.1 documentation — Data leakage; inconsistent preprocessing; controlling randomness",
      "url": "https://scikit-learn.org/1.9/common_pitfalls.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Fit transformations only on training data; pipeline and reproducibility boundaries."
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

# Data leakage and reproducible pipelines

## Summary

Keep learned transformations inside each training fold and test fitted-state independence from held-out data.

## Problem, notation and mechanism

Let \(I_{train}\) and \(I_{test}\) be disjoint index sets. A valid fitted transform \(T_{train}\) depends only on records in \(I_{train}\); predictions are \(f_{train}(T_{train}(x))\). Fitting \(T\) on the union transmits held-out information even when target labels are omitted. A pipeline makes the fit/transform boundary explicit and is cloned inside cross-validation.

Feature selection, imputation and dimensionality reduction all estimate state and must obey the same boundary. Separating rows is insufficient if the same patient, device, future timestamp or duplicate appears on both sides. Reproducibility requires recording the split, feature definitions, randomness and package versions, not just a seed.

## Implementation and decision guidance

Define the prediction timestamp and independent sampling unit. Split raw observations before fitting transforms; pass the full pipeline into model selection. At inference call predict or transform, never fit_transform. Check fitted statistics against independently computed training values. The fixture uses extreme held-out values to expose accidental refitting and checks clone determinism. For grouped data replace ordinary folds with group-disjoint folds; for forecasting use a temporal protocol.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.base import clone
x = np.arange(8., dtype=float).reshape(-1, 1)
y = 2*x[:, 0] + 1
p = make_pipeline(StandardScaler(), Ridge(alpha=0.1)).fit(x, y)
held = np.array([[1000.], [2000.]])
mean_before = p[0].mean_.copy()
a = p.predict(held)
np.testing.assert_allclose(mean_before, [3.5])
np.testing.assert_array_equal(p[0].mean_, mean_before)
np.testing.assert_allclose(a, clone(p).fit(x, y).predict(held), rtol=1e-12)
assert not np.allclose(mean_before, np.vstack([x, held]).mean(axis=0))
```

## Common mistakes, failure modes and limitations

Pipelines cannot detect a future-derived input column, mislabeled timestamps, duplicates or tuning repeatedly against the final test. Reproducible leakage is still leakage. Save preprocessing together with the estimator and validate the serving schema; saving only the classifier changes the function being evaluated.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [12. Common pitfalls and recommended practices — scikit-learn 1.9.1 documentation — Data leakage; inconsistent preprocessing; controlling randomness](https://scikit-learn.org/1.9/common_pitfalls.html) — 1.9.1 documentation; accessed 2026-12-21.
