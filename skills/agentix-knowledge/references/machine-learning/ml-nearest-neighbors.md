---
{
  "id": "ml-nearest-neighbors",
  "title": "K-Nearest Neighbors classification and regression",
  "domain": "machine-learning",
  "subdomain": "KNN",
  "tags": [
    "knn",
    "distance",
    "neighbors"
  ],
  "aliases": [
    "KNN",
    "nearest neighbors"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-linear-maps",
    "ml-feature-engineering"
  ],
  "related_entries": [
    "math-linear-maps",
    "ml-feature-engineering"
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
      "title": "1.6. Nearest Neighbors — scikit-learn 1.9.1 documentation — Nearest-neighbor classification, regression and algorithms",
      "url": "https://scikit-learn.org/1.9/modules/neighbors.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Voting, averaging, distance weighting and dimensionality limitations."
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

# K-Nearest Neighbors classification and regression

## Summary

Use a meaningful feature metric and neighborhood size for local classification or regression, with explicit ties and prediction-cost limits.

## Problem, notation and mechanism

Let \(N_k(x)\) contain the k closest training observations to query \(x\) under distance \(d\). Uniform KNN regression averages their targets. Classification chooses the class with most votes; distance weighting gives nearer records larger influence. For positive distances one common weight is \(1/d\); exact duplicates need a separate zero-distance convention.

Small k yields local, noise-sensitive decisions; large k smooths boundaries and may erase minority structure. Euclidean distance combines squared coordinate differences, so scaling directly changes the selected neighborhood. Fitting primarily retains training observations rather than learning a compact parametric boundary.

## Implementation and decision guidance

Fit scaling on training data, tune k within folds and validate the distance against domain meaning. Use a tree index for suitable low-dimensional data, but benchmark against brute force in high dimension. Inspect nearest examples to diagnose unexpected predictions. The fixture checks a hand-computable vote, an average, and rejection of more neighbors than training records.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
x = np.array([[0.], [2.], [5.], [9.]])
c = KNeighborsClassifier(n_neighbors=3).fit(x, [0,0,1,1])
assert c.predict([[1.]])[0] == 0
r = KNeighborsRegressor(n_neighbors=2).fit(x, [0.,4.,10.,18.])
np.testing.assert_allclose(r.predict([[1.]]), [2.], atol=1e-12)
try:
 KNeighborsClassifier(n_neighbors=5).fit(x,[0,0,1,1]).predict([[1.]])
except ValueError:
 pass
else:
 raise AssertionError('Invalid neighborhood size was accepted')
```

## Common mistakes, failure modes and limitations

Distance concentration weakens locality in high-dimensional spaces. Prediction cost and retained training data can be large. Duplicates, ties, arbitrary categorical integer codes and unequal scales can dominate results. KNN regression does not extrapolate beyond the convex range of neighboring labels.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.6. Nearest Neighbors — scikit-learn 1.9.1 documentation — Nearest-neighbor classification, regression and algorithms](https://scikit-learn.org/1.9/modules/neighbors.html) — 1.9.1 documentation; accessed 2026-12-21.
