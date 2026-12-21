---
{
  "id": "ml-feature-engineering",
  "title": "Feature engineering, scaling and encoding",
  "domain": "data-science",
  "subdomain": "Feature engineering",
  "tags": [
    "scaling",
    "encoding",
    "feature-engineering"
  ],
  "aliases": [
    "StandardScaler",
    "one hot encoding"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-linear-maps",
    "ml-preprocessing-missing"
  ],
  "related_entries": [
    "math-linear-maps",
    "ml-preprocessing-missing"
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
      "title": "8.3. Preprocessing data — scikit-learn 1.9.1 documentation — Standardization; encoding categorical features",
      "url": "https://scikit-learn.org/1.9/modules/preprocessing.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Training scaling, constant features, sparse centering and unknown categories."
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

# Feature engineering, scaling and encoding

## Summary

Build consistent numerical and categorical representations with fitted training statistics and explicit unknown-category behavior.

## Problem, notation and mechanism

For numerical feature \(j\), standardization maps value \(x_j\) to \(z_j=(x_j-\mu_j)/s_j\), where \(\mu_j\) and \(s_j\) are training mean and population standard deviation. It changes distances and regularization geometry, not the underlying distribution into a Gaussian. A constant column uses a safe scale rather than division by zero.

One-hot encoding represents category \(c\) by an indicator vector over a fitted vocabulary. An arbitrary integer code instead creates an ordering and distance that many estimators will treat as real. Polynomial interactions such as \(x_1x_2\) can make a linear model express nonlinear effects but expand dimension and require appropriate regularization. Target-derived features require out-of-fold construction; simply placing a precomputed target mean into a pipeline does not remove leakage.

## Implementation and decision guidance

Use scaling for distance, kernel and regularized linear methods; trees usually do not need it. Encode nominal categories without invented order. Fit all vocabularies on training data, preserve column order, and decide what unseen categories mean. For sparse matrices avoid centering, which densifies the representation. The example checks scale parameters, zero-centered training data, unchanged test transformation and an unseen category mapping.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
x = np.array([[2., 5.], [4., 5.], [6., 5.]])
s = StandardScaler().fit(x)
np.testing.assert_allclose(s.mean_, [4., 5.])
np.testing.assert_allclose(s.transform(x).mean(axis=0), [0., 0.], atol=1e-12)
np.testing.assert_allclose(s.transform([[8., 5.]]), [[4 / np.sqrt(8/3), 0.]])
e = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit([["red"], ["blue"]])
np.testing.assert_array_equal(e.transform([["green"]]), [[0., 0.]])
assert e.transform([["red"]]).sum() == 1
```

## Common mistakes, failure modes and limitations

All-zero unknown-category encoding is ambiguous with a dropped reference category. Large rare vocabularies can dominate memory. Domain feature construction must respect prediction-time availability. Scaling is sensitive to outliers; consider robust alternatives and validate them without changing the held-out test.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [8.3. Preprocessing data — scikit-learn 1.9.1 documentation — Standardization; encoding categorical features](https://scikit-learn.org/1.9/modules/preprocessing.html) — 1.9.1 documentation; accessed 2026-12-21.
