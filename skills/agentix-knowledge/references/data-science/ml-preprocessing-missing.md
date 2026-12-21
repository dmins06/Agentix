---
{
  "id": "ml-preprocessing-missing",
  "title": "Data preprocessing and missing values",
  "domain": "data-science",
  "subdomain": "Missing values",
  "tags": [
    "preprocessing",
    "imputation",
    "missing-values"
  ],
  "aliases": [
    "missing value imputation",
    "SimpleImputer"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-descriptive",
    "ml-learning-foundations"
  ],
  "related_entries": [
    "stats-descriptive",
    "ml-learning-foundations"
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
      "title": "8.4. Imputation of missing values — scikit-learn 1.9.1 documentation — Univariate versus multivariate imputation; SimpleImputer",
      "url": "https://scikit-learn.org/1.9/modules/impute.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Training column statistics, indicator handling and missing-value strategies."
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

# Data preprocessing and missing values

## Summary

Fit imputation on training observations, preserve missingness information and validate the transformed feature schema.

## Problem, notation and mechanism

For feature \(j\), let \(O_j\) be the training indices where its value is observed. A mean imputer stores \(\mu_j=\sum_{i\in O_j}x_{ij}/|O_j|\) and substitutes it only at missing cells. Median imputation reduces sensitivity to extreme values; categorical features require a meaningful constant or most-frequent value. A missingness indicator \(m_{ij}\) records whether the original cell was absent. Neither substitution nor its indicator recovers the unknown true value.

Univariate imputation uses one column's observed values. Multivariate approaches model a column from other columns and introduce more assumptions and computation. Missingness that depends on an unobserved outcome can bias any naive imputation. A fully missing training column has no estimated mean, so schema behavior must be chosen explicitly rather than inferred from a downstream shape error.

## Implementation and decision guidance

Convert sentinel codes to a documented missing representation, split the records, then fit the imputer inside the training pipeline. Keep an explicit feature order. Start with a simple policy and indicators, and compare alternatives within validation folds. The fixture checks training-only means, a missingness indicator, unchanged fitted state and deterministic transformation. Test a completely absent column separately before deployment.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.impute import SimpleImputer
train = np.array([[1., 10.], [3., np.nan], [5., 30.]])
imputer = SimpleImputer(strategy="mean", add_indicator=True).fit(train)
np.testing.assert_allclose(imputer.statistics_, [3., 20.])
held = np.array([[np.nan, 1000.], [9., np.nan]])
out = imputer.transform(held)
np.testing.assert_allclose(out, [[3., 1000., 0.], [9., 20., 1.]])
np.testing.assert_array_equal(out, imputer.transform(held))
np.testing.assert_allclose(imputer.statistics_, [3., 20.])
```

## Common mistakes, failure modes and limitations

Do not fit an imputer on combined train/test data or replace unknown labels as though they were observed outcomes. Zero may be a valid measurement. Indicators can change dimensionality depending on which training columns were missing; keep-empty-feature behavior and estimator support are version-specific.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [8.4. Imputation of missing values — scikit-learn 1.9.1 documentation — Univariate versus multivariate imputation; SimpleImputer](https://scikit-learn.org/1.9/modules/impute.html) — 1.9.1 documentation; accessed 2026-12-21.
