---
{
  "id": "ml-regression-metrics",
  "title": "Regression metrics and residual diagnostics",
  "domain": "machine-learning",
  "subdomain": "Evaluation metrics",
  "tags": [
    "regression",
    "residuals",
    "mae",
    "rmse"
  ],
  "aliases": [
    "regression metrics",
    "residual diagnostics"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-regression",
    "ml-linear-logistic"
  ],
  "related_entries": [
    "stats-regression",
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
      "title": "3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Regression metrics: R-squared, MAE, MSE, percentage error",
      "url": "https://scikit-learn.org/1.9/modules/model_evaluation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Loss definitions, target functionals and constant-target limitations."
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

# Regression metrics and residual diagnostics

## Summary

Match regression losses to the target decision and inspect residual structure rather than reducing model assessment to a single R-squared value.

## Problem, notation and mechanism

For observed targets \(y_i\), predictions \(\hat y_i\), residuals \(e_i=y_i-\hat y_i\) and sample size n, MAE is \(n^{-1}\sum_i|e_i|\), MSE is \(n^{-1}\sum_i e_i^2\), and RMSE is the square root of MSE. Squared error emphasizes large deviations; absolute error is less sensitive to extremes. Under suitable integrability conditions their population optima are the conditional mean and a conditional median respectively.

With evaluation-set mean \(\bar y\), \(R^2=1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2\) when the denominator is positive. It can be negative on new data. Constant targets need explicit handling. Residual trends, changing spread or serial dependence can reveal omitted structure that an average metric hides.

## Implementation and decision guidance

Choose the metric before model selection and retain physical units in reporting. Inspect held-out residuals against predicted values, important features, subgroups and time. Compare with a meaningful baseline. The fixture checks MAE, MSE and RMSE against arithmetic values and confirms a bad predictor can have negative R-squared. Statistical inference assumptions are covered by the linked regression foundation.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
y=np.array([1.,2.,4.]);p=np.array([1.,3.,2.]);e=y-p
np.testing.assert_allclose(mean_absolute_error(y,p),1.,atol=1e-12)
np.testing.assert_allclose(mean_squared_error(y,p),5/3,atol=1e-12)
np.testing.assert_allclose(root_mean_squared_error(y,p),np.sqrt(5/3),atol=1e-12)
assert r2_score(y,np.full(3,20.)) < 0
np.testing.assert_allclose(e,[0.,-1.,2.],atol=1e-12)
```

## Common mistakes, failure modes and limitations

Percentage errors are unstable near zero targets. Aggregating across scales can hide failures. Training residual orthogonality for OLS does not prove future residual independence or homoscedasticity. A high R-squared is neither causality nor calibrated uncertainty.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [3.4. Metrics and scoring: quantifying the quality of predictions — scikit-learn 1.9.1 documentation — Regression metrics: R-squared, MAE, MSE, percentage error](https://scikit-learn.org/1.9/modules/model_evaluation.html) — 1.9.1 documentation; accessed 2026-12-21.
