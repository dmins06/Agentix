---
{
  "id": "ml-linear-logistic",
  "title": "Linear and logistic regression implementation",
  "domain": "machine-learning",
  "subdomain": "Linear and logistic regression",
  "tags": [
    "linear-regression",
    "logistic-regression",
    "regularization"
  ],
  "aliases": [
    "logistic regression implementation",
    "OLS pipeline"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-regression",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "stats-regression",
    "ml-leakage-pipelines"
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
      "title": "1.1. Linear Models — scikit-learn 1.9.1 documentation — Ordinary least squares, ridge and binary logistic regression",
      "url": "https://scikit-learn.org/1.9/modules/linear_model.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Least-squares and penalized objectives, sigmoid probability, solver conventions."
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

# Linear and logistic regression implementation

## Summary

Implement linear prediction and binary logistic classification with fitted preprocessing, regularization and explicit probability semantics.

## Problem, notation and mechanism

Let \(X\) have one row per sample, \(y\) be the target, \(w\) coefficients and \(b\) an intercept. Least squares minimizes \(\|Xw+b-y\|_2^2\); ridge adds \(\alpha\|w\|_2^2\) for nonnegative strength \(\alpha\). The intercept is usually not penalized. Use a solver rather than forming a matrix inverse.

For binary labels, logit \(z_i=x_i^Tw+b\) maps to probability \(p_i=1/(1+e^{-z_i})\). Logistic fitting minimizes binary cross-entropy plus a chosen penalty. The positive-probability column follows the estimator's classes_, not an assumed business label. In scikit-learn, larger C weakens logistic regularization; alpha in Ridge has the opposite direction. A decision threshold converts probability to an action and need not be 0.5.

## Implementation and decision guidance

Use linear regression for continuous outcomes when a linear conditional mean is a credible baseline. Use logistic regression for binary labels and a linear log-odds boundary. Scale before penalized fitting; choose penalty and solver together. Check convergence and evaluate on held-out observations. The example independently recovers a known affine relation and compares logistic probabilities with the sigmoid of its decision function.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
x = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
r = LinearRegression().fit(x, 4*x[:, 0]-2)
np.testing.assert_allclose(r.predict([[0.5], [4.]]), [0., 14.], atol=1e-12)
y = (x[:, 0] > 0).astype(int)
c = LogisticRegression(C=1., max_iter=200).fit(x, y)
np.testing.assert_allclose(c.predict_proba(x)[:, 1], expit(c.decision_function(x)), atol=1e-12)
np.testing.assert_array_equal(c.predict(x), y)
assert list(c.classes_) == [0, 1]
```

## Common mistakes, failure modes and limitations

Perfect separation can make unregularized logistic coefficients diverge. Correlated predictors make individual coefficients unstable even when predictions are stable. Predictive coefficients are not causal effects. The tiny separable fixture verifies API mathematics, not out-of-sample accuracy.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.1. Linear Models — scikit-learn 1.9.1 documentation — Ordinary least squares, ridge and binary logistic regression](https://scikit-learn.org/1.9/modules/linear_model.html) — 1.9.1 documentation; accessed 2026-12-21.
