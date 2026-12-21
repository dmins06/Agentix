---
{
  "id": "ml-bagging",
  "title": "Bagging and ensemble variance reduction",
  "domain": "machine-learning",
  "subdomain": "Ensemble learning",
  "tags": [
    "bagging",
    "bootstrap",
    "ensemble-variance"
  ],
  "aliases": [
    "bagging",
    "bootstrap aggregation"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-monte-carlo",
    "ml-decision-trees"
  ],
  "related_entries": [
    "stats-monte-carlo",
    "ml-decision-trees"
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
      "title": "1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking — scikit-learn 1.9.1 documentation — Bagging meta-estimator",
      "url": "https://scikit-learn.org/1.9/modules/ensemble.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Bootstrap aggregation, sampling variants and base-estimator tradeoffs."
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

# Bagging and ensemble variance reduction

## Summary

Average unstable predictors trained on resampled data and distinguish reducible independent variation from shared prediction errors.

## Problem, notation and mechanism

Let B predictors at a fixed input each have variance \(\sigma^2\) and common pairwise correlation \(\rho\). Expanding the covariance of their average gives \(\operatorname{Var}(\bar T)=\sigma^2[\rho+(1-\rho)/B]\). With independent errors, variance shrinks as \(1/B\); positive common correlation creates a floor. This equal-variance model is an illustration, not an estimator of an actual ensemble's uncertainty.

Bagging trains base estimators on bootstrap samples and aggregates predictions. Sampling without replacement is a different scheme. Feature subsampling can add diversity, but may remove essential signals. A stable base estimator may gain little from resampling.

## Implementation and decision guidance

Use bagging when individual models vary strongly under resampling. Keep preprocessing inside each fitted base estimator when evaluating out-of-bag behavior. Tune sampling fraction and base capacity using a held-out protocol. The fixture checks the covariance identity algebraically and independently averages the fitted regressors, without asserting that every dataset benefits.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
B, rho, variance = 5, .3, 2.
cov = variance*((1-rho)*np.eye(B)+rho*np.ones((B,B)))
a = np.ones(B)/B
np.testing.assert_allclose(a@cov@a,variance*(rho+(1-rho)/B),atol=1e-12)
x = np.arange(20.).reshape(-1,1);y = np.sin(x[:,0])
m = BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=3),n_estimators=B,random_state=3,n_jobs=1).fit(x,y)
q = np.array([[2.5],[7.5]])
pred = [t.predict(q[:,cols]) for t,cols in zip(m.estimators_,m.estimators_features_)]
np.testing.assert_allclose(m.predict(q),np.mean(pred,axis=0),atol=1e-12)
```

## Common mistakes, failure modes and limitations

Bootstrap independence assumptions do not fit serial or clustered observations without an adapted resampling unit. Averaging systematically wrong predictors does not restore validity. Confidence intervals from bootstrap predictions require a separate statistical argument and should not be inferred from ensemble spread alone.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking — scikit-learn 1.9.1 documentation — Bagging meta-estimator](https://scikit-learn.org/1.9/modules/ensemble.html) — 1.9.1 documentation; accessed 2026-12-21.
