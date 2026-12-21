---
{
  "id": "ml-cross-validation",
  "title": "Cross-validation and hyperparameter optimization",
  "domain": "machine-learning",
  "subdomain": "Cross-validation",
  "tags": [
    "cross-validation",
    "hyperparameters",
    "group-splits"
  ],
  "aliases": [
    "cross validation",
    "hyperparameter search",
    "GridSearchCV"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-leakage-pipelines",
    "ml-learning-foundations"
  ],
  "related_entries": [
    "ml-leakage-pipelines",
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
      "title": "3.1. Cross-validation: evaluating estimator performance — scikit-learn 1.9.1 documentation — Group and temporal validation; held-out evaluation",
      "url": "https://scikit-learn.org/1.9/modules/cross_validation.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Independence-aware folds and held-out performance."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "3.2. Tuning the hyper-parameters of an estimator — scikit-learn 1.9.1 documentation — Grid/randomized search; model development and evaluation",
      "url": "https://scikit-learn.org/1.9/modules/grid_search.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Parameter search, selection bias and nested evaluation."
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

# Cross-validation and hyperparameter optimization

## Summary

Choose validation folds that match deployment independence and separate hyperparameter selection from final performance estimation.

## Problem, notation and mechanism

Let folds \(V_k\) partition development records and \(T_k\) be their training complements. For hyperparameters \(\lambda\), a validation estimate averages losses \(L(y_i,f_{T_k,\lambda}(x_i))\) over held-out records. Optimizing \(\lambda\) on those losses makes the winning score optimistic. Nested cross-validation adds outer test folds; a reserved final test is another valid evaluation design.

Stratification preserves class proportions but does not enforce entity independence. Group folds keep entities apart, while time-aware folds enforce temporal order. Every learned transformation belongs inside the estimator being cloned for each split. A random seed makes a chosen split reproducible, not necessarily valid.

## Implementation and decision guidance

Choose groups, time boundaries and metric first. Search a small justified parameter space: grid search enumerates combinations, randomized search samples candidates from declared distributions. Record budgets and refit policy. The fixture uses repeated entity identifiers and asserts group disjointness before a pipeline search. Its development score is not reported as unbiased final performance.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
x=np.arange(24.,dtype=float).reshape(-1,1);y=2*x[:,0]+1
groups=np.repeat(np.arange(8),3);cv=GroupKFold(n_splits=4)
for tr,va in cv.split(x,y,groups):
 assert set(groups[tr]).isdisjoint(groups[va])
m=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":[.01,1.]},cv=cv,scoring="neg_mean_squared_error",n_jobs=1)
m.fit(x,y,groups=groups)
assert len(m.cv_results_["params"])==2
assert m.best_params_["ridge__alpha"] in [.01,1.]
np.testing.assert_allclose(m.best_estimator_[0].mean_,x.mean(axis=0),atol=1e-12)
```

## Common mistakes, failure modes and limitations

Do not shuffle forecasting data indiscriminately. Nested folds with too few examples of a class can fail. Repeatedly inspecting the final test effectively makes it validation data. Parallel search may oversubscribe CPU/BLAS threads; cap workers and memory.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [3.1. Cross-validation: evaluating estimator performance — scikit-learn 1.9.1 documentation — Group and temporal validation; held-out evaluation](https://scikit-learn.org/1.9/modules/cross_validation.html) — 1.9.1 documentation; accessed 2026-12-21.
- [3.2. Tuning the hyper-parameters of an estimator — scikit-learn 1.9.1 documentation — Grid/randomized search; model development and evaluation](https://scikit-learn.org/1.9/modules/grid_search.html) — 1.9.1 documentation; accessed 2026-12-21.
