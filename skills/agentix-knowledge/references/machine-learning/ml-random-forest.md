---
{
  "id": "ml-random-forest",
  "title": "Random Forest training and evaluation",
  "domain": "machine-learning",
  "subdomain": "Random Forest",
  "tags": [
    "random-forest",
    "trees",
    "feature-subsampling"
  ],
  "aliases": [
    "Random Forest",
    "randomized tree ensemble"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-decision-trees",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "ml-decision-trees",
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
      "title": "1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking — scikit-learn 1.9.1 documentation — Random forests; parameters; importance evaluation",
      "url": "https://scikit-learn.org/1.9/modules/ensemble.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Bootstrap and feature randomness; averaged class probabilities; importance caveats."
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

# Random Forest training and evaluation

## Summary

Combine bootstrapped trees with feature subsampling to stabilize predictions, while keeping validation and probability semantics explicit.

## Problem, notation and mechanism

Let \(T_b(x)\) denote tree b and B the number of trees. A regression forest predicts \(B^{-1}\sum_bT_b(x)\). For scikit-learn classification, each tree returns a class probability vector and the forest averages those vectors before taking the largest component. It is therefore not necessarily a majority vote of hard class labels.

Bootstrap samples change training records; random candidate features at each split decorrelate the trees further. This diversity can reduce variance at a cost in individual-tree strength. Out-of-bag predictions use trees whose bootstrap sample omitted the evaluated record. They are useful diagnostics for independent observations, not a substitute for a deployment-matched temporal or grouped holdout.

## Implementation and decision guidance

Start with a bounded number of trees and minimum leaf size. Tune max_features and tree complexity using appropriate folds. Inspect validation loss, prediction cost and stability before increasing tree count. Compare permutation importance on held-out data rather than treating training impurity importance as definitive. The fixture independently recomputes the probability average and checks repeatability.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
x = np.array([[i, i%3] for i in range(30)],dtype=float)
y = (x[:,0] >= 15).astype(int)
args = dict(n_estimators=12,max_depth=3,random_state=9,n_jobs=1)
f = RandomForestClassifier(**args).fit(x,y)
q = np.array([[4.,1.],[24.,0.]])
expected = np.mean([t.predict_proba(q) for t in f.estimators_],axis=0)
np.testing.assert_allclose(f.predict_proba(q),expected,atol=1e-12)
np.testing.assert_array_equal(f.predict(q),[0,1])
np.testing.assert_allclose(f.predict_proba(q),RandomForestClassifier(**args).fit(x,y).predict_proba(q),atol=1e-12)
```

## Common mistakes, failure modes and limitations

Extra trees do not remove shared bias or leakage. Deep forests can consume substantial memory. Out-of-bag estimates may be invalid for duplicated entities or time dependencies. Class imbalance and uncalibrated probabilities require separate evaluation.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking — scikit-learn 1.9.1 documentation — Random forests; parameters; importance evaluation](https://scikit-learn.org/1.9/modules/ensemble.html) — 1.9.1 documentation; accessed 2026-12-21.
