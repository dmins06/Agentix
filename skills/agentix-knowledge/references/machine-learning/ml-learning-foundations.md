---
{
  "id": "ml-learning-foundations",
  "title": "Learning paradigms, generalization and bias-variance",
  "domain": "machine-learning",
  "subdomain": "Supervised learning",
  "tags": [
    "generalization",
    "bias-variance",
    "learning-curves"
  ],
  "aliases": [
    "learning paradigms",
    "bias variance tradeoff"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-estimation",
    "stats-probability"
  ],
  "related_entries": [
    "stats-estimation",
    "stats-probability"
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
      "title": "3.5. Validation curves: plotting scores to evaluate models — scikit-learn 1.9.1 documentation — Bias/variance introduction; validation and learning curves",
      "url": "https://scikit-learn.org/1.9/modules/learning_curve.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Capacity, training/validation gaps and held-out evaluation."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "1.14. Semi-supervised learning — scikit-learn 1.9.1 documentation — Definition and assumptions",
      "url": "https://scikit-learn.org/1.9/modules/semi_supervised.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Labeled and unlabeled training observations and additional distribution assumptions."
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

# Learning paradigms, generalization and bias-variance

## Summary

Choose a learning objective and diagnose underfitting or overfitting using separate training and validation evidence.

## Problem, notation and mechanism

Let training data be \(D=\{(x_i,y_i)\}_{i=1}^n\), predictor \(f_D\), loss \(L\), and deployment distribution \(P\). Empirical risk averages \(L(y_i,f_D(x_i))\); population risk is its expectation over fresh draws from \(P\). Supervised learning uses observed targets, unsupervised learning seeks structure without those targets, semi-supervised learning combines labeled and unlabeled observations, and self-supervised learning constructs a prediction target from the data itself. A constructed target is useful only insofar as it teaches the downstream task.

For squared loss, write \(y=f_*(x)+\epsilon\), with zero-mean noise independent of the training sample and conditional variance \(\sigma^2\). At fixed \(x\), expected prediction error decomposes into squared bias, variance across training datasets, and \(\sigma^2\). A single train/test gap does not estimate this decomposition. Learning curves instead show how scores change with training size; validation curves change a complexity parameter. Both diagnose symptoms, not their unique causes.

## Implementation and decision guidance

Choose the deployment unit and prediction time before splitting. Start with a constant baseline, train a small candidate, and compare train and held-out loss. Use validation data to select complexity and reserve the final test for one assessment. A persistent high training loss suggests insufficient capacity or failed optimization; a large gap also warrants checking shifts and duplicate entities. The example isolates capacity on noiseless quadratic data; it is deliberately not a claim that polynomial fitting is generally best.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
x = np.linspace(-1, 1, 21).reshape(-1, 1)
y = x[:, 0] ** 2
xt = np.linspace(-0.95, 0.95, 20).reshape(-1, 1)
yt = xt[:, 0] ** 2
linear = LinearRegression().fit(x, y)
quadratic = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(x, y)
assert np.mean((linear.predict(xt) - yt) ** 2) > 0.05
np.testing.assert_allclose(quadratic.predict(xt), yt, atol=1e-12)
assert set(x[:, 0]).isdisjoint(set(xt[:, 0]))
```

## Common mistakes, failure modes and limitations

Random splits are invalid for many temporal or grouped tasks. More data cannot repair a missing predictive feature or target leakage. Low training error alone says nothing about future performance; generalization under distribution shift requires additional evidence.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [3.5. Validation curves: plotting scores to evaluate models — scikit-learn 1.9.1 documentation — Bias/variance introduction; validation and learning curves](https://scikit-learn.org/1.9/modules/learning_curve.html) — 1.9.1 documentation; accessed 2026-12-21.
- [1.14. Semi-supervised learning — scikit-learn 1.9.1 documentation — Definition and assumptions](https://scikit-learn.org/1.9/modules/semi_supervised.html) — 1.9.1 documentation; accessed 2026-12-21.
