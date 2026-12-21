---
{
  "id": "ml-svm-kernels",
  "title": "Support Vector Machines and kernel methods",
  "domain": "machine-learning",
  "subdomain": "SVM",
  "tags": [
    "svm",
    "kernels",
    "margin"
  ],
  "aliases": [
    "SVM",
    "support vector machine",
    "RBF kernel"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-constrained-optimization",
    "ml-feature-engineering"
  ],
  "related_entries": [
    "math-constrained-optimization",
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
      "title": "1.4. Support Vector Machines — scikit-learn 1.9.1 documentation — Classification, kernels and mathematical formulation",
      "url": "https://scikit-learn.org/1.9/modules/svm.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Margin tradeoff, RBF parameters, support vectors and scaling considerations."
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

# Support Vector Machines and kernel methods

## Summary

Choose linear or kernel SVMs by boundary shape, sample size and margin regularization; tune scaling, C and gamma together.

## Problem, notation and mechanism

For labels \(y_i\in\{-1,1\}\), a linear soft-margin SVM balances \(\frac12\|w\|^2+C\sum_i\max(0,1-y_i(w^Tx_i+b))\). The hinge term penalizes points inside or across the margin. A positive-semidefinite kernel \(K(x,z)\) replaces an explicit feature-space inner product. The RBF kernel is \(\exp(-\gamma\|x-z\|^2)\), with \(\gamma>0\) determining locality. The decision function sums kernel responses from support vectors.

Large C discourages margin violations and can overfit; large gamma creates highly local boundaries. A kernel is not merely an arbitrary similarity: invalid Gram matrices can undermine the convex optimization interpretation. A decision score is not a calibrated probability.

## Implementation and decision guidance

Scale continuous features within training folds. Try a linear model for large sparse inputs and an RBF SVC for modest nonlinear problems. Search C and gamma on validation folds, then measure prediction latency and support-vector count. The XOR fixture demonstrates nonlinear separation and checks kernel symmetry and positive semidefiniteness numerically; it is a capacity check, not a generalization experiment.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics.pairwise import rbf_kernel
x = np.array([[-1.,-1.], [-1.,1.], [1.,-1.], [1.,1.]])
y = np.array([0, 1, 1, 0])
m = SVC(C=10., gamma=1.).fit(x,y)
np.testing.assert_array_equal(m.predict(x),y)
k = rbf_kernel(x,gamma=1.)
np.testing.assert_allclose(k,k.T,atol=1e-12)
assert np.linalg.eigvalsh(k).min() >= -1e-12
assert m.support_vectors_.shape[1] == 2
```

## Common mistakes, failure modes and limitations

Kernel matrices scale quadratically in sample count; fitting may be much more expensive. Unscaled dimensions dominate RBF distance. Probability fitting adds computation and must use independent calibration evidence. SVC and LinearSVC differ in solvers, losses and multiclass handling.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.4. Support Vector Machines — scikit-learn 1.9.1 documentation — Classification, kernels and mathematical formulation](https://scikit-learn.org/1.9/modules/svm.html) — 1.9.1 documentation; accessed 2026-12-21.
