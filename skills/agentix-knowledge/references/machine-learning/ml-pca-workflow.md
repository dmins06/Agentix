---
{
  "id": "ml-pca-workflow",
  "title": "PCA and dimensionality reduction workflows",
  "domain": "machine-learning",
  "subdomain": "PCA",
  "tags": [
    "pca",
    "dimensionality-reduction",
    "reconstruction"
  ],
  "aliases": [
    "PCA workflow",
    "principal component pipeline"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-svd-pca",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "math-svd-pca",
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
      "title": "2.5. Decomposing signals in components (matrix factorization problems) — scikit-learn 1.9.1 documentation — Exact PCA; incremental and randomized PCA; truncated SVD",
      "url": "https://scikit-learn.org/1.9/modules/decomposition.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Centering versus scaling, projection, whitening and sparse alternatives."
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

# PCA and dimensionality reduction workflows

## Summary

Fit principal components on training data, choose dimensionality using downstream validation and distinguish variance preservation from predictive relevance.

## Problem, notation and mechanism

Let \(X_c\) be training data centered by its feature mean, \(V_k\) the k right singular directions and \(Z=X_cV_k\) its scores. Reconstruction is \(ZV_k^T+\mu\), with training mean \(\mu\). Explained variance measures input spread along retained directions. It does not measure association with a target that PCA never used.

scikit-learn PCA centers automatically but does not standardize feature scales. Scaling first changes the covariance whose directions are found. Whitening rescales component scores and discards relative variance information. TruncatedSVD is a useful sparse-data alternative because it does not perform mean centering; it is not identical to centered PCA.

## Implementation and decision guidance

Put scaling, PCA and the estimator inside the same cross-validation pipeline. Choose k from resource constraints and validation performance, not solely an explained-variance threshold. Use a deterministic full SVD for small fixtures, randomized methods for larger problems with a recorded seed, and incremental processing when memory demands it. The example verifies exact reconstruction of a rank-one signal and that held-out data does not change the learned center.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.decomposition import PCA
t=np.array([-2.,-1.,0.,1.,2.])
x=np.column_stack([t,2*t])+[3.,-4.]
p=PCA(n_components=1,svd_solver="full").fit(x)
z=p.transform(x)
assert z.shape == (5,1)
np.testing.assert_allclose(p.inverse_transform(z),x,atol=1e-12)
np.testing.assert_allclose(p.explained_variance_ratio_,[1.],atol=1e-12)
mean=p.mean_.copy();p.transform([[100.,200.]])
np.testing.assert_array_equal(p.mean_,mean)
```

## Common mistakes, failure modes and limitations

PCA may remove low-variance predictive directions. Outliers can dominate covariance. Component signs are arbitrary; compare projections or reconstructed values, not fixed signed vectors. Pre-fitting PCA on all data leaks distribution information even when labels are unused.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [2.5. Decomposing signals in components (matrix factorization problems) — scikit-learn 1.9.1 documentation — Exact PCA; incremental and randomized PCA; truncated SVD](https://scikit-learn.org/1.9/modules/decomposition.html) — 1.9.1 documentation; accessed 2026-12-21.
