---
{
  "id": "ml-clustering",
  "title": "K-Means, hierarchical clustering and DBSCAN",
  "domain": "machine-learning",
  "subdomain": "Clustering",
  "tags": [
    "clustering",
    "k-means",
    "dbscan",
    "hierarchical"
  ],
  "aliases": [
    "K-Means",
    "DBSCAN",
    "hierarchical clustering"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-feature-engineering",
    "math-linear-maps"
  ],
  "related_entries": [
    "ml-feature-engineering",
    "math-linear-maps"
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
      "title": "2.3. Clustering — scikit-learn 1.9.1 documentation — K-means; hierarchical clustering; DBSCAN",
      "url": "https://scikit-learn.org/1.9/modules/clustering.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Centroid objective, linkage, density parameters and permutation-invariant evaluation."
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

# K-Means, hierarchical clustering and DBSCAN

## Summary

Select cluster geometry and density assumptions before interpreting an unsupervised partition, and test labels up to permutation.

## Problem, notation and mechanism

For observations \(x_i\), centroids \(\mu_k\) and assignments \(c_i\), K-Means minimizes \(\sum_i\|x_i-\mu_{c_i}\|^2\) by alternating assignment and mean updates. Initialization matters because the objective is nonconvex. Hierarchical agglomeration repeatedly merges clusters using a linkage criterion; Ward minimizes increases in within-cluster squared error and requires Euclidean geometry.

DBSCAN connects dense neighborhoods using radius eps and a minimum sample count (including the point itself in sklearn). Core points expand clusters, border points attach, and isolated observations receive -1. Unlike K-Means it need not assign every observation or require a cluster count. Cluster integer labels have no semantic ordering.

## Implementation and decision guidance

Scale features according to meaningful distances. Try K-Means for compact groups, hierarchical clustering for a nested structure, and DBSCAN for noise and irregular shapes with reasonably comparable density. Compare stability across resampling and parameter choices. The fixture checks two obvious groups with a permutation-invariant score, then verifies an isolated DBSCAN point. Inspect domain usefulness rather than equating low inertia with discovery of true categories.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score
x=np.array([[0.,0.],[.1,0.],[0.,.1],[5.,5.],[5.1,5.],[5.,5.1]])
y=[0,0,0,1,1,1]
k=KMeans(n_clusters=2,n_init=10,random_state=8).fit(x)
h=AgglomerativeClustering(n_clusters=2).fit_predict(x)
assert adjusted_rand_score(y,k.labels_) == 1.
assert adjusted_rand_score(y,h) == 1.
np.testing.assert_allclose(k.inertia_,4/150,atol=1e-12)
d=DBSCAN(eps=.3,min_samples=2).fit_predict(np.vstack([x,[30.,-30.]]))
assert d[-1] == -1 and len(set(d[:-1])) == 2
```

## Common mistakes, failure modes and limitations

Inertia always improves as more centroids are allowed. Variable-density data and high-dimensional distances can defeat a single DBSCAN radius. Hierarchical algorithms can require quadratic resources. Some clustering APIs cannot predict labels for new observations without refitting; define that workflow explicitly.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [2.3. Clustering — scikit-learn 1.9.1 documentation — K-means; hierarchical clustering; DBSCAN](https://scikit-learn.org/1.9/modules/clustering.html) — 1.9.1 documentation; accessed 2026-12-21.
