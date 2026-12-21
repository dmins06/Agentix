---
{
  "id": "math-svd-pca",
  "title": "Eigenvectors, SVD and principal component analysis",
  "domain": "mathematics",
  "subdomain": "Linear algebra",
  "tags": [
    "eigenvalues",
    "svd",
    "pca",
    "decomposition"
  ],
  "aliases": [
    "SVD",
    "PCA",
    "eigendecomposition",
    "principal components"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Matrix multiplication, orthogonality and sample covariance"
  ],
  "related_entries": [
    "math-linear-maps",
    "math-projections"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "NumPy linalg.eigh \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.eigh.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Real symmetric/Hermitian requirement and eigenvectors in columns."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.svd \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.svd.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Reduced factors, descending singular values and relation to Gram eigenvectors in Notes."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "scikit-learn PCA \u2014 description and attributes",
      "url": "https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html",
      "version": "1.6.1",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Centered but not automatically scaled inputs; components and explained variance."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Eigenvectors, SVD and principal component analysis

## Summary

SVD decomposes a rectangular matrix into orthogonal directions and nonnegative scales. Applied to centered observations, its right singular vectors are PCA directions; squared singular values determine explained variance.

## Definition and notation

Let \(A\) be a square real matrix, \(v\ne0\) an eigenvector and \(\lambda\) its eigenvalue. Let \(X\in\mathbb R^{n\times d}\) contain \(n>1\) observations with each column centered. Write \(U,V\) for orthonormal singular vectors, \(s_i\) for singular values in descending order, and \(C\) for sample covariance.

## Formula and mechanism

\[
Av=\lambda v,\qquad X=U\operatorname{diag}(s)V^T,\qquad
C=\frac{X^TX}{n-1}=V\operatorname{diag}\!\left(\frac{s_i^2}{n-1}\right)V^T.
\]

A symmetric matrix has an orthonormal eigenbasis. General square matrices need not have a real eigenbasis or even enough eigenvectors. SVD exists for rectangular matrices and gives principal axes without constructing covariance. Scores on the first \(k\) axes are \(XV_k\); their reconstruction is \(XV_kV_k^T\). Low-rank truncation retains directions of greatest sample variance, not necessarily greatest predictive relevance.

## Applications and implementation

PCA can compress correlated features or inspect embedding anisotropy. Fit the mean and axes on training data; apply that same transformation to validation data. Feature scaling changes the optimization geometry and must reflect the task.

```python
import numpy as np
X = np.array([[1., 2.], [2., 4.], [3., 6.], [4., 8.]])
X = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(X, full_matrices=False)
np.testing.assert_allclose((U * s) @ Vt, X, atol=1e-12)
C = X.T @ X / (len(X)-1)
eigenvalues, vectors = np.linalg.eigh(C)
np.testing.assert_allclose(C @ vectors, vectors * eigenvalues, atol=1e-12)
np.testing.assert_allclose(eigenvalues[::-1], s*s/(len(X)-1), atol=1e-12)
reconstruction = (X @ Vt[:1].T) @ Vt[:1]
np.testing.assert_allclose(reconstruction, X, atol=1e-12)
assert np.isclose(s[0]**2 / np.sum(s*s), 1.)
```

## Mistakes and limitations

NumPy returns `Vt` (conjugate transpose for complex inputs), not `V`. `eigh` orders eigenvalues ascending, whereas `svd` orders singular values descending. Signs are arbitrary, and repeated values permit rotations within the corresponding subspace. Compare reconstructions or subspaces instead of exact vectors. Uncentered SVD is not ordinary centered PCA; zero total variance makes variance ratios undefined.

## Evaluation and validation

The example independently compares covariance eigenvalues with singular-value variances and checks reconstruction. It does not establish PCA usefulness on a real prediction task or validate a scikit-learn execution.

## References

- [NumPy linalg.eigh — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.eigh.html) — 2.4; checked 2026-12-20. Real symmetric/Hermitian requirement and eigenvectors in columns.
- [NumPy linalg.svd — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.svd.html) — 2.4; checked 2026-12-20. Reduced factors, descending singular values and relation to Gram eigenvectors in Notes.
- [scikit-learn PCA — description and attributes](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html) — 1.6.1; checked 2026-12-20. Centered but not automatically scaled inputs; components and explained variance.

## Related knowledge

`math-linear-maps`, `math-projections`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
