---
{
  "id": "math-factorization-conditioning",
  "title": "QR, Cholesky and numerical conditioning",
  "domain": "mathematics",
  "subdomain": "Linear algebra",
  "tags": [
    "qr",
    "cholesky",
    "conditioning",
    "positive-definite"
  ],
  "aliases": [
    "condition number",
    "positive definite matrices"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Norms and least squares"
  ],
  "related_entries": [
    "math-projections",
    "math-svd-pca"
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
      "title": "NumPy linalg.qr \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.qr.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Reduced QR shapes and orthonormal/triangular factors."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.cholesky \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.cholesky.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Positive-definite input; symmetry is not checked automatically."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.cond \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.cond.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Condition number definition and spectral-norm option."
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

# QR, Cholesky and numerical conditioning

## Summary

Choose a factorization for the matrix structure: QR for full-column-rank least squares, Cholesky for symmetric positive-definite systems, and SVD when rank is uncertain. Conditioning measures sensitivity of a problem, distinct from stability of its solver.

## Definition and notation

Let \(A\in\mathbb R^{m\times n}\) have independent columns with \(m\ge n\), \(Q\) have orthonormal columns, and \(R\) be upper triangular. Let \(S\in\mathbb R^{n\times n}\) be symmetric, \(z\) a nonzero vector, and \(L\) lower triangular. The largest/smallest singular values are \(s_{\max},s_{\min}\).

## Formula and mechanism

\[
A=QR,\quad Q^TQ=I;\qquad
S\text{ positive definite}\iff z^TSz>0\ \text{for every }z\ne0;
\qquad S=LL^T.
\]

Solve least squares via \(R\hat w=Q^Tb\), where \(b\) is the target. Cholesky solves \(Sx=b\) with two triangular solves. For an invertible square matrix, its spectral condition number is
\[
\kappa_2(S)=\|S\|_2\|S^{-1}\|_2=s_{\max}/s_{\min}.
\]

With fixed \(S\), relative right-hand-side perturbations may amplify by up to \(\kappa_2(S)\) in the solution. A stable solver can still return an inaccurate solution to an ill-conditioned problem. For full-column-rank \(A\), forming \(A^TA\) squares the spectral condition number.

## Applications and implementation

QR supports regression; Cholesky supports covariance-based Gaussian calculations. Check symmetry explicitly before Cholesky; reading only one triangle can hide inconsistent input.

```python
import numpy as np
A = np.array([[1., 0.], [1., 1.], [1., 3.]])
Q, R = np.linalg.qr(A, mode='reduced')
np.testing.assert_allclose(Q @ R, A, atol=1e-12)
np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-12)
S = np.array([[4., 2.], [2., 3.]])
assert np.allclose(S, S.T)
L = np.linalg.cholesky(S)
np.testing.assert_allclose(L @ L.T, S, atol=1e-12)
D = np.diag([1., 1e-8])
assert np.isclose(np.linalg.cond(D), 1e8)
assert np.isclose(np.linalg.cond(A.T @ A), np.linalg.cond(A)**2)
try:
    np.linalg.cholesky([[1., 2.], [2., 1.]])
except np.linalg.LinAlgError:
    pass
else:
    raise AssertionError('indefinite matrix unexpectedly accepted')
```

## Mistakes and limitations

Positive semidefinite matrices can be singular and need not admit the standard positive-diagonal Cholesky factor. Adding diagonal jitter changes the problem; disclose its magnitude. Unpivoted QR alone is not a reliable rank-revealing procedure. Rescale features and inspect noise before interpreting tiny singular directions.

## Evaluation and validation

Checks cover reconstruction, orthogonality, a known condition number, normal-equation sensitivity and rejection of an indefinite matrix. A small residual is necessary but not sufficient for forward accuracy on an ill-conditioned system.

## References

- [NumPy linalg.qr — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.qr.html) — 2.4; checked 2026-12-20. Reduced QR shapes and orthonormal/triangular factors.
- [NumPy linalg.cholesky — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.cholesky.html) — 2.4; checked 2026-12-20. Positive-definite input; symmetry is not checked automatically.
- [NumPy linalg.cond — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.cond.html) — 2.4; checked 2026-12-20. Condition number definition and spectral-norm option.

## Related knowledge

`math-projections`, `math-svd-pca`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
