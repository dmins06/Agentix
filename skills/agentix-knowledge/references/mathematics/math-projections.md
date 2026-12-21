---
{
  "id": "math-projections",
  "title": "Norms, orthogonal projections and least squares",
  "domain": "mathematics",
  "subdomain": "Linear algebra",
  "tags": [
    "norms",
    "projection",
    "pseudoinverse",
    "least-squares"
  ],
  "aliases": [
    "Moore Penrose inverse",
    "orthogonality"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Matrix multiplication and linear independence"
  ],
  "related_entries": [
    "math-linear-maps"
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
      "title": "NumPy linalg.norm \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.norm.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Vector 1/2/infinity and matrix Frobenius/spectral norms, Notes table."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.lstsq \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.lstsq.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Minimum residual and minimum-norm solution if nonunique."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.pinv \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.pinv.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "SVD pseudoinverse and singular-value cutoff."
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

# Norms, orthogonal projections and least squares

## Summary

Use least squares to project observations onto representable predictions. Norms specify what error means; a pseudoinverse handles rectangular or deficient-rank systems, subject to numerical truncation.

## Definition and notation

Let \(x\in\mathbb R^n\), \(A\in\mathbb R^{m\times n}\), target \(b\in\mathbb R^m\), coefficient \(w\in\mathbb R^n\), and \(I\) denote an identity matrix. Transpose is \(T\); \(A^+\) denotes the Moore–Penrose pseudoinverse. Orthogonal vectors have zero dot product. A square orthogonal matrix \(Q\) satisfies \(Q^TQ=I\).

## Formula and mechanism

\[
\|x\|_1=\sum_i|x_i|,\quad \|x\|_2=\sqrt{\sum_i x_i^2},\quad
\|x\|_\infty=\max_i|x_i|,\quad \|A\|_F=\sqrt{\sum_{ij}A_{ij}^2}.
\]

The matrix spectral norm is the largest singular value, not generally the Frobenius norm. A square inverse obeys \(A^{-1}A=AA^{-1}=I\) and exists only at full rank. For arbitrary shape, solve
\[
\hat w=\arg\min_w\|Aw-b\|_2^2,\qquad
\hat b=AA^+b,
\]
choosing \(\hat w=A^+b\) for the minimum-norm minimizer. The residual \(r=b-\hat b\) satisfies \(A^Tr=0\): anything left cannot be represented by columns of \(A\). When columns are independent, the projector is \(A(A^TA)^{-1}A^T\). This is a mathematical identity, not a recommendation to form an inverse.

## Applications and implementation

Use residual orthogonality to debug linear fits, or compare normalized embeddings using dot products. Units and scaling determine the meaning of distance. NumPy's solver avoids explicitly forming the normal-equation inverse.

```python
import numpy as np
A = np.array([[1., 0.], [1., 1.], [1., 2.]])
b = np.array([1., 2., 2.])
w = np.linalg.lstsq(A, b, rcond=None)[0]
np.testing.assert_allclose(w, [7/6, 1/2], atol=1e-12)
np.testing.assert_allclose(A.T @ (b - A @ w), 0., atol=1e-12)
P = A @ np.linalg.pinv(A)
np.testing.assert_allclose(P @ P, P, atol=1e-12)
np.testing.assert_allclose(P, P.T, atol=1e-12)
C = np.array([[1., 1.], [2., 2.]])
u = np.linalg.lstsq(C, [2., 4.], rcond=None)[0]
np.testing.assert_allclose(u, [1., 1.], atol=1e-12)
assert np.isclose(np.linalg.norm([3., 4.]), 5.)
```

## Mistakes and limitations

Small singular values amplify noise; the cutoff changes effective rank and solution. NumPy defaults for `pinv` and `lstsq` need not match. Standardize with training data only. Orthogonal residuals guarantee neither unbiased coefficients nor causal interpretation; assumptions about sampling and errors belong to statistical inference.

## Evaluation and validation

Checks compare coefficients to a hand solution, test projector symmetry/idempotence and a nonunique system's minimum-norm solution. Inspect residuals, rank, units and singular values on actual data.

## References

- [NumPy linalg.norm — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.norm.html) — 2.4; checked 2026-12-20. Vector 1/2/infinity and matrix Frobenius/spectral norms, Notes table.
- [NumPy linalg.lstsq — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.lstsq.html) — 2.4; checked 2026-12-20. Minimum residual and minimum-norm solution if nonunique.
- [NumPy linalg.pinv — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.pinv.html) — 2.4; checked 2026-12-20. SVD pseudoinverse and singular-value cutoff.

## Related knowledge

`math-linear-maps`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
