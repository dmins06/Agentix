---
{
  "id": "math-linear-maps",
  "title": "Vectors, matrices, tensors and linear maps",
  "domain": "mathematics",
  "subdomain": "Linear algebra",
  "tags": [
    "matrix",
    "tensor",
    "rank",
    "basis",
    "embeddings"
  ],
  "aliases": [
    "matrix multiplication",
    "dot product",
    "linear independence"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Real arithmetic and elementary functions"
  ],
  "related_entries": [
    "dl-pytorch-cnn"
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
      "title": "NumPy matmul \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.matmul.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Signature, scalar exclusion, stacked matrix broadcasting and @ operation."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy linalg.matrix_rank \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.linalg.matrix_rank.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "SVD tolerance determines numerical rank."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "MIT 18.06 Lecture 9 \u2014 overview",
      "url": "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-9-independence-basis-and-dimension/",
      "version": "Spring 2010 course; lecture recorded 1999",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Basis as an independent spanning set; dimension."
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

# Vectors, matrices, tensors and linear maps

## Summary

Track dimensions before multiplying tensors. Matrix multiplication composes linear maps; rank measures independent output directions. This explains feature embeddings and dense neural layers, and helps identify redundant features.

## Definition and notation

A scalar is one real number. A vector \(x\in\mathbb R^n\) has \(n\) coordinates; a matrix \(A\in\mathbb R^{m\times n}\) has \(m\) rows and \(n\) columns. A tensor here means a multidimensional array; its axis count is distinct from matrix rank. Let \(B\in\mathbb R^{n\times p}\), and let \(i,j,k\) index rows, columns and shared coordinates.

## Formula and mechanism

\[
(AB)_{ij}=\sum_{k=1}^n A_{ik}B_{kj},\qquad
x^Ty=\sum_{k=1}^n x_ky_k\quad(y\in\mathbb R^n).
\]

Each output coordinate of \(Ax\) is a weighted sum of input coordinates. Linearity means \(A(ax+by)=aAx+bAy\) for scalars \(a,b\). Addition and scalar multiplication act coordinatewise; matrix multiplication usually does not commute. Columns are independent if their only zero-producing combination has all coefficients zero. An independent spanning set is a basis; its size is the space's dimension. Rank is the dimension of the column space. Rank below \(n\) means different inputs can map to the same output.

## Applications and implementation

An embedding lookup selects a row of a parameter matrix; multiplying a one-hot row vector by that matrix gives the same row. A dense layer multiplies a batch by weights then adds bias, making it affine rather than linear. CNN kernels also form linear weighted sums before activation, but share weights across locations.

```python
import numpy as np
A = np.array([[1., 2., 0.], [0., 1., 3.]])
B = np.array([[2., 0.], [1., 1.], [0., 4.]])
product = A @ B
np.testing.assert_allclose(product, [[4., 2.], [1., 13.]], atol=1e-12)
x = np.array([2., -1., 3.])
assert np.isclose(x @ x, 14.)
assert np.linalg.matrix_rank(A) == 2
# Two samples, same linear transformation; batch is the leading axis.
np.testing.assert_allclose(np.stack([x, 2*x]) @ A.T,
                           [[0., 8.], [0., 16.]], atol=1e-12)
```

## Mistakes and limitations

`*` on arrays is elementwise, `@` contracts the matrix axes. A 1-D NumPy vector has no separate row/column axis; use explicit shapes when broadcasting biases. Numerical rank depends on scale, noise and tolerance; a small nonzero singular value is not evidence of a reliable independent feature. These examples use real arrays; complex inner products require conjugation.

## Evaluation and validation

The example checks a hand-calculated rectangular product, vector norm squared, rank and batch orientation. Validate downstream shape contracts and feature units; successful multiplication alone does not establish a meaningful learned representation.

## References

- [NumPy matmul — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.matmul.html) — 2.4; checked 2026-12-20. Signature, scalar exclusion, stacked matrix broadcasting and @ operation.
- [NumPy linalg.matrix_rank — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.matrix_rank.html) — 2.4; checked 2026-12-20. SVD tolerance determines numerical rank.
- [MIT 18.06 Lecture 9 — overview](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-9-independence-basis-and-dimension/) — Spring 2010 course; lecture recorded 1999; checked 2026-12-20. Basis as an independent spanning set; dimension.

## Related knowledge

`dl-pytorch-cnn`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
