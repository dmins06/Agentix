---
{
  "id": "math-constrained-optimization",
  "title": "Convex objectives, Newton steps and constrained optimization",
  "domain": "mathematics",
  "subdomain": "Optimization",
  "tags": [
    "convexity",
    "newton",
    "constraints",
    "lagrange"
  ],
  "aliases": [
    "Newton method",
    "Lagrange multipliers",
    "convex optimization"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Gradients, Hessians and linear systems"
  ],
  "related_entries": [
    "math-calculus-backprop",
    "math-factorization-conditioning"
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
      "title": "Boyd and Vandenberghe \u2014 Convex functions, slide 3.1",
      "url": "https://web.stanford.edu/class/ee364a/lectures/functions.pdf",
      "version": "revised slides, accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Convexity inequality and convex domain."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Boyd and Vandenberghe \u2014 Duality, slides 5.2 and KKT conditions",
      "url": "https://web.stanford.edu/class/ee364a/lectures/duality.pdf",
      "version": "revised slides, accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Lagrangian, feasibility, stationarity and complementary slackness."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy optimization tutorial \u2014 Newton-CG",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/tutorial/optimize.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Local quadratic approximation and Hessian solve for Newton direction."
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

# Convex objectives, Newton steps and constrained optimization

## Summary

Convexity gives global meaning to local optimality under the appropriate constraints. Newton steps account for curvature; Lagrange multipliers express constrained stationarity. Verify feasibility and curvature before interpreting solver success.

## Definition and notation

Let \(f:\mathbb R^d\to\mathbb R\) be the objective, \(x,y\) feasible points, and \(a\in[0,1]\). For differentiable constraints, let \(c_i(x)\le0\) be inequalities and \(h_j(x)=0\) equalities, with multipliers \(\lambda_i\ge0\) and unrestricted \(\nu_j\). Let \(g=\nabla f(x)\), \(H=\nabla^2f(x)\), and \(p\) a step direction.

## Formula and mechanism

Convexity requires a convex domain and
\[
f(ax+(1-a)y)\le af(x)+(1-a)f(y).
\]
For twice differentiable functions on an open convex domain, positive semidefinite Hessians characterize convexity. Convex minimization also requires convex inequalities and affine equalities. Local minima are global; strict convexity gives at most one minimizer. Nonconvex objectives can have saddles and multiple local minima.

Newton minimizes a local quadratic model by solving \(Hp=-g\), then taking \(x+\eta p\). An indefinite or singular Hessian requires safeguards. Damping, line search or trust regions address the limited validity of the local model; forming \(H^{-1}\) explicitly is unnecessary.

Define the Lagrangian
\[
\mathcal L(x,\lambda,\nu)=f(x)+\sum_i\lambda_i c_i(x)+\sum_j\nu_jh_j(x).
\]
KKT conditions combine stationarity, primal feasibility, nonnegative inequality multipliers and \(\lambda_ic_i(x)=0\). Constraint qualifications matter for necessity. For a differentiable convex problem these conditions are sufficient for optimality.

## Applications and implementation

Consider minimizing \(x^Tx/2\) with \(a^Tx=b\), where \(a=(1,1)^T\) and \(b=2\). Stationarity gives \(x+\nu a=0\); substituting the constraint gives \(\nu=-1\) and \(x=(1,1)^T\). This is the nearest point to the origin on the constraint line.

```python
import numpy as np
H = np.diag([2., 4.]); target = np.array([3., -1.]); x = np.zeros(2)
g = H @ (x-target)
p = np.linalg.solve(H, -g)
np.testing.assert_allclose(x+p, target, atol=1e-12)
a = np.ones((1, 2)); b = np.array([2.])
K = np.block([[np.eye(2), a.T], [a, np.zeros((1,1))]])
solution = np.linalg.solve(K, np.r_[np.zeros(2), b])
np.testing.assert_allclose(solution, [1., 1., -1.], atol=1e-12)
np.testing.assert_allclose(a @ solution[:2], b, atol=1e-12)
```

## Mistakes and limitations

Zero gradient is not sufficient outside convex settings. An equality constraint does not restrict its multiplier's sign. Hessian storage and factorization can dominate large problems; Hessian-vector products support iterative directions. Scaling, tolerances and constraint residuals deserve explicit reporting.

## Evaluation and validation

The example checks one-step Newton convergence on a positive-definite quadratic and a hand-derived equality-constrained optimum. Inequality solvers, constraint qualifications and global nonconvex optimization are not numerically validated here.

## References

- [Boyd and Vandenberghe — Convex functions, slide 3.1](https://web.stanford.edu/class/ee364a/lectures/functions.pdf) — revised slides, accessed 2026-12-20; checked 2026-12-20. Convexity inequality and convex domain.
- [Boyd and Vandenberghe — Duality, slides 5.2 and KKT conditions](https://web.stanford.edu/class/ee364a/lectures/duality.pdf) — revised slides, accessed 2026-12-20; checked 2026-12-20. Lagrangian, feasibility, stationarity and complementary slackness.
- [SciPy optimization tutorial — Newton-CG](https://docs.scipy.org/doc/scipy-1.16.2/tutorial/optimize.html) — 1.16.2; checked 2026-12-20. Local quadratic approximation and Hessian solve for Newton direction.

## Related knowledge

`math-calculus-backprop`, `math-factorization-conditioning`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
