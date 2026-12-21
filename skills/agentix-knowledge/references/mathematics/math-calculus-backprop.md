---
{
  "id": "math-calculus-backprop",
  "title": "Calculus, chain rule and backpropagation",
  "domain": "mathematics",
  "subdomain": "Calculus",
  "tags": [
    "calculus",
    "gradient",
    "jacobian",
    "hessian",
    "backpropagation"
  ],
  "aliases": [
    "chain rule",
    "automatic differentiation",
    "backprop"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Real functions and vector dimensions"
  ],
  "related_entries": [
    "math-linear-maps",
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
      "title": "OpenStax Calculus Volume 1 \u2014 2.2 and 2.4",
      "url": "https://openstax.org/books/calculus-volume-1/pages/2-4-continuity",
      "version": "web edition accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Continuity at a point: defined value, existing limit and equality."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "OpenStax Calculus Volume 3 \u2014 4.3",
      "url": "https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives",
      "version": "web edition accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Partial derivatives hold other coordinates fixed; higher partial derivatives."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Stanford CS231n \u2014 Compound expressions and backward flow",
      "url": "https://cs231n.github.io/optimization-2/",
      "version": "unversioned course notes accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Chain rule, accumulated gradients and vectorized backward operations."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy differentiate.hessian \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.differentiate.hessian.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Hessian as derivative of gradient; finite difference method, Notes."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy differentiate.jacobian \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.differentiate.jacobian.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Output-by-input Jacobian convention, Notes."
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

# Calculus, chain rule and backpropagation

## Summary

Backpropagation applies the chain rule through a computation graph to obtain loss gradients efficiently. Distinguish this derivative calculation from the optimizer that uses it, and from finite differences used to check it.

## Definition and notation

Let \(f\) be a scalar function, \(x\in\mathbb R^d\) its input, \(h\) a small displacement, and \(g:\mathbb R^d\to\mathbb R^k\) a vector function. A limit describes the value approached as inputs approach a point; continuity requires that limit to equal the function's defined value there. For one variable, the derivative is \(f'(x)=\lim_{h\to0}[f(x+h)-f(x)]/h\), if the limit exists. Partials vary one coordinate at a time. Define gradient \((\nabla f)_i=\partial f/\partial x_i\), Jacobian \((J_g)_{ij}=\partial g_i/\partial x_j\), and Hessian \((H_f)_{ij}=\partial^2f/\partial x_i\partial x_j\).

## Formula and mechanism

For a differentiable outer scalar function \(\ell\),
\[
\nabla_x(\ell\circ g)=J_g(x)^T\nabla_g\ell.
\]
For twice continuously differentiable \(f\), a second-order local expansion is
\[
f(x+h)=f(x)+\nabla f(x)^Th+\tfrac12h^TH_f(x)h+o(\|h\|^2).
\]

The first derivative predicts local change; curvature refines it. Reverse-mode automatic differentiation propagates vector–Jacobian products from a scalar loss, adding contributions where paths meet. It differentiates executed primitive operations, without materializing every Jacobian or approximating derivatives by perturbing inputs. Floating-point error remains.

## Applications and implementation

For a squared-error linear neuron, let weights \(w\), input \(a\), target \(y\), prediction \(z=w^Ta\), and loss \(L=(z-y)^2/2\). The local derivatives combine to give \(\nabla_w L=(z-y)a\) and \(H_L=aa^T\).

```python
import numpy as np
w = np.array([0.4, -0.2]); a = np.array([2., 3.]); y = 1.
def loss(v):
    return 0.5 * (v @ a - y)**2
gradient = (w @ a - y) * a
hessian = np.outer(a, a)
h = 1e-5
eye = np.eye(len(w))
finite = np.array([(loss(w+h*e)-loss(w-h*e))/(2*h) for e in eye])
np.testing.assert_allclose(gradient, [-1.6, -2.4], atol=1e-12)
np.testing.assert_allclose(finite, gradient, rtol=1e-8, atol=1e-9)
d = np.array([0.03, -0.01])
np.testing.assert_allclose(loss(w+d), loss(w)+gradient@d+0.5*d@hessian@d,
                           atol=1e-12)
```

## Mistakes and limitations

Existing partials alone do not imply multivariable differentiability. At kinks such as ReLU at zero, a framework uses a convention; finite differences may disagree there. A small gradient can indicate a saddle or saturation, not a minimum. Detached computation paths and incorrect broadcasting can produce wrong gradients despite plausible shapes.

## Evaluation and validation

This example checks analytical backpropagation against central differences and the exact quadratic Taylor identity. It does not run an autodiff framework. Check multiple smooth points and step sizes when validating a new primitive.

## References

- [OpenStax Calculus Volume 1 — 2.2 and 2.4](https://openstax.org/books/calculus-volume-1/pages/2-4-continuity) — web edition accessed 2026-12-20; checked 2026-12-20. Continuity at a point: defined value, existing limit and equality.
- [OpenStax Calculus Volume 3 — 4.3](https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives) — web edition accessed 2026-12-20; checked 2026-12-20. Partial derivatives hold other coordinates fixed; higher partial derivatives.
- [Stanford CS231n — Compound expressions and backward flow](https://cs231n.github.io/optimization-2/) — unversioned course notes accessed 2026-12-20; checked 2026-12-20. Chain rule, accumulated gradients and vectorized backward operations.
- [SciPy differentiate.hessian — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.differentiate.hessian.html) — 1.16.2; checked 2026-12-20. Hessian as derivative of gradient; finite difference method, Notes.
- [SciPy differentiate.jacobian — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.differentiate.jacobian.html) — 1.16.2; checked 2026-12-20. Output-by-input Jacobian convention, Notes.

## Related knowledge

`math-linear-maps`, `dl-pytorch-cnn`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
