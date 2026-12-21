---
{
  "id": "math-stable-numerics",
  "title": "Floating-point precision, stable softmax and numerical differentiation",
  "domain": "mathematics",
  "subdomain": "Numerical methods",
  "tags": [
    "numerical",
    "softmax",
    "overflow",
    "underflow",
    "logsumexp",
    "precision"
  ],
  "aliases": [
    "stable softmax",
    "log sum exp",
    "finite differences"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Exponential functions, gradients and array axes"
  ],
  "related_entries": [
    "math-calculus-backprop",
    "math-factorization-conditioning",
    "math-information-theory"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "NumPy finfo \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.finfo.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Machine epsilon, maximum finite value and subnormal precision."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy special.softmax \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.special.softmax.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Shifted exponentials avoid overflow; axis controls normalization."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy special.logsumexp \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.special.logsumexp.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Stable logarithm of summed exponentials."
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
        "Finite-difference step reduction and cancellation limits."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; SciPy 1.18.0"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Floating-point precision, stable softmax and numerical differentiation

## Summary

Floating-point arithmetic approximates real arithmetic with finite precision and range. Shift logits before exponentiation, calculate losses in log space, and distinguish rounding error from ill-conditioning. Finite differences are useful derivative checks when the step size and smoothness are appropriate.

## Definition and notation

Let \(z_i\) be finite logits, \(m=\max_i z_i\), and \(p_i\) their softmax probabilities. Let \(x\) be an input point, \(\delta x\) an input perturbation, \(\delta f\) its induced output change, and \(f\) a smooth scalar function, \(h>0\) a difference step, and \(\epsilon_{\rm mach}\) floating-point spacing near one. For real binary64, NumPy reports \(\epsilon_{\rm mach}=2^{-52}\).

## Formula and mechanism

\[
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\qquad
\operatorname{LSE}(z)=m+\log\sum_j e^{z_j-m}.
\]

The common shift cancels in the ratio; the largest exponential is one. For class index \(y\), negative log likelihood can be computed as \(\log\sum_j e^{z_j-m}-(z_y-m)\), avoiding a logarithm of an underflowed probability. Even stable formulas cannot repair NaNs or infinities in the input; handle masked all-negative-infinity rows explicitly.

Floating-point values have bounded significands and exponents. Overflow exceeds representable magnitude; underflow approaches the subnormal range and possibly zero. Subtracting nearly equal numbers loses relative precision. First-order error propagation is \(\delta f\approx\nabla f(x)^T\delta x\), so input sensitivity and arithmetic error interact.

Central differences use \([f(x+h)-f(x-h)]/(2h)\). For sufficient smoothness, truncation is order \(h^2\), while rounding cancellation grows roughly as \(\epsilon_{\rm mach}/h\) after scaling. Test several steps; decreasing \(h\) indefinitely is counterproductive.

## Applications and implementation

Vectorization expresses batched array operations without Python loops, but broadcasting must preserve the intended sample/class axes. It may allocate large intermediates; check memory as well as speed.

```python
import numpy as np
from scipy.special import softmax, logsumexp
z = np.array([[1000., 1001., 999.], [-1000., 0., 1000.]])
shift = z-z.max(axis=1, keepdims=True)
p = np.exp(shift); p /= p.sum(axis=1, keepdims=True)
np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12)
np.testing.assert_allclose(p, softmax(z, axis=1), atol=1e-12)
labels = np.array([1, 0])
losses = logsumexp(shift, axis=1)-shift[np.arange(2), labels]
np.testing.assert_allclose(losses, [np.log(1+np.exp(-1)+np.exp(-2)), 2000.], atol=1e-12)
assert np.isfinite(losses).all()
h = 1e-5
approx = (np.sin(0.3+h)-np.sin(0.3-h))/(2*h)
np.testing.assert_allclose(approx, np.cos(0.3), rtol=1e-9, atol=1e-10)
assert 1. + np.finfo(float).eps/4 == 1.
```

## Mistakes and limitations

Do not normalize across the batch by accident. Clipping probabilities changes a loss and its gradients. Lower precision can require different tolerances. Stable algorithms do not remove the sensitivity of an ill-conditioned matrix problem. Operation order and hardware can affect final bits.

## Evaluation and validation

The example uses extreme logits, checks row sums, library agreement and a finite extreme-class loss; it also checks a derivative against cosine and demonstrates rounding. It is not an exhaustive error bound for arbitrary inputs or dtypes.

## References

- [NumPy finfo — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.finfo.html) — 2.4; checked 2026-12-20. Machine epsilon, maximum finite value and subnormal precision.
- [SciPy special.softmax — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.special.softmax.html) — 1.16.2; checked 2026-12-20. Shifted exponentials avoid overflow; axis controls normalization.
- [SciPy special.logsumexp — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.special.logsumexp.html) — 1.16.2; checked 2026-12-20. Stable logarithm of summed exponentials.
- [SciPy differentiate.jacobian — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.differentiate.jacobian.html) — 1.16.2; checked 2026-12-20. Finite-difference step reduction and cancellation limits.

## Related knowledge

`math-calculus-backprop`, `math-factorization-conditioning`, `math-information-theory`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
