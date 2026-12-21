---
{
  "id": "stats-continuous-distributions",
  "title": "Continuous distributions and parameter conventions",
  "domain": "probability-statistics",
  "subdomain": "Probability distributions",
  "tags": [
    "distributions",
    "normal",
    "uniform",
    "exponential",
    "beta",
    "gamma",
    "student-t",
    "chi-square",
    "multivariate-normal"
  ],
  "aliases": [
    "continuous distributions",
    "Gaussian",
    "Student t"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "PDFs, CDFs, integration and covariance"
  ],
  "related_entries": [
    "stats-probability",
    "math-factorization-conditioning"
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
      "title": "SciPy stats.uniform \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.uniform.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Support loc to loc+scale."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.norm \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.norm.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Normal density and location/scale transform."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.expon \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.expon.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Rate equals inverse scale."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.beta \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.beta.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Positive shape parameters and unit-interval support."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.gamma \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.gamma.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Shape/scale versus shape/rate parameterization."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.t \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.t.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Student density and positive degrees of freedom."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.chi2 \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.chi2.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Gamma equivalence with shape df/2 and scale 2."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.multivariate_normal \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.multivariate_normal.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Covariance requirements, density and singular option."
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

# Continuous distributions and parameter conventions

## Summary

Continuous distributions describe densities, not point probabilities. Match support, tails and mechanism to the task. Explicitly distinguish a normal standard deviation from variance, gamma scale from rate, and positive-definite covariance from a degenerate Gaussian.

## Definition and notation

Let \(x\) be a real outcome; \(a<b\) bounds; \(\mu\) a mean; \(\sigma>0\) standard deviation; \(r>0\) rate; \(\alpha,\beta>0\) shapes; \(\theta>0\) scale; \(\nu>0\) degrees of freedom. Define \(\Gamma(u)=\int_0^\infty t^{u-1}e^{-t}\,dt\) for \(u>0\), and \(B(\alpha,\beta)=\Gamma(\alpha)\Gamma(\beta)/\Gamma(\alpha+\beta)\). For vectors, \(d\) is dimension and \(\Sigma\) covariance.

## Formula, assumptions and use cases

| Family | Density or construction; parameters | Moments; applications and limitations |
|---|---|---|
| Uniform | \(f(x)=1/(b-a)\) on \([a,b]\) | Mean \((a+b)/2\), variance \((b-a)^2/12\). Bounded equal-density sampling; inappropriate when endpoints are uncertain or density varies. SciPy `loc=a, scale=b-a`. |
| Normal | \(f(x)=e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})\) | Mean \(\mu\), variance \(\sigma^2\). Additive error approximation; unbounded and light-tailed. SciPy `scale=sigma`, not variance. |
| Exponential | \(f(x)=re^{-rx}\), \(x\ge0\) | Mean \(1/r\), variance \(1/r^2\). Memoryless waiting time for constant-rate arrivals; aging or bursts violate that mechanism. `scale=1/r`. |
| Beta | \(f(x)=x^{\alpha-1}(1-x)^{\beta-1}/B(\alpha,\beta)\), \(0<x<1\) | Mean \(\alpha/(\alpha+\beta)\); variance \(\alpha\beta/[(\alpha+\beta)^2(\alpha+\beta+1)]\). Prior on a probability; standard continuous beta has no atom at exactly zero or one. |
| Gamma | \(f(x)=x^{\alpha-1}e^{-x/\theta}/[\Gamma(\alpha)\theta^\alpha]\), \(x>0\) | Mean \(\alpha\theta\), variance \(\alpha\theta^2\). Positive skewed quantities or sums of common-rate exponential waits for integer shape. Rate is \(1/\theta\), not \(\theta\). |
| Student t | \(T=Z/\sqrt{U/\nu}\), with independent standard normal \(Z\) and chi-square \(U\) with \(\nu\) degrees of freedom | Mean zero only for \(\nu>1\); variance \(\nu/(\nu-2)\) only for \(\nu>2\). Heavy tails and normal-sample mean inference; small degrees of freedom may give undefined moments. |
| Chi-square | Sum of \(\nu\) squared independent standard normals for integer \(\nu\); general family is Gamma\((\nu/2,2)\) | Mean \(\nu\), variance \(2\nu\). Variance and categorical-test reference laws under their assumptions; not automatically appropriate for arbitrary squared residuals. |
| Multivariate normal | For SPD \(\Sigma\), density \((2\pi)^{-d/2}\det(\Sigma)^{-1/2}e^{-(x-\mu)^T\Sigma^{-1}(x-\mu)/2}\) | Mean vector \(\mu\), covariance \(\Sigma\). Correlated Gaussian features/errors. Normal marginals alone do not imply joint normality; singular covariance requires a degenerate-support treatment. |

## Numerical example and implementation

```python
import numpy as np
from scipy import stats, integrate
families = [stats.uniform(loc=2,scale=4), stats.norm(loc=3,scale=2),
            stats.expon(scale=0.5), stats.beta(2,3), stats.gamma(3,scale=2),
            stats.t(5), stats.chi2(4)]
expected = [(4,16/12),(3,4),(0.5,0.25),(0.4,0.04),(6,12),(0,5/3),(4,8)]
for rv, moments in zip(families, expected):
    np.testing.assert_allclose(rv.stats(moments='mv'), moments, atol=1e-12)
    lo, hi = rv.support()
    mass, error = integrate.quad(rv.pdf, lo, hi)
    np.testing.assert_allclose(mass, 1., atol=2e-8)
    np.testing.assert_allclose(rv.cdf(rv.ppf([0.1,0.5,0.9])), [0.1,0.5,0.9], atol=1e-10)
S = np.array([[2.,0.5],[0.5,1.]])
rv = stats.multivariate_normal(mean=[0.,0.], cov=S)
np.testing.assert_allclose(rv.pdf([0.,0.]), 1/(2*np.pi*np.sqrt(np.linalg.det(S))), atol=1e-12)
np.testing.assert_allclose(stats.chi2.pdf(3,4), stats.gamma.pdf(3,2,scale=2), atol=1e-12)
```

## Mistakes and limitations

A continuous density at one point is not the probability of that point. Check supports before fitting. SciPy's multivariate normal uses one covariance triangle without checking symmetry; validate symmetry explicitly. These seven scalar integrations and one multivariate density check do not validate every tail, parameter limit or fitted model.

## Evaluation and validation

Checks cover normalization, moments, CDF/quantile inversion and distribution identities. Additional QQ plots, residual checks and sensitivity analysis are needed for applications. Use log densities or survival functions for extreme tails.

## References

- [SciPy stats.uniform — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.uniform.html) — 1.16.2; checked 2026-12-20. Support loc to loc+scale.
- [SciPy stats.norm — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.norm.html) — 1.16.2; checked 2026-12-20. Normal density and location/scale transform.
- [SciPy stats.expon — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.expon.html) — 1.16.2; checked 2026-12-20. Rate equals inverse scale.
- [SciPy stats.beta — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.beta.html) — 1.16.2; checked 2026-12-20. Positive shape parameters and unit-interval support.
- [SciPy stats.gamma — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.gamma.html) — 1.16.2; checked 2026-12-20. Shape/scale versus shape/rate parameterization.
- [SciPy stats.t — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.t.html) — 1.16.2; checked 2026-12-20. Student density and positive degrees of freedom.
- [SciPy stats.chi2 — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.chi2.html) — 1.16.2; checked 2026-12-20. Gamma equivalence with shape df/2 and scale 2.
- [SciPy stats.multivariate_normal — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.multivariate_normal.html) — 1.16.2; checked 2026-12-20. Covariance requirements, density and singular option.

## Related knowledge

`stats-probability`, `math-factorization-conditioning`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
