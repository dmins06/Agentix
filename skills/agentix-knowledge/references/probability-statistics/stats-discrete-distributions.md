---
{
  "id": "stats-discrete-distributions",
  "title": "Bernoulli, binomial, multinomial and Poisson distributions",
  "domain": "probability-statistics",
  "subdomain": "Probability distributions",
  "tags": [
    "distributions",
    "bernoulli",
    "binomial",
    "multinomial",
    "poisson"
  ],
  "aliases": [
    "discrete distributions",
    "count distributions"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "PMFs, expectation and variance"
  ],
  "related_entries": [
    "stats-probability",
    "math-graphs"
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
      "title": "SciPy stats.bernoulli \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.bernoulli.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Bernoulli PMF and probability parameter."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.binom \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.binom.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Binomial PMF and support."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.multinomial \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.multinomial.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Count-vector PMF, support and probability normalization behavior."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.poisson \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.poisson.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Poisson PMF, support and zero-mean boundary."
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

# Bernoulli, binomial, multinomial and Poisson distributions

## Summary

Choose a count distribution from the trial mechanism. Binary outcomes, fixed-trial success totals, category counts and event counts use different models. Check independence, fixed probabilities and exposure rather than selecting solely by histogram shape.

## Definition and notation

Let \(p\in[0,1]\) be success probability, \(n\) a nonnegative integer trial count, \(k\) a success count, \(\lambda\ge0\) an expected event count, and \(\mathbf p=(p_1,\ldots,p_d)\) nonnegative category probabilities summing to one. Let \(X\) be a scalar random count and \(\mathbf X\) a vector of category counts. A multinomial outcome \(\mathbf k\) has nonnegative integer coordinates summing to \(n\). Factorials and binomial coefficients count arrangements.

## Formula, assumptions and applications

| Distribution | Mass and moments | Mechanism, use and limitation |
|---|---|---|
| Bernoulli | \(P(X=1)=p\), \(P(X=0)=1-p\); mean \(p\), variance \(p(1-p)\) | One binary outcome, e.g. conversion. Repeated outcomes need an additional dependence model. |
| Binomial | \(P(X=k)=\binom nkp^k(1-p)^{n-k}\); mean \(np\), variance \(np(1-p)\) | Sum of \(n\) independent Bernoulli trials with common \(p\), e.g. conversions per randomized group. Heterogeneous probabilities or correlated users break this model. |
| Multinomial | \(P(\mathbf X=\mathbf k)=n!\prod_i p_i^{k_i}/\prod_i k_i!\); \(E[X_i]=np_i\), \(\operatorname{Var}(X_i)=np_i(1-p_i)\), \(\operatorname{Cov}(X_i,X_j)=-np_ip_j\) for \(i\ne j\) | Independent categorical trials with fixed probabilities. Counts compete because their total is fixed; they are not independent Poisson variables. Useful for label frequencies. |
| Poisson | \(P(X=k)=e^{-\lambda}\lambda^k/k!\); mean and variance \(\lambda\) | Counts over a fixed exposure under a constant-rate independent-increment process, e.g. idealized arrival counts. Clustering, changing rates and excess zeros demand a richer model. |

Boundary probabilities use limiting conventions, including a point mass at zero when the Poisson mean is zero. Expected count is rate multiplied by exposure; comparing counts across unequal exposure without adjustment is misleading.

## Numerical example and implementation

```python
import numpy as np
from scipy.stats import bernoulli, binom, multinomial, poisson
np.testing.assert_allclose(bernoulli.pmf([0,1], 0.3), [0.7,0.3], atol=1e-12)
n, p = 4, 0.25
k = np.arange(n+1); mass = binom.pmf(k, n, p)
np.testing.assert_allclose(mass.sum(), 1., atol=1e-12)
np.testing.assert_allclose([mass@k, mass@((k-n*p)**2)],
                           [n*p, n*p*(1-p)], atol=1e-12)
probs = np.array([0.2,0.3,0.5]); total = 3
mass_total = sum(multinomial.pmf([i,j,total-i-j], total, probs)
                 for i in range(total+1) for j in range(total-i+1))
assert np.isclose(mass_total, 1.)
np.testing.assert_allclose(multinomial.cov(total, probs).sum(axis=0), 0., atol=1e-12)
np.testing.assert_allclose(poisson.stats(2., moments='mv'), [2.,2.], atol=1e-12)
assert poisson.pmf(0, 0.) == 1.
assert poisson.sf(30, 2.) < 1e-20
```

## Mistakes and limitations

Validate multinomial probabilities explicitly: the checked SciPy API can replace the last category probability with the remaining mass. Use `logpmf` for likelihoods and `sf` for upper tails rather than subtracting a near-one CDF. A plausible mean does not verify dispersion or independence; inspect observation units and residual patterns.

## Evaluation and validation

Finite-support normalization and moments are independently summed; multinomial covariance row sums reflect the fixed total. Poisson tail and boundary checks supplement its moment identity. No real dataset's sampling mechanism is validated.

## References

- [SciPy stats.bernoulli — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.bernoulli.html) — 1.16.2; checked 2026-12-20. Bernoulli PMF and probability parameter.
- [SciPy stats.binom — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.binom.html) — 1.16.2; checked 2026-12-20. Binomial PMF and support.
- [SciPy stats.multinomial — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.multinomial.html) — 1.16.2; checked 2026-12-20. Count-vector PMF, support and probability normalization behavior.
- [SciPy stats.poisson — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.poisson.html) — 1.16.2; checked 2026-12-20. Poisson PMF, support and zero-mean boundary.

## Related knowledge

`stats-probability`, `math-graphs`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
