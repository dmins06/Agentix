---
{
  "id": "stats-bayesian",
  "title": "Bayesian inference, conjugate updates and posterior decisions",
  "domain": "probability-statistics",
  "subdomain": "Bayesian statistics",
  "tags": [
    "bayesian",
    "posterior",
    "prior",
    "conjugate",
    "predictive",
    "decision"
  ],
  "aliases": [
    "Bayesian inference",
    "posterior predictive",
    "beta binomial"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Conditional probability, likelihood and beta density"
  ],
  "related_entries": [
    "stats-probability",
    "stats-estimation",
    "stats-continuous-distributions"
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
      "title": "Stanford CS229 \u2014 notes 5, section 3",
      "url": "https://cs229.stanford.edu/notes2021fall/cs229-notes5.pdf",
      "version": "Fall 2021 archive",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Prior, posterior, posterior predictive integration and MAP distinction."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Stanford CS109 \u2014 Beta lecture, posterior update slides",
      "url": "https://web.stanford.edu/class/archive/cs/cs109/cs109.1234/lectures/21_beta.pdf",
      "version": "Winter 2023",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Beta prior plus binary counts yields updated beta shapes."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Berkeley Stat 210A \u2014 Bayes estimation, squared-error loss",
      "url": "https://stat210a.berkeley.edu/fall-2024/reader/bayes-estimation.html",
      "version": "Fall 2024",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Posterior expected loss and posterior mean under squared-error loss."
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

# Bayesian inference, conjugate updates and posterior decisions

## Summary

Bayesian inference combines a prior with likelihood to form a posterior. Prediction averages over parameter uncertainty. Conjugacy makes some updates analytical; decisions additionally require an explicit loss function.

## Definition and notation

Let \(\theta\) be an unknown parameter, \(D\) observed data, \(\pi(\theta)\) prior, \(p(D\mid\theta)\) likelihood, and \(y_{new}\) a future observation. Let \(a\) be an action and \(\ell(a,\theta)\) its loss. The symbol \(u\) is a dummy parameter in an integral. Integration below becomes summation for discrete parameters.

## Formula and mechanism

\[
p(\theta\mid D)=\frac{p(D\mid\theta)\pi(\theta)}{\int p(D\mid u)\pi(u)\,du},\qquad
p(y_{new}\mid D)=\int p(y_{new}\mid\theta)p(\theta\mid D)\,d\theta.
\]

The denominator normalizes the posterior and must be finite and positive. A conjugate prior produces a posterior in the same family for a given likelihood; conjugacy is a relationship between those choices, not a universal distribution property.

For a binary success probability \(\theta\), choose Beta\((\alpha,\beta)\) with positive shapes. Observing \(s\) successes in \(n\) conditionally independent Bernoulli trials gives
\[
\theta\mid D\sim\operatorname{Beta}(\alpha+s,\beta+n-s),\qquad
P(y_{new}=1\mid D)=\frac{\alpha+s}{\alpha+\beta+n}.
\]
This follows by multiplying the prior's powers of \(\theta,1-\theta\) by the likelihood's powers. The posterior mean gives the next-trial predictive probability; a posterior mode generally differs.

## Decisions and applications

Choose \(a^*=\arg\min_a E[\ell(a,\theta)\mid D]\). Squared-error estimation chooses the posterior mean; different costs can change the best action even with the same posterior. For a toy decision earning one unit on success and losing two on failure, the expected utility of acting is \(3P(y_{new}=1\mid D)-2\); act only if it exceeds the utility of doing nothing, here zero.

## Numerical example and implementation

```python
import numpy as np
from scipy.stats import beta
from scipy.integrate import quad
alpha, prior_beta, successes, trials = 2., 3., 4, 6
post = beta(alpha+successes, prior_beta+trials-successes)
predictive = (alpha+successes)/(alpha+prior_beta+trials)
np.testing.assert_allclose(predictive, 6/11, atol=1e-12)
normalizer = quad(lambda x: beta.pdf(x,alpha,prior_beta)*x**successes*(1-x)**(trials-successes),0,1)[0]
x = np.array([0.2,0.4,0.7])
unnormalized = beta.pdf(x,alpha,prior_beta)*x**successes*(1-x)**(trials-successes)
np.testing.assert_allclose(unnormalized/normalizer, post.pdf(x), rtol=1e-10)
np.testing.assert_allclose(quad(lambda x: x*post.pdf(x),0,1)[0], predictive, atol=1e-12)
lo, hi = post.ppf([0.025,0.975])
np.testing.assert_allclose(post.cdf(hi)-post.cdf(lo),0.95,atol=1e-12)
assert 3*predictive-2 < 0
```

## Mistakes and limitations

A credible interval has posterior probability under the stated model and prior; it is not automatically a frequentist confidence procedure. Check sensitivity to priors and sampling assumptions, and compare simulated posterior-predictive data with observations. Reusing the same observations as both prior evidence and new data double-counts them. Point estimates hide uncertainty; complex posteriors may require approximation and diagnostics beyond this entry.

## Evaluation and validation

Numerical quadrature independently verifies the conjugate density and predictive mean; the interval is checked for posterior mass. No MCMC, real-world calibration or sequential experiment decision policy is validated.

## References

- [Stanford CS229 — notes 5, section 3](https://cs229.stanford.edu/notes2021fall/cs229-notes5.pdf) — Fall 2021 archive; checked 2026-12-20. Prior, posterior, posterior predictive integration and MAP distinction.
- [Stanford CS109 — Beta lecture, posterior update slides](https://web.stanford.edu/class/archive/cs/cs109/cs109.1234/lectures/21_beta.pdf) — Winter 2023; checked 2026-12-20. Beta prior plus binary counts yields updated beta shapes.
- [Berkeley Stat 210A — Bayes estimation, squared-error loss](https://stat210a.berkeley.edu/fall-2024/reader/bayes-estimation.html) — Fall 2024; checked 2026-12-20. Posterior expected loss and posterior mean under squared-error loss.

## Related knowledge

`stats-probability`, `stats-estimation`, `stats-continuous-distributions`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
