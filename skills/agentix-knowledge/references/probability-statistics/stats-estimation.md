---
{
  "id": "stats-estimation",
  "title": "Statistical estimation, MLE versus MAP, confidence intervals and bootstrap",
  "domain": "probability-statistics",
  "subdomain": "Statistical inference",
  "tags": [
    "inference",
    "mle",
    "map",
    "confidence-interval",
    "bootstrap",
    "sampling"
  ],
  "aliases": [
    "MLE versus MAP",
    "maximum likelihood",
    "maximum a posteriori",
    "confidence interval"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Likelihood, moments and sampling distributions"
  ],
  "related_entries": [
    "stats-probability",
    "stats-continuous-distributions",
    "stats-descriptive"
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
      "title": "Pishro-Nik \u2014 8.2.3 Maximum likelihood estimation",
      "url": "https://www.probabilitycourse.com/chapter8/8_2_3_max_likelihood_estimation.php",
      "version": "online textbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Likelihood maximization and independent-sample likelihood."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Pishro-Nik \u2014 9.1.2 MAP estimation",
      "url": "https://www.probabilitycourse.com/chapter9/9_1_2_MAP_estimation.php",
      "version": "online textbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Posterior mode as a point estimate."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NIST \u2014 1.3.5.2 Confidence Limits for the Mean",
      "url": "https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Student interval and repeated-sampling confidence interpretation."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.bootstrap \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.bootstrap.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Resampling with replacement; percentile/basic/BCa methods; degenerate intervals."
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

# Statistical estimation, MLE versus MAP, confidence intervals and bootstrap

## Summary

Estimation uses a sample to learn population parameters. MLE maximizes data likelihood; MAP includes a prior and selects a posterior mode. Confidence intervals and bootstrap quantify sampling uncertainty under assumptions that a larger sample cannot repair automatically.

## Definition and notation

Let \(D=(x_1,\ldots,x_n)\) be observations from a target population, \(\theta\) its parameter, \(\hat\theta(D)\) an estimator, \(L(\theta;D)=p(D\mid\theta)\) likelihood, and \(\pi(\theta)\) prior density. An estimate is the realized value of the estimator. Its sampling distribution describes values across repeated samples; it is not the distribution of raw observations.

## Sampling, formula and assumptions

Simple random sampling gives each eligible unit equal selection probability. Stratification samples within known groups; cluster sampling selects groups and requires accounting for within-cluster dependence. Convenience samples can retain selection bias regardless of size. Specify the population and observation unit before inference.

\[
\hat\theta_{MLE}=\arg\max_\theta\log L(\theta;D),\qquad
\hat\theta_{MAP}=\arg\max_\theta[\log L(\theta;D)+\log\pi(\theta)].
\]

For IID observations the log likelihood sums individual log densities. MLE need not be unbiased; MAP is not the posterior mean. A uniform prior on a stated parameterization yields the same maximizers, but modes can change under reparameterization.

Bias is \(E[\hat\theta]-\theta\). Mean squared error decomposes as variance plus squared bias when finite. This separates systematic error from sample-to-sample spread.

For IID normal data with unknown variance, let \(\bar x,s\) be sample mean and standard deviation, \(\alpha\) the error level, and \(t_{\nu,q}\) the Student quantile with \(\nu\) degrees of freedom at probability \(q\). An exact mean interval is
\[
\bar x\ \pm\ t_{n-1,1-\alpha/2}\frac{s}{\sqrt n}.
\]

Its confidence level is long-run coverage of the procedure, not posterior probability about the fixed parameter in this observed interval. Large-sample approximations need distributional and dependence checks.

## Numerical example and implementation

```python
import numpy as np
from scipy.stats import t, bootstrap
x = np.array([2.,4.,6.,8.,10.]); n = len(x)
se = x.std(ddof=1)/np.sqrt(n)
interval = x.mean() + np.array([-1.,1.])*t.ppf(0.975,n-1)*se
np.testing.assert_allclose(interval, [2.07351368,9.92648632], atol=1e-8)
# Bernoulli: 3 successes in 5; Beta(2,2) prior gives an interior mode.
successes, trials = 3, 5
mle = successes/trials; map_estimate = (successes+2-1)/(trials+2+2-2)
np.testing.assert_allclose([mle,map_estimate], [0.6,4/7], atol=1e-12)
a = bootstrap((x,), np.mean, method='percentile', n_resamples=2000,
              rng=np.random.default_rng(12))
b = bootstrap((x,), np.mean, method='percentile', n_resamples=2000,
              rng=np.random.default_rng(12))
np.testing.assert_array_equal(a.bootstrap_distribution, b.bootstrap_distribution)
assert a.confidence_interval.low < x.mean() < a.confidence_interval.high
```

## Mechanism, mistakes and limitations

The ordinary bootstrap resamples observations with replacement and recomputes the statistic to approximate its sampling distribution. Percentile intervals use its quantiles; BCa adjusts for bias and acceleration. Neither method fixes nonrepresentative sampling. Use paired resampling for paired units, or an appropriate cluster/block method for dependence; ordinary row bootstrap is not automatically valid for time series. Tiny or degenerate samples can yield unreliable or undefined intervals.

## Evaluation and validation

The interval is checked against an independently calculated value, MLE/MAP against a simple count formula, and bootstrap repeatability within the tested environment. A single interval containing the sample mean is not a coverage study. Bootstrap coverage and estimator consistency remain analytical/application-specific questions.

## References

- [Pishro-Nik — 8.2.3 Maximum likelihood estimation](https://www.probabilitycourse.com/chapter8/8_2_3_max_likelihood_estimation.php) — online textbook accessed 2026-12-20; checked 2026-12-20. Likelihood maximization and independent-sample likelihood.
- [Pishro-Nik — 9.1.2 MAP estimation](https://www.probabilitycourse.com/chapter9/9_1_2_MAP_estimation.php) — online textbook accessed 2026-12-20; checked 2026-12-20. Posterior mode as a point estimate.
- [NIST — 1.3.5.2 Confidence Limits for the Mean](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Student interval and repeated-sampling confidence interpretation.
- [SciPy stats.bootstrap — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.bootstrap.html) — 1.16.2; checked 2026-12-20. Resampling with replacement; percentile/basic/BCa methods; degenerate intervals.

## Related knowledge

`stats-probability`, `stats-continuous-distributions`, `stats-descriptive`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
