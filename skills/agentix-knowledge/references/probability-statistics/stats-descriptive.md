---
{
  "id": "stats-descriptive",
  "title": "Descriptive statistics, robust summaries and outliers",
  "domain": "probability-statistics",
  "subdomain": "Descriptive statistics",
  "tags": [
    "mean",
    "median",
    "quantiles",
    "variance",
    "skewness",
    "kurtosis",
    "outliers"
  ],
  "aliases": [
    "descriptive statistics",
    "interquartile range",
    "robust statistics"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Samples and population moments"
  ],
  "related_entries": [
    "stats-probability",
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
      "title": "NIST handbook \u2014 1.3.5.1 Measures of Location",
      "url": "https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Mean, median and mode definitions."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NIST handbook \u2014 1.3.5.6 Measures of Scale",
      "url": "https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Variance, standard deviation, MAD and interquartile range."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy quantile \u2014 Parameters and Notes",
      "url": "https://numpy.org/doc/2.4/reference/generated/numpy.quantile.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Linear interpolation and alternative quantile methods."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.skew \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.skew.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Standardized third central moment and bias correction."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.kurtosis \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.kurtosis.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Fisher excess versus Pearson kurtosis."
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

# Descriptive statistics, robust summaries and outliers

## Summary

Describe center, spread and shape together. Means and standard deviations are sensitive to extremes; medians and quantile-based summaries help characterize contaminated or skewed data. An outlier flag is a reason to investigate, not an automatic deletion rule.

## Definition and notation

Let \(x_1,\ldots,x_n\) be finite observations, \(\bar x\) their mean, \(\tilde x\) their median, \(Q_p\) the quantile at probability \(p\in[0,1]\), and \(m_r=n^{-1}\sum_i(x_i-\bar x)^r\) the sample central moment of order \(r\). The mode is the most frequent value; ties can give several modes. For continuous observations, a density mode needs smoothing or a model.

## Formula and mechanism

\[
\bar x=\frac1n\sum_i x_i,\quad
s^2=\frac{\sum_i(x_i-\bar x)^2}{n-1},\quad
s=\sqrt{s^2},\quad IQR=Q_{0.75}-Q_{0.25}.
\]

The \(n-1\) variance denominator estimates population variance without bias under IID finite-variance sampling; describing a complete finite population uses \(n\). A percentile is a quantile with probability expressed out of 100. Quantile interpolation conventions differ, especially in small samples.

Unadjusted sample skewness is \(m_3/m_2^{3/2}\); positive values indicate a longer right tail in the moment sense. Pearson kurtosis is \(m_4/m_2^2\), and excess kurtosis subtracts three. These ratios need nonzero spread and become unstable when tails dominate. Kurtosis describes fourth-moment tail contribution, not simply visual peakedness.

The raw median absolute deviation is \(MAD=\operatorname{median}_i|x_i-\tilde x|\). Unlike standard deviation, a few extreme observations have limited effect on median/MAD. Scaling MAD to estimate normal-distribution standard deviation is an additional modeling choice.

## Applications and implementation

Inspect distributions and groups before normalizing ML features. A common exploratory boxplot rule flags values beyond \([Q_{0.25}-1.5IQR,Q_{0.75}+1.5IQR]\); it is not a universal statistical test.

```python
import numpy as np
from scipy.stats import skew, kurtosis
x = np.array([1.,2.,3.,4.,100.])
q1, q3 = np.quantile(x, [0.25,0.75], method='linear')
median = np.median(x); mad = np.median(np.abs(x-median))
np.testing.assert_allclose([x.mean(),median,mad,q1,q3], [22.,3.,1.,2.,4.], atol=1e-12)
flags = (x<q1-1.5*(q3-q1)) | (x>q3+1.5*(q3-q1))
assert flags.tolist() == [False,False,False,False,True]
np.testing.assert_allclose(np.var([1.,2.,3.], ddof=1), 1., atol=1e-12)
symmetric = np.array([-2.,-1.,0.,1.,2.])
assert abs(skew(symmetric, bias=False)) < 1e-12
np.testing.assert_allclose(kurtosis(symmetric, fisher=False)-3,
                           kurtosis(symmetric, fisher=True), atol=1e-12)
```

## Mistakes and limitations

Record missing-value policy and units. Do not average category codes or delete valid rare events merely because they are extreme. Group mixtures can conceal meaningful subpopulations. Small samples make shape estimates unreliable; a constant sample has undefined standardized shape. Robust summaries may sacrifice efficiency under a clean Gaussian model.

## Evaluation and validation

The contaminated example has mean 22 but median 3; tests check exact quantiles, MAD, flags, sample variance and shape conventions. A real outlier decision needs domain evidence and sensitivity analysis with and without flagged points.

## References

- [NIST handbook — 1.3.5.1 Measures of Location](https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Mean, median and mode definitions.
- [NIST handbook — 1.3.5.6 Measures of Scale](https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Variance, standard deviation, MAD and interquartile range.
- [NumPy quantile — Parameters and Notes](https://numpy.org/doc/2.4/reference/generated/numpy.quantile.html) — 2.4; checked 2026-12-20. Linear interpolation and alternative quantile methods.
- [SciPy stats.skew — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.skew.html) — 1.16.2; checked 2026-12-20. Standardized third central moment and bias correction.
- [SciPy stats.kurtosis — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.kurtosis.html) — 1.16.2; checked 2026-12-20. Fisher excess versus Pearson kurtosis.

## Related knowledge

`stats-probability`, `stats-continuous-distributions`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
