---
{
  "id": "stats-hypothesis-tests",
  "title": "Hypothesis tests, t-test assumptions, power and multiple comparisons",
  "domain": "probability-statistics",
  "subdomain": "Hypothesis testing",
  "tags": [
    "hypothesis",
    "t-test",
    "p-value",
    "power",
    "anova",
    "multiple-testing"
  ],
  "aliases": [
    "t test",
    "statistical significance",
    "hypothesis testing"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Sampling distributions and confidence intervals"
  ],
  "related_entries": [
    "stats-estimation",
    "stats-discrete-distributions",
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
      "title": "NIST \u2014 7.1.3 Statistical tests",
      "url": "https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Null/alternative, Type I/II errors and power."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.ttest_ind \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.ttest_ind.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Independent two-sample means; equal_var=False selects Welch; p-value interpretation."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.chisquare \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.chisquare.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Goodness-of-fit statistic, expected-count limitations and adjusted degrees of freedom."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.f_oneway \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.f_oneway.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "One-way ANOVA independence, normality and common variance assumptions."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.mannwhitneyu \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.mannwhitneyu.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Independent samples, distributional hypothesis, ties and paired-test distinction."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.false_discovery_control \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.false_discovery_control.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "BH dependence assumptions and BY alternative."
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

# Hypothesis tests, t-test assumptions, power and multiple comparisons

## Summary

A hypothesis test compares observed evidence with a specified null model. Select a test for the estimand, sampling unit and dependence structure; report effect size and uncertainty alongside the p-value. Non-significance is not proof of equivalence.

## Definition and notation

Let \(H_0,H_1\) be null and alternative hypotheses, \(T\) a chosen statistic, \(t_{obs}\) its observed value, and \(\alpha\) a prespecified rejection threshold. A p-value is the probability, under the null model and assumptions, of a statistic at least as incompatible with the null as the observed one. “Extreme” depends on the declared one- or two-sided alternative.

Type I error rejects a true null; a valid level-\(\alpha\) test controls its probability at most \(\alpha\). Type II error fails to reject a specified false null, with probability \(\beta\); power is \(1-\beta\). Power depends on effect size, noise, sample size and test design. An effect size expresses a difference in meaningful units or standardized units, not significance.

## Test selection and formulas

Let \(\bar x,s,n\) be sample mean, sample standard deviation and count; \(\mu_0\) a null mean; \(\sigma\) a known population standard deviation. Independent groups use subscripts 1 and 2.

| Test | Statistic or target | Assumptions and limitations |
|---|---|---|
| One-sample z | \((\bar x-\mu_0)/(\sigma/\sqrt n)\) | Known population variance with normal data, or a justified normal approximation; do not substitute a noisy small-sample standard deviation and call it exact. |
| One-sample/paired t | \((\bar x-\mu_0)/(s/\sqrt n)\), \(n-1\) degrees of freedom | IID normal observations for exact reference law. Paired tests apply this to independent pair differences, not to two independent groups. |
| Welch t | \((\bar x_1-\bar x_2)/\sqrt{s_1^2/n_1+s_2^2/n_2}\) | Independent groups; unequal variances allowed; approximate degrees of freedom. Small skewed samples or outliers can invalidate the approximation. Pooled Student t additionally assumes equal variances. |
| Chi-square | \(\sum_i(O_i-E_i)^2/E_i\), observed/expected counts \(O_i,E_i\) | Categorical goodness of fit or independence with adequate expected counts and appropriate degrees of freedom; sparse cells may need exact methods. |
| One-way ANOVA | Ratio of between-group to within-group mean squares | Classical version: independent normal errors and common variance. Rejection says not all means agree; it does not identify which pairs differ. |
| Mann–Whitney U | Rank comparison of two independent distributions | Requires independent observations; a pure median/location interpretation needs comparable shapes. Handle ties explicitly. Wilcoxon signed-rank addresses paired differences with its own symmetry assumptions. |

## Multiple comparisons

For \(m\) tests, Bonferroni uses \(\alpha/m\) per test to control the chance of any false rejection. Benjamini–Hochberg controls expected false-discovery proportion under independence or suitable positive dependence; Benjamini–Yekutieli accommodates arbitrary dependence more conservatively. Define the hypothesis family before looking at outcomes.

## Numerical example and implementation

```python
import numpy as np
from scipy import stats
a = np.array([1.,2.,4.,5.]); b = np.array([2.,4.,6.,8.,10.])
v1, v2 = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
T = (a.mean()-b.mean())/np.sqrt(v1+v2)
df = (v1+v2)**2/(v1*v1/(len(a)-1)+v2*v2/(len(b)-1))
pvalue = 2*stats.t.sf(abs(T), df)
result = stats.ttest_ind(a,b,equal_var=False)
np.testing.assert_allclose([result.statistic,result.pvalue,result.df], [T,pvalue,df], atol=1e-12)
np.testing.assert_allclose(stats.chisquare([10.,10.,10.]).pvalue, 1., atol=1e-12)
adjusted = stats.false_discovery_control([0.01,0.04,0.20], method='bh')
np.testing.assert_allclose(adjusted, [0.03,0.06,0.20], atol=1e-12)
assert stats.mannwhitneyu([1,2,3],[4,5,6],method='exact').statistic == 0
```

## Mistakes and limitations

A p-value is not the probability the null is true, a replication probability or the probability results arose “by chance.” Tiny effects can be significant with large samples. Repeated unplanned peeking and selecting favorable outcomes invalidate nominal error guarantees. Report confidence intervals, practical thresholds and design limitations. Equivalence requires an explicit equivalence test and margin.

## Evaluation and validation

Tests compare Welch calculations to a library reference, exact null-fit counts, BH adjusted values and an ordered rank example. They do not establish power or Type I error for every data-generating process; simulation and design-specific diagnostics are still needed.

## References

- [NIST — 7.1.3 Statistical tests](https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Null/alternative, Type I/II errors and power.
- [SciPy stats.ttest_ind — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.ttest_ind.html) — 1.16.2; checked 2026-12-20. Independent two-sample means; equal_var=False selects Welch; p-value interpretation.
- [SciPy stats.chisquare — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.chisquare.html) — 1.16.2; checked 2026-12-20. Goodness-of-fit statistic, expected-count limitations and adjusted degrees of freedom.
- [SciPy stats.f_oneway — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.f_oneway.html) — 1.16.2; checked 2026-12-20. One-way ANOVA independence, normality and common variance assumptions.
- [SciPy stats.mannwhitneyu — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.mannwhitneyu.html) — 1.16.2; checked 2026-12-20. Independent samples, distributional hypothesis, ties and paired-test distinction.
- [SciPy stats.false_discovery_control — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.false_discovery_control.html) — 1.16.2; checked 2026-12-20. BH dependence assumptions and BY alternative.

## Related knowledge

`stats-estimation`, `stats-discrete-distributions`, `stats-continuous-distributions`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
