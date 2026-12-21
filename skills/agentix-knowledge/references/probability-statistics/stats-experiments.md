---
{
  "id": "stats-experiments",
  "title": "Randomized experiments, A/B testing, effect size and sample size",
  "domain": "probability-statistics",
  "subdomain": "Experimental design",
  "tags": [
    "experiments",
    "ab-test",
    "randomization",
    "power",
    "causality",
    "confounding"
  ],
  "aliases": [
    "A/B test",
    "AB testing",
    "sample size",
    "randomized experiment"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Estimation, hypothesis testing and sampling units"
  ],
  "related_entries": [
    "stats-hypothesis-tests",
    "stats-regression",
    "stats-estimation"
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
      "title": "NIST \u2014 5.3.3.1 Completely randomized designs",
      "url": "https://www.itl.nist.gov/div898/handbook/pri/section3/pri331.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Random allocation of factor levels to experimental units."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NIST \u2014 7.2.2.2 Sample sizes required",
      "url": "https://www.itl.nist.gov/div898/handbook/prc/section2/prc222.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Sample size depends on alpha, beta, variance and target difference; normal approximation."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "OpenStax Introductory Statistics 2e \u2014 1.4",
      "url": "https://openstax.org/books/introductory-statistics-2e/pages/1-4-experimental-design-and-ethics",
      "version": "2nd edition; web accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Experimental units, random assignment, confounding and control groups."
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

# Randomized experiments, A/B testing, effect size and sample size

## Summary

Evaluate an A/B test as a randomized experiment with a predefined population, unit, outcome, effect threshold and stopping rule. Report the estimated effect and uncertainty alongside significance; check assignment and measurement before attributing differences to treatment.

## Definition and notation

Let \(Y_i(1),Y_i(0)\) be unit \(i\)'s potential outcomes under treatment/control, and \(\tau=E[Y(1)-Y(0)]\) the target average effect. Only one potential outcome is observed per unit. Let \(\bar y_1,\bar y_0\), \(s_1^2,s_0^2\) and \(n_1,n_0\) be group means, sample variances and counts.

## Mechanism and assumptions

Random assignment breaks systematic association between treatment and pretreatment causes in expectation; it does not guarantee exact balance in a finite sample. A causal interpretation also needs consistent treatment definitions, no problematic interference, and an analysis respecting assignment and missingness. Random sampling concerns generalization to a population; random assignment concerns treatment comparison. Correlation without this design or a justified identification strategy can reflect confounding.

A difference-in-means estimate is \(\hat\tau=\bar y_1-\bar y_0\). Under independent group sampling, its estimated standard error is
\[
SE=\sqrt{s_1^2/n_1+s_0^2/n_0}.
\]
Use a Welch interval for suitable continuous outcomes; binary proportions, ratios, clustered users and repeated sessions require corresponding analysis choices. Treating many events from one user as independent inflates apparent sample size.

## Planning and sample size

Let \(\delta>0\) be the smallest effect of interest, \(\sigma\) a planning standard deviation shared by groups, \(\alpha\) two-sided test size, \(1-\beta\) target power, and \(z_q\) a standard-normal quantile. For balanced independent normal means with known common variance, a useful approximation is
\[
n_{\text{per group}}\approx\frac{2\sigma^2(z_{1-\alpha/2}+z_{1-\beta})^2}{\delta^2}.
\]
The factor two comes from the variance of a difference of two group means. It ignores the small opposite-tail contribution and unknown-variance correction. Round up; account separately for attrition, clustering, multiplicity and the actual outcome distribution.

## Numerical example and implementation

```python
import math
import numpy as np
from scipy.stats import norm
alpha, power, sigma, delta = 0.05, 0.8, 1., 0.5
critical = norm.ppf(1-alpha/2)
n = math.ceil(2*sigma*sigma*(critical+norm.ppf(power))**2/delta**2)
assert n == 63
shift = delta / np.sqrt(2*sigma*sigma/n)
actual_power = norm.sf(critical-shift)+norm.cdf(-critical-shift)
assert actual_power >= power
# Allocation is deterministic only within the recorded RNG environment.
rng = np.random.default_rng(2026)
assignment = rng.permutation(np.repeat([0,1],n))
assert np.bincount(assignment).tolist() == [n,n]
np.testing.assert_allclose(np.sqrt(1/100+1/100), np.sqrt(0.02), atol=1e-12)
```

## Practical evaluation and limitations

Specify primary metric, guardrails, assignment unit and exclusions before launch. Check allocation ratios, logging, attrition and contamination; then estimate effects with intervals, compare the practical threshold and apply the planned multiplicity rule. Do not stop at the first favorable p-value unless a valid sequential procedure was designed. Post-hoc subgroups are exploratory. A nonsignificant result may be inconclusive rather than evidence of no useful effect.

## Evaluation and validation

The example checks the planning formula against normal-tail power under exactly its assumptions and verifies balanced assignment counts. It is not a universal sample-size calculator or an executed product experiment; causal assumptions and logging quality cannot be tested by this toy calculation.

## References

- [NIST — 5.3.3.1 Completely randomized designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri331.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Random allocation of factor levels to experimental units.
- [NIST — 7.2.2.2 Sample sizes required](https://www.itl.nist.gov/div898/handbook/prc/section2/prc222.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Sample size depends on alpha, beta, variance and target difference; normal approximation.
- [OpenStax Introductory Statistics 2e — 1.4](https://openstax.org/books/introductory-statistics-2e/pages/1-4-experimental-design-and-ethics) — 2nd edition; web accessed 2026-12-20; checked 2026-12-20. Experimental units, random assignment, confounding and control groups.

## Related knowledge

`stats-hypothesis-tests`, `stats-regression`, `stats-estimation`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
