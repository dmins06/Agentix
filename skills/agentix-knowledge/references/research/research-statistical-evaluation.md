---
{
  "id": "research-statistical-evaluation",
  "title": "Statistical evaluation, effect sizes and multiple testing",
  "domain": "research",
  "subdomain": "Statistical evaluation",
  "tags": [
    "effect-sizes",
    "bootstrap-ci",
    "nonparametric-tests",
    "multiple-testing",
    "false-discovery-rate",
    "classifier-comparison"
  ],
  "aliases": [
    "Cohens d and Cliffs delta",
    "Holm-Bonferroni and Benjamini-Hochberg",
    "Wilcoxon Friedman McNemar tests"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "P-values, confidence intervals, paired vs independent sampling and hypothesis tests"
  ],
  "related_entries": [
    "research-experimental-design",
    "research-methodology-reproducibility",
    "stats-hypothesis-tests",
    "stats-estimation",
    "stats-monte-carlo",
    "ml-classification-metrics"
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
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Statistical Comparisons of Classifiers over Multiple Data Sets",
      "url": "https://jmlr.org/papers/v7/demsar06a.html",
      "version": "JMLR vol. 7 (2006); accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Wilcoxon signed-rank test for paired classifier comparison and Friedman test for comparing multiple classifiers across datasets."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Controlling the False Discovery Rate",
      "url": "https://www.jstor.org/stable/2346101",
      "version": "JRSS B 57(1) 1995; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Benjamini-Hochberg step-up procedure controls the expected proportion of false discoveries under independence or positive dependence."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "SciPy Stats Reference",
      "url": "https://docs.scipy.org/doc/scipy/reference/stats.html",
      "version": "SciPy 1.18.0 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "API definitions for wilcoxon, friedmanchisquare, binomtest, bootstrap and false_discovery_control."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; SciPy 1.18.0"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python statistical-evaluation suite verified deterministically on CPU using scipy.stats (wilcoxon, friedmanchisquare, binomtest, false_discovery_control) and manual Holm-Bonferroni/effect-size calculations.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Statistical evaluation, effect sizes and multiple testing

## Summary

Evaluating empirical claims requires magnitude estimates, uncertainty intervals and multiplicity control—not isolated raw p-values. Pair standardized or nonparametric effect sizes (Cohen's $d$, Cliff's $\delta$) with bootstrap confidence intervals, match statistical tests to data structure (Wilcoxon signed-rank, Friedman, McNemar), and adjust across simultaneous comparisons using Holm-Bonferroni (FWER) or Benjamini-Hochberg (FDR).

## Effect sizes: magnitude beyond p-values

A small p-value only indicates compatibility with the null hypothesis; with very large samples, trivial differences become "significant." Report effect sizes alongside uncertainty intervals.

### Cohen's $d$ and paired $d_z$

Let two independent groups have sample means $\bar{x}, \bar{y}$, sample variances $s_x^2, s_y^2$, and sizes $n_x, n_y$. The pooled standard deviation is
$$
s_p = \sqrt{\frac{(n_x - 1)s_x^2 + (n_y - 1)s_y^2}{n_x + n_y - 2}}, \qquad d = \frac{\bar{x} - \bar{y}}{s_p}.
$$
For paired observations $D_i = X_i - Y_i$ with sample mean $\bar{D}$ and standard deviation $s_D$, the paired standardized effect is $d_z = \bar{D} / s_D$. Small-sample bias can be reduced with Hedges' $g = J \cdot d$ where $J \approx 1 - \frac{3}{4\nu - 1}$ and $\nu = n_x + n_y - 2$.

### Cliff's delta ($\delta$)

For ordinal or heavily skewed distributions where means and variances distort comparisons, Cliff's $\delta$ measures stochastic dominance directly:
$$
\delta = \frac{1}{n_x n_y}\sum_{i=1}^{n_x}\sum_{j=1}^{n_y} \operatorname{sign}(x_i - y_j) \in [-1, 1],
$$
where $\delta = 0$ indicates complete overlap, $\delta = +1$ means every $x_i > y_j$, and $\delta = -1$ means every $x_i < y_j$. It is invariant to strictly monotone transformations and robust to outliers.

## Bootstrap confidence intervals

When analytic sampling distributions are unknown or skewed (e.g., F1 score, median difference, Cliff's $\delta$), nonparametric bootstrap resamples the observed empirical units $B$ times with replacement (preserving pairing when comparing paired scores $D_i = X_i - Y_i$). Let $\hat{\theta}^{*(1)}, \dots, \hat{\theta}^{*(B)}$ be bootstrap replicates of estimator $\hat{\theta}$. A $(1 - \alpha)$ percentile interval is:
$$
\left[\hat{\theta}^*_{(\alpha/2)},\; \hat{\theta}^*_{(1 - \alpha/2)}\right].
$$
For small or skewed samples, bias-corrected and accelerated (BCa) intervals improve coverage accuracy. Always resample independent **units** (e.g., users, datasets, or documents), never individual correlated tokens or repeated measurements within a cluster.

## Choosing paired and multi-model tests

Following Demšar's recommendations for comparing models without assuming normality of cross-dataset metrics:

| Design | Recommended test | Key statistic / null hypothesis | SciPy tool |
| --- | --- | --- | --- |
| **Two models, paired continuous scores across $N$ datasets** | Wilcoxon signed-rank | Ranks $|D_i|$, compares signed rank sums; $H_0$: symmetric differences around 0 | `scipy.stats.wilcoxon` |
| **$k \ge 3$ models across $N$ datasets (blocked)** | Friedman test | Ranks models within each dataset; let $R_j$ be mean rank of model $j$: $\chi_F^2 = \frac{12N}{k(k+1)}\left[\sum_{j=1}^k R_j^2 - \frac{k(k+1)^2}{4}\right]$ | `scipy.stats.friedmanchisquare` |
| **Two binary classifiers on the same $n$ test examples** | McNemar's test | Uses discordant counts $b$ (A right, B wrong) and $c$ (A wrong, B right); exact binomial $b \sim \operatorname{Bin}(b+c, 0.5)$ | `scipy.stats.binomtest(b, b+c, 0.5)` |

Note that when $b + c$ is small (e.g., $< 25$), prefer the exact binomial form of McNemar's test over the asymptotic $\chi^2 = (|b-c|-1)^2 / (b+c)$ approximation. Also remember that a significant Friedman omnibus test only says *at least one* model rank differs; follow up with pairwise Wilcoxon tests plus multiplicity correction.

## Multiple testing corrections

Testing $m$ hypotheses simultaneously at per-test level $\alpha$ inflates the family-wise error rate (FWER, probability of at least one false positive) to $1 - (1-\alpha)^m$ under independence. Sort raw p-values as $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.

### Holm-Bonferroni (FWER control)

Holm's step-down method controls FWER strongly under **arbitrary** dependence and strictly dominates plain Bonferroni in power:
$$
\tilde{p}_{(i)}^{\text{Holm}} = \min\!\left(1,\; \max_{j \le i} (m - j + 1) p_{(j)}\right).
$$
Reject all hypotheses up to the first index where $\tilde{p}_{(i)}^{\text{Holm}} > \alpha$.

### Benjamini-Hochberg (FDR control)

When exploring many hypotheses (e.g., ablations, feature screens, subgroup scans), controlling the **false discovery rate** (FDR, expected proportion of false rejections among all rejections) offers higher power than FWER. Under independence or positive regression dependence (PRDS), Benjamini-Hochberg adjusted p-values (step-up) are:
$$
\tilde{p}_{(i)}^{\text{BH}} = \min\!\left(1,\; \min_{j \ge i} \frac{m}{j} p_{(j)}\right).
$$
Equivalently, find the largest $k$ such that $p_{(k)} \le \frac{k}{m} q$ and reject hypotheses $(1), \dots, (k)$ at target FDR $q$.

## When to use and when not to use

Use Wilcoxon signed-rank and Friedman tests for non-normal cross-dataset benchmarks with $N \ge 10$–$15$ paired datasets; with very small $N$ (e.g., $N = 3$–$5$), nonparametric rank tests have minimal attainable p-values (for $N=5$ two-sided Wilcoxon, minimum $p = 0.0625$). Do **not** apply McNemar's test blindly across correlated cross-validation folds without acknowledging training-set overlap; McNemar is cleanest on a single independent held-out evaluation set. Choose Holm-Bonferroni for strict confirmatory error control (low false-positive tolerance) and Benjamini-Hochberg for high-throughput exploratory discovery.

## Common mistakes

- Using an independent two-sample t-test on **paired** dataset scores, throwing away blocking power and invalidating independence.
- Reporting Cohen's $d$ without clarifying whether the denominator is pooled SD ($d$) or difference SD ($d_z$).
- Applying Benjamini-Hochberg post-hoc only to the subset of comparisons deemed "interesting," destroying FDR control.
- Forgetting that failing to reject $H_0$ ($p > 0.05$) does not prove equivalence—check whether the confidence interval excludes the minimum meaningful effect $\delta$.
- Comparing raw p-values against $\alpha = 0.05$ across 20 ablations or benchmarks without multiplicity adjustment.

## Implementation

The following deterministic CPU script computes Cohen's $d_z$, Cliff's $\delta$, a paired bootstrap 95% CI, Wilcoxon signed-rank, Friedman omnibus test across four models on 12 datasets, exact McNemar's test on discordant predictions, and both Holm-Bonferroni and Benjamini-Hochberg FDR adjusted p-values (cross-checking BH against `scipy.stats.false_discovery_control`).

```python
import numpy as np
from scipy import stats


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float(np.mean(np.sign(diff)))


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        rank_1based = rev_rank + 1
        idx = order[rev_rank]
        val = (m / rank_1based) * pvals[idx]
        running_min = min(running_min, val)
        adj[idx] = min(1.0, running_min)
    return adj


rng = np.random.default_rng(20261222)
n_datasets = 12
base = rng.uniform(0.70, 0.88, size=n_datasets)
m_a = np.clip(base + rng.normal(0.032, 0.020, size=n_datasets), 0.0, 1.0)
m_b = np.clip(base + rng.normal(0.000, 0.015, size=n_datasets), 0.0, 1.0)
m_c = np.clip(base + rng.normal(-0.010, 0.018, size=n_datasets), 0.0, 1.0)
m_d = np.clip(base + rng.normal(0.012, 0.022, size=n_datasets), 0.0, 1.0)

diff = m_a - m_b
cohens_dz = float(np.mean(diff) / np.std(diff, ddof=1))
delta = cliffs_delta(m_a, m_b)

# Paired percentile bootstrap 95% CI for mean difference
boot_means = np.mean(
    diff[rng.integers(0, n_datasets, size=(4000, n_datasets))], axis=1
)
ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

wilc = stats.wilcoxon(m_a, m_b, alternative="two-sided")
fried = stats.friedmanchisquare(m_a, m_b, m_c, m_d)

# McNemar exact test on discordant counts: b=38 (A right, B wrong), c=19 (A wrong, B right)
mcnemar = stats.binomtest(k=38, n=38 + 19, p=0.5, alternative="two-sided")

raw_p = np.array([0.004, 0.015, 0.022, 0.049, 0.210, 0.640])
p_holm = holm_bonferroni(raw_p)
p_bh = benjamini_hochberg(raw_p)
p_bh_scipy = stats.false_discovery_control(raw_p, method="bh")
assert np.allclose(p_bh, p_bh_scipy, atol=1e-12)

print(
    f"dz={cohens_dz:.3f} cliffs_d={delta:.3f} ci95=[{ci_low:.3f},{ci_high:.3f}] "
    f"wilcoxon_p={wilc.pvalue:.4f} friedman_p={fried.pvalue:.4f} "
    f"mcnemar_p={mcnemar.pvalue:.4f} holm_rej={int((p_holm <= 0.05).sum())} "
    f"bh_rej={int((p_bh <= 0.05).sum())}"
)
```

## Evaluation and validation

Double-check test assumptions visually and numerically: inspect difference histograms/Q-Q plots for symmetry (Wilcoxon assumes symmetric differences around the median), verify exact tie-handling behavior (`zero_method`) in rank tests, check bootstrap stability across resample counts $B$, and assert that adjusted p-values are monotone with respect to raw p-value ordering and match `scipy.stats.false_discovery_control`.

## Computational considerations

Vectorized Cliff's $\delta$ uses $O(n_x n_y)$ memory; for large arrays ($> 10^4$ elements), compute dominance counts via sorting and `np.searchsorted` in $O((n_x + n_y) \log n_y)$ time and $O(n_x + n_y)$ memory. Percentile bootstrap with $B = 2000$–$10000$ replicates executes in milliseconds for scalar means; use streaming batches when $B \cdot N$ exceeds tens of millions of floats.

## References

- Janez Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7 (2006): [https://jmlr.org/papers/v7/demsar06a.html](https://jmlr.org/papers/v7/demsar06a.html)
- Yoav Benjamini and Yosef Hochberg, *Controlling the False Discovery Rate*, JRSS B 57(1) (1995): [https://www.jstor.org/stable/2346101](https://www.jstor.org/stable/2346101)
- SciPy Developers, *SciPy Stats Reference*: [https://docs.scipy.org/doc/scipy/reference/stats.html](https://docs.scipy.org/doc/scipy/reference/stats.html)

## Related entries

- `research-experimental-design`
- `research-methodology-reproducibility`
- `stats-hypothesis-tests`
- `stats-estimation`
- `stats-monte-carlo`
- `ml-classification-metrics`
