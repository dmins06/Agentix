---
{
  "id": "survival-kaplan-meier-cox",
  "title": "Survival analysis: Kaplan-Meier, log-rank test, Cox hazards, and concordance index",
  "domain": "survival-analysis",
  "subdomain": "Time-to-event modeling",
  "tags": [
    "survival-analysis",
    "kaplan-meier",
    "log-rank-test",
    "cox-proportional-hazards",
    "c-index"
  ],
  "aliases": [
    "right-censored duration modeling",
    "Kaplan-Meier survival curve",
    "Harrell concordance index"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "stats-hypothesis-tests",
    "stats-regression"
  ],
  "related_entries": [
    "stats-probability",
    "stats-hypothesis-tests",
    "stats-regression",
    "ds-business-analytics-uplift"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ],
    "statsmodels": [
      "0.15.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Duration and Survival Analysis — statsmodels documentation",
      "url": "https://www.statsmodels.org/stable/duration.html",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents SurvfuncRight (Kaplan-Meier), survdiff (log-rank test), and PHReg (Cox proportional hazards regression) for right-censored duration data."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "lifelines — Survival Analysis in Python Documentation",
      "url": "https://lifelines.readthedocs.io/en/latest/",
      "version": "latest snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Provides conceptual API overview for survival estimators, proportional-hazards assumptions checks, and Harrell's c-index evaluation (external package not installed in this environment)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1, SciPy 1.18.0, and statsmodels 0.15.0; synthetic right-censored cohort; lifelines referenced conceptually only."
  ],
  "verification_notes": "Both documentation URLs verified HTTP 200 on 2026-12-22. Kaplan-Meier via statsmodels SurvfuncRight, log-rank test via survdiff, Cox PH via PHReg, and custom Harrell c-index executed and asserted on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Survival analysis: Kaplan-Meier, log-rank test, Cox hazards, and concordance index

## Summary

Survival analysis models time-to-event outcomes under right-censoring where some subjects have not yet experienced the event by the end of observation, combining nonparametric Kaplan-Meier survival curves, log-rank group comparisons, semi-parametric Cox proportional hazards regression, and Harrell's concordance index.

## Definition

Let $T > 0$ be the true event time (failure, churn, relapse, or component breakdown) and $C > 0$ be the censoring time. Under **right-censoring**, each subject yields $(Y_i, \delta_i, x_i)$ where $Y_i = \min(T_i, C_i)$ is the observed follow-up duration and $\delta_i = \mathbb{I}[T_i \le C_i]$ is the event indicator ($1$ = event observed, $0$ = censored). Standard unbiased inference relies on **non-informative censoring**: conditional on covariates $x_i$, $C_i$ is independent of $T_i$.

## Mathematical foundations

- **Survival and hazard functions**: For continuous $T$ with density $f(t)$ and CDF $F(t)$:

  $$S(t) = P(T > t) = 1 - F(t), \qquad h(t) = \lim_{\Delta t \to 0^+} \frac{P(t \le T < t + \Delta t \mid T \ge t)}{\Delta t} = \frac{f(t)}{S(t)}$$

  The cumulative hazard is $H(t) = \int_0^t h(u)\,du$, yielding $S(t) = \exp(-H(t))$.

- **Kaplan-Meier (product-limit) estimator**: At ordered distinct event times $t_1 < t_2 < \dots < t_k$, let $n_j$ be the number at risk just before $t_j$ (excluding previously censored subjects) and $d_j$ the number of events at $t_j$:

  $$\hat{S}(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)$$

- **Log-rank test**: To test $H_0: S_1(t) = S_0(t)$ across two groups, at each event time $t_j$ compare observed events $d_{1j}$ against the hypergeometric expectation $E_{1j} = d_j \frac{n_{1j}}{n_j}$ with variance $V_{1j} = \frac{n_{1j} n_{0j} d_j (n_j - d_j)}{n_j^2 (n_j - 1)}$. The statistic $\chi^2 = \frac{(\sum_j (d_{1j} - E_{1j}))^2}{\sum_j V_{1j}}$ follows $\chi^2_1$ asymptotically under $H_0$.

- **Cox proportional hazards model**: Models the hazard as $h(t \mid x) = h_0(t) \exp(\beta^\top x)$, where $h_0(t)$ is an unspecified baseline hazard and $\exp(\beta_k)$ is the constant **hazard ratio** per unit increase in $x_k$. Regression weights $\beta$ maximize the **partial likelihood**:

  $$L(\beta) = \prod_{i : \delta_i = 1} \frac{\exp(\beta^\top x_i)}{\sum_{j \in \mathcal{R}(Y_i)} \exp(\beta^\top x_j)}$$

  where $\mathcal{R}(Y_i) = \{j : Y_j \ge Y_i\}$ is the risk set at time $Y_i$.

- **Harrell's concordance index (c-index)**: Measures ranking quality over comparable pairs $(i, j)$ where the earlier observation is an observed event ($Y_i < Y_j, \delta_i = 1$):

  $$C = \frac{\sum_{(i,j)\text{ comp.}} \left(\mathbb{I}[\hat{r}_i > \hat{r}_j] + 0.5\,\mathbb{I}[\hat{r}_i = \hat{r}_j]\right)}{\#\{\text{comparable pairs}\}}$$

  where $\hat{r}_i = \hat{\beta}^\top x_i$ is the predicted risk score ($C = 0.5$ is random, $1.0$ is perfect ordering). For the log-rank test, define hypergeometric variance $V_{1j} = 0$ when only one subject remains at risk ($n_j = 1$); the example's `harrell_c_index` skips tied event times ($Y_i = Y_j$) as a simplified convention.

## Mechanism

Naive OLS or binary classification on churn/failure drops censored observations (biasing durations downward) or treats them as non-events (ignoring unequal follow-up). Survival estimators instead keep censored subjects in the risk set $\mathcal{R}(t)$ up to their censoring time $Y_i$ and remove them afterward without incrementing $d_j$. In Python, `statsmodels.duration` provides `SurvfuncRight`, `survdiff`, and `PHReg` directly; specialized packages like `lifelines` (referenced conceptually, not installed here) add convenience utilities for Schoenfeld residual plots and spline-based hazards.

## When to use

- Time-to-event outcomes contain ongoing/unobserved cases (active subscribers, ongoing patients, machines still running).
- Decision makers care about **when** an event happens (survival curves, median lifetime, hazard ratios) rather than only a fixed-horizon binary indicator.
- Comparing two cohorts with staggered enrollment or uneven follow-up windows via the log-rank test.

## When not to use

- Censoring is **informative** (e.g., customers cancel monitoring immediately before failing) without inverse probability of censoring weights (IPCW) or competing-risks models.
- Proportional hazards fail sharply (crossing survival curves); prefer stratified Cox, time-varying covariates, or accelerated failure time (AFT) models.
- All subjects share an identical complete follow-up window with zero censoring and only a binary horizon label is needed.

## Implementation

The script simulates two right-censored cohorts with different exponential failure rates, fits Kaplan-Meier curves (`SurvfuncRight`), runs the log-rank test (`survdiff`), estimates a Cox proportional hazards model (`PHReg`), and evaluates Harrell's c-index on the fitted linear risk predictor.

```python
import numpy as np
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff


def harrell_c_index(time: np.ndarray, status: np.ndarray, risk: np.ndarray) -> float:
    concordant = 0.0
    comparable = 0.0
    n = len(time)
    for i in range(n):
        for j in range(i + 1, n):
            if time[i] == time[j]:
                continue
            if time[i] < time[j] and status[i] == 1:
                early, late = i, j
            elif time[j] < time[i] and status[j] == 1:
                early, late = j, i
            else:
                continue
            comparable += 1.0
            if risk[early] > risk[late]:
                concordant += 1.0
            elif risk[early] == risk[late]:
                concordant += 0.5
    return concordant / comparable if comparable > 0 else 0.5


rng = np.random.default_rng(42)
n_per_group = 150
group = np.array([0] * n_per_group + [1] * n_per_group)
# True hazard ratio: exp(0.8) ~ 2.23 for group 1 vs group 0
rate = np.where(group == 1, 0.15 * np.exp(0.8), 0.15)
event_time = rng.exponential(scale=1.0 / rate)
censor_time = rng.uniform(2.0, 10.0, size=2 * n_per_group)
obs_time = np.minimum(event_time, censor_time)
status = (event_time <= censor_time).astype(int)

sf0 = SurvfuncRight(obs_time[group == 0], status[group == 0])
sf1 = SurvfuncRight(obs_time[group == 1], status[group == 1])
stat, pval = survdiff(obs_time, status, group)

cox_res = PHReg(obs_time, group[:, None], status=status).fit()
beta_hat = float(cox_res.params[0])
c_idx = harrell_c_index(obs_time, status, beta_hat * group)

assert sf0.surv_prob[-1] >= 0.0 and sf1.surv_prob[-1] >= 0.0
assert pval < 0.01
assert 0.4 < beta_hat < 1.3
assert c_idx > 0.58

print(
    f"censored={1.0 - status.mean():.2f}, logrank_chi2={stat:.2f}, p={pval:.2e}, "
    f"cox_beta={beta_hat:.2f} (true=0.80), HR={np.exp(beta_hat):.2f}, c_index={c_idx:.3f}"
)
```

## Best practices

- Report the censoring rate and number-at-risk table alongside Kaplan-Meier curves, especially in the right tail where wide confidence intervals occur.
- Check the proportional-hazards assumption (scaled Schoenfeld residuals or log-minus-log plots) before interpreting a single constant hazard ratio.
- Use tie-handling methods (Efron or Breslow) consistently when many events occur at discrete intervals such as monthly billing dates.
- Account for **competing risks** (using cumulative incidence functions rather than naive $1 - \hat{S}(t)$) when an alternative event precludes the event of interest.

## Common mistakes

- **Dropping censored records**: Removing ongoing cases severely underestimates median survival and distorts risk estimates.
- **Coding censoring as $0$ in OLS/logistic regression**: Treating a user observed for 1 week as equivalent to a survivor observed for 2 years introduces severe immortal-time and follow-up bias.
- **Reporting only median survival when curves do not cross 0.5**: With heavy censoring, median survival may be undefined.
- **Overinterpreting the tail of Kaplan-Meier plots**: A single late event when $n_j = 2$ drops survival by 50%, creating misleading visual cliffs.

## Evaluation and validation

- Evaluate discrimination with Harrell's c-index (or Uno's IPCW-weighted c-index under heavy censoring) on a held-out test set.
- Evaluate calibration and overall accuracy at clinically or operationally meaningful horizons $t^*$ using IPCW-adjusted Brier score or integrated Brier score.
- Verify Cox PH numerically against `statsmodels.duration` outputs and sanity-check sign/magnitude of hazard ratios.

## Computational considerations

- Sorting event times and computing Kaplan-Meier / log-rank statistics takes $O(n \log n)$.
- Partial likelihood optimization in Cox PH scales as $O(n p^2)$ per Newton-Raphson step once sorted by time (cumulative risk-set sums avoid $O(n^2)$ inner loops).
- Naive pairwise c-index computation is $O(n^2)$; for large cohorts ($n > 10^4$), use Fenwick-tree / merge-sort implementations running in $O(n \log n)$.

## References

- [Duration and Survival Analysis — statsmodels documentation](https://www.statsmodels.org/stable/duration.html) — stable snapshot; accessed 2026-12-22.
- [lifelines Documentation](https://lifelines.readthedocs.io/en/latest/) — latest snapshot; accessed 2026-12-22.

## Related entries

- `stats-probability`
- `stats-hypothesis-tests`
- `stats-regression`
- `ds-business-analytics-uplift`
