---
{
  "id": "causal-inference-methods",
  "title": "Causal inference: potential outcomes, DAGs, IPW, and difference-in-differences",
  "domain": "causal-inference",
  "subdomain": "Observational and quasi-experimental estimation",
  "tags": [
    "causal-inference",
    "potential-outcomes",
    "propensity-score",
    "difference-in-differences",
    "causal-dags"
  ],
  "aliases": [
    "inverse probability weighting",
    "backdoor criterion",
    "Rubin causal model"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "stats-regression",
    "stats-experiments"
  ],
  "related_entries": [
    "stats-probability",
    "stats-experiments",
    "stats-regression",
    "ds-business-analytics-uplift",
    "research-statistical-evaluation"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Causal Inference: The Mixtape",
      "url": "https://mixtape.scunning.com/",
      "version": "Online textbook snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "textbook",
      "claims": [
        "Covers potential outcomes (ATE/ATT), DAGs and the backdoor criterion, propensity score weighting, Difference-in-Differences with parallel trends, instrumental variables, and regression discontinuity."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1 and scikit-learn 1.9.0; synthetic observational and panel fixtures only."
  ],
  "verification_notes": "Source URL verified HTTP 200 on 2026-12-22. Synthetic confounded IPW/Hájek estimator and Difference-in-Differences 2x2 estimator executed on CPU, verifying bias reduction relative to naive correlation.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Causal inference: potential outcomes, DAGs, IPW, and difference-in-differences

## Summary

Causal inference separates genuine intervention effects from spurious correlation by combining structural identification assumptions (potential outcomes, DAG backdoor criterion, parallel trends, instruments, or discontinuities) with estimators such as propensity-score inverse probability weighting, Difference-in-Differences, and sensitivity analyses.

## Definition

Predictive modeling estimates $E[Y \mid X]$, whereas causal inference estimates the effect of an intervention $E[Y \mid \operatorname{do}(T = t)]$. Under the **Rubin potential outcomes framework**, each unit $i$ has potential outcome $Y_i(1)$ under treatment $T_i = 1$ and $Y_i(0)$ under control $T_i = 0$, but only the realized outcome $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$ is observed (the fundamental problem of causal inference). Key estimands are:

- **Average Treatment Effect (ATE)**: $\tau_{\mathrm{ATE}} = E[Y(1) - Y(0)]$.
- **Average Treatment Effect on the Treated (ATT)**: $\tau_{\mathrm{ATT}} = E[Y(1) - Y(0) \mid T = 1]$.
- **Conditional Average Treatment Effect (CATE)**: $\tau(x) = E[Y(1) - Y(0) \mid X = x]$.

## Mathematical foundations

- **Identification assumptions**: Under **SUTVA** (no interference between units and consistent treatment versions), **conditional ignorability / unconfoundedness** $(Y(1), Y(0)) \perp T \mid X$, and **positivity / overlap** $0 < e(X) < 1$ where $e(x) = P(T = 1 \mid X = x)$ is the propensity score, the ATE is identified from observational data.
- **Causal DAGs and backdoor criterion**: In a directed acyclic graph, a covariate set $X$ satisfies the backdoor criterion relative to $(T, Y)$ if (1) no node in $X$ is a descendant of $T$, and (2) $X$ blocks every non-causal path entering $T$ (confounders $T \leftarrow X \rightarrow Y$). Never condition on a **collider** ($T \rightarrow C \leftarrow Y$) or a **mediator** ($T \rightarrow M \rightarrow Y$) when estimating the total effect.
- **Inverse Probability Weighting (IPW)**: Using estimated propensity scores $\hat{e}(X_i)$, the Horvitz-Thompson estimator is:

  $$\hat{\tau}_{\mathrm{IPW}} = \frac{1}{n} \sum_{i=1}^{n} \left(\frac{T_i Y_i}{\hat{e}(X_i)} - \frac{(1 - T_i) Y_i}{1 - \hat{e}(X_i)}\right)$$

  The **Hájek** stabilized version divides each term by the sum of its weights rather than $n$, reducing variance when propensities approach $0$ or $1$.
- **Difference-in-Differences (DiD)**: For panel data across pre ($t = 0$) and post ($t = 1$) periods with treated group $G = 1$ and comparison group $G = 0$, the 2x2 DiD estimator is:

  $$\hat{\tau}_{\mathrm{DiD}} = \left(\bar{Y}_{G=1,t=1} - \bar{Y}_{G=1,t=0}\right) - \left(\bar{Y}_{G=0,t=1} - \bar{Y}_{G=0,t=0}\right)$$

  This identifies $\tau_{\mathrm{ATT}}$ under the **parallel trends** assumption: absent treatment, both groups would have experienced the same average outcome change over time.
- **Quasi-experimental alternatives (conceptual)**: **Instrumental variables (IV)** use an exogenous instrument $Z$ affecting $T$ (relevance) and influencing $Y$ only through $T$ (exclusion restriction) to identify a local average treatment effect (LATE). **Regression discontinuity designs (RDD)** exploit a sharp or fuzzy threshold rule $T_i = \mathbb{I}[R_i \ge c]$ assuming continuity of potential outcomes at cutoff $c$.

## Mechanism

Observational treatment assignment creates **selection bias**: $E[Y \mid T=1] - E[Y \mid T=0] = \tau_{\mathrm{ATT}} + \big(E[Y(0) \mid T=1] - E[Y(0) \mid T=0]\big)$. Weighting units by $1/e(X)$ or $1/(1-e(X))$ constructs a pseudo-population in which covariates $X$ are balanced across treated and control arms, mimicking a randomized experiment. DiD instead removes time-invariant unobserved confounding by differencing within-group baselines, while subtracting the control-group time trend removes common macro shocks.

**Sensitivity checks** stress-test untestable assumptions: inspect standardized mean differences (SMD < 0.1) and propensity overlap histograms for IPW, run pre-trend event studies and placebo lead tests for DiD, and apply Rosenbaum bounds or E-values to quantify how strong an unmeasured confounder must be to explain away the estimate.

## When to use

- Randomized A/B experiments are unethical, infeasible, or prohibitively expensive, yet reliable confounder logs or natural experiments exist.
- Evaluating policy, pricing, or marketing interventions where biased historical assignment makes raw group comparisons misleading.
- Panel histories allow testing pre-treatment parallel trends prior to a staggered or binary rollout.

## When not to use

- Key confounders driving treatment assignment are unrecorded and no valid instrument, discontinuity, or panel parallel-trend design exists.
- Propensity scores pile up near $0$ or $1$ (positivity violation), making IPW weights explode and estimates extrapolate beyond observed support.
- The goal is purely observational forecasting with no planned intervention on the target variable.

## Implementation

The script below simulates two textbook scenarios: (1) a confounded cross-sectional study where naive difference-in-means is heavily biased while Hájek IPW with logistic propensity scores recovers the true $\mathrm{ATE} = 2.0$ and improves covariate balance (note: `smd()` uses weighted variances in the denominator; in practice, pairing with the unweighted pooled SD avoids shrinking SMD via weight-inflated variance); (2) a 2x2 Difference-in-Differences panel recovering the true $\mathrm{ATT} = 3.0$ despite baseline level differences and a shared time trend.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression


def smd(x: np.ndarray, t: np.ndarray, weights: np.ndarray | None = None) -> float:
    if weights is None:
        weights = np.ones_like(x, dtype=float)
    w1, w0 = weights[t == 1], weights[t == 0]
    x1, x0 = x[t == 1], x[t == 0]
    m1 = np.average(x1, weights=w1)
    m0 = np.average(x0, weights=w0)
    v1 = np.average((x1 - m1) ** 2, weights=w1)
    v0 = np.average((x0 - m0) ** 2, weights=w0)
    return float(abs(m1 - m0) / np.sqrt(0.5 * (v1 + v0)))


rng = np.random.default_rng(42)
n = 2000
true_ate = 2.0
x = rng.normal(size=n)
logits = 1.2 * x
p_treat = 1.0 / (1.0 + np.exp(-logits))
t = rng.binomial(1, p_treat)
y = 1.0 + 3.0 * x + true_ate * t + rng.normal(scale=1.0, size=n)

naive_diff = y[t == 1].mean() - y[t == 0].mean()
ps_model = LogisticRegression().fit(x[:, None], t)
e_hat = np.clip(ps_model.predict_proba(x[:, None])[:, 1], 0.02, 0.98)
ipw_w = np.where(t == 1, 1.0 / e_hat, 1.0 / (1.0 - e_hat))
hajek_ate = (
    np.sum(ipw_w[t == 1] * y[t == 1]) / np.sum(ipw_w[t == 1])
    - np.sum(ipw_w[t == 0] * y[t == 0]) / np.sum(ipw_w[t == 0])
)

smd_raw = smd(x, t)
smd_ipw = smd(x, t, ipw_w)
assert abs(hajek_ate - true_ate) < 0.25
assert abs(naive_diff - true_ate) > 1.0
assert smd_ipw < 0.1 < smd_raw

# 2x2 Difference-in-Differences panel with baseline gap and common trend
true_att = 3.0
g = rng.binomial(1, 0.5, size=n)
y0 = 5.0 + 2.0 * g + rng.normal(scale=1.0, size=n)
y1 = 5.0 + 2.0 * g + 1.5 + true_att * g + rng.normal(scale=1.0, size=n)
did_est = (y1[g == 1].mean() - y0[g == 1].mean()) - (y1[g == 0].mean() - y0[g == 0].mean())
assert abs(did_est - true_att) < 0.2

print(
    f"naive={naive_diff:.2f}, hajek_ipw={hajek_ate:.2f} (true={true_ate:.1f}), "
    f"SMD_raw={smd_raw:.2f}->SMD_ipw={smd_ipw:.3f}, DiD={did_est:.2f} (true={true_att:.1f})"
)
```

## Best practices

- Draw an explicit causal DAG before selecting control variables so confounders are included while colliders and post-treatment mediators are excluded.
- Check covariate balance (SMD < 0.1) and propensity overlap before reading treatment-effect estimates.
- Prefer **doubly robust** estimators (AIPW) when combining propensity scores with outcome regression, so consistency holds if either nuisance model is correctly specified.
- Compute uncertainty with cluster-robust standard errors or unit-level bootstrap (especially for panel DiD to handle serial correlation).

## Common mistakes

- **Controlling for everything available**: Adding post-treatment mediators biases total effect estimates, and adding colliders opens spurious backdoor paths (M-bias / selection bias).
- **Ignoring extreme weights**: Untrimmed propensities near $0$ or $1$ allow a handful of observations to dominate the IPW estimate.
- **Equating non-significant pre-trends with proof of parallel trends**: Low power in pre-period tests does not verify the counterfactual post-treatment trajectory.
- **Confusing predictive feature importance with causal impact**: High SHAP or regression coefficients on correlated variables do not justify interventional decisions.

## Evaluation and validation

- Because counterfactuals are unobserved, validate identification via DAG review, positivity checks, covariate balance diagnostics, placebo outcome/time tests, and sensitivity analyses (e.g., E-values).
- Use cross-fitting when flexible ML models estimate nuisance functions ($\hat{e}(x)$, $\hat{\mu}_t(x)$) to prevent overfitting bias.
- When possible, run synthetic data recovery tests where the true data-generating process is known before trusting pipeline code on real logs.

## Computational considerations

- Logistic/linear IPW and 2x2 DiD run in $O(np^2)$ or faster; cluster bootstrap scales linearly with the number of resamples $B$.
- Overlap trimming or weight stabilization prevents numerical instability without altering asymptotic targets inside the common-support region.

## References

- [Causal Inference: The Mixtape (Scott Cunningham)](https://mixtape.scunning.com/) — Online textbook snapshot; accessed 2026-12-22.

## Related entries

- `stats-probability`
- `stats-experiments`
- `stats-regression`
- `ds-business-analytics-uplift`
- `research-statistical-evaluation`
