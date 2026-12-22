---
{
  "id": "mlops-drift-monitoring",
  "title": "Data, concept, and prediction drift monitoring metrics and retraining triggers",
  "domain": "mlops",
  "subdomain": "Monitoring and drift detection",
  "tags": [
    "drift-monitoring",
    "population-stability-index",
    "kl-divergence",
    "jensen-shannon",
    "ks-test",
    "wasserstein-distance",
    "retraining-triggers"
  ],
  "aliases": [
    "covariate shift and concept drift",
    "PSI KL JS KS Wasserstein",
    "delayed ground-truth monitoring",
    "distribution shift thresholds"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-hypothesis-tests",
    "math-information-theory"
  ],
  "related_entries": [
    "mlops-lifecycle-governance",
    "mlops-production-reliability",
    "llmops-observability-routing",
    "stats-hypothesis-tests",
    "math-information-theory",
    "se-debugging-ml-data-pipelines"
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
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Evidently AI Documentation",
      "url": "https://docs.evidentlyai.com/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents practical ML monitoring workflows covering data drift, prediction drift, data quality, and statistical distance tests (KS, Wasserstein, PSI, Jensen-Shannon) with configurable thresholds."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "SciPy Statistical Functions Reference (scipy.stats)",
      "url": "https://docs.scipy.org/doc/scipy/reference/stats.html",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Provides reference implementations of the two-sample Kolmogorov-Smirnov test (ks_2samp) and first Wasserstein / earth mover's distance (wasserstein_distance)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Google Cloud MLOps Architecture: Continuous delivery and automation pipelines in machine learning",
      "url": "https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Positions continuous performance and skew/drift monitoring as the trigger mechanism closing the automated continuous training (CT) feedback loop."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15; numpy 2.5.1; scipy 1.18.0; local computation of PSI, smoothed KL, Jensen-Shannon, KS test, and Wasserstein distance across reference and shifted distributions."
  ],
  "verification_notes": "Source URLs verified 2026-12-22. Executable Python script using numpy 2.5.1 and scipy 1.18.0 verifies all five drift metrics across clean, mean-shifted, and variance-changed windows plus retraining trigger gating.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Data, concept, and prediction drift monitoring metrics and retraining triggers

## Summary

Production ML performance degrades over time due to data drift ($P(X)$ shift), concept drift ($P(Y \mid X)$ shift), and prediction drift ($P(\hat{Y})$ shift), often before delayed ground-truth labels arrive; practitioners therefore pair complementary distribution metrics—PSI, KL divergence, Jensen-Shannon divergence, KS test, and Wasserstein distance—with alert thresholds, data-quality guards, and cooldown-aware retraining triggers.

## Definition

Three distinct shift modes affect deployed models:

- **Data (covariate) drift:** Input feature distribution changes ($P_{\text{prod}}(X) \neq P_{\text{ref}}(X)$) while the true input-to-label relationship stays constant. Detectable immediately without labels.
- **Concept drift:** The conditional relationship between features and target changes ($P_{\text{prod}}(Y \mid X) \neq P_{\text{ref}}(Y \mid X)$)—for example, shifting consumer behavior or new fraud tactics. Requires ground-truth labels or reliable proxy feedback to confirm directly.
- **Prediction drift:** Output score or class distribution shifts ($P_{\text{prod}}(\hat{Y}) \neq P_{\text{ref}}(\hat{Y})$). Acts as an early proxy when labels are delayed, though balanced opposite shifts can mask each other.

**Ground-truth delay:** In domains like credit default (90-day delinquency), churn (30-day window), or medical outcomes, true labels arrive weeks or months after inference. Input and prediction drift serve as leading indicators during that blind window—never as exact substitutes for true business/loss metrics once labels mature.

## Mathematical foundations

Let $p = (p_1, \dots, p_B)$ and $q = (q_1, \dots, q_B)$ be reference and current empirical bin probabilities over $B$ shared bins (smoothed with a small constant $\epsilon > 0$ and renormalized to avoid $\log 0$ or division by zero). Let $F_n(x)$ and $G_m(x)$ be the empirical CDFs of $n$ reference and $m$ production scalar samples.

- **Population Stability Index (PSI):**

$$\operatorname{PSI}(p, q) = \sum_{b=1}^{B} (q_b - p_b) \ln\!\left(\frac{q_b}{p_b}\right)$$

Symmetric and non-negative; equals $D_{\text{KL}}(p \| q) + D_{\text{KL}}(q \| p)$ (Jeffreys divergence). Common industry heuristics: $< 0.10$ negligible, $0.10\text{–}0.25$ moderate investigation, $> 0.25$ significant shift.

- **Kullback-Leibler (KL) divergence:**

$$D_{\text{KL}}(p \| q) = \sum_{b=1}^{B} p_b \ln\!\left(\frac{p_b}{q_b}\right) \ge 0$$

Asymmetric and unbounded; diverges to $+\infty$ when $p_b > 0$ and $q_b = 0$ (hence smoothing is mandatory in practice).

- **Jensen-Shannon (JS) divergence:** Letting $m = \frac{1}{2}(p + q)$:

$$D_{\text{JS}}(p \| q) = \frac{1}{2} D_{\text{KL}}(p \| m) + \frac{1}{2} D_{\text{KL}}(q \| m)$$

Symmetric and strictly bounded: $0 \le D_{\text{JS}}(p \| q) \le \ln 2$ (or $[0, 1]$ using $\log_2$). Its square root $\sqrt{D_{\text{JS}}}$ is a true metric.

- **Two-sample Kolmogorov-Smirnov (KS) statistic:**

$$D_{\text{KS}} = \sup_{x \in \mathbb{R}} \left| F_n(x) - G_m(x) \right| \in [0, 1]$$

Non-parametric, bin-free test sensitive to both location and shape shifts near the median; insensitive to extreme tails and yields tiny $p$-values for negligible shifts when $n, m$ are very large.

- **1D Wasserstein-1 (Earth Mover's) distance:**

$$W_1(F, G) = \int_{-\infty}^{\infty} |F(x) - G(x)| \, dx$$

Expressed in the **original units of feature $X$** (making it directly interpretable), handles non-overlapping supports gracefully, and remains sensitive to tail mass movement. Scale-dependent, so compare normalized $W_1 / \sigma_{\text{ref}}$ across heterogeneous features.

## Mechanism

A comparison of each metric's practical behavior and blind spots clarifies why single-metric monitoring fails:

| Metric | Symmetric? | Range | Bin-free? | Key limitation |
| --- | --- | --- | --- | --- |
| PSI | Yes | $[0, \infty)$ | No | Sensitive to binning strategy and sparse bins; heuristic cutoffs are not universal |
| KL divergence | No | $[0, \infty)$ | No | Explodes on zero-probability bins; direction $D_{\text{KL}}(p\|q) \neq D_{\text{KL}}(q\|p)$ |
| JS divergence | Yes | $[0, \ln 2]$ | No | Saturates cleanly for disjoint supports (loses magnitude signal beyond overlap) |
| KS test | Yes | $[0, 1]$ | Yes | Over-alerts on $p$-value at huge $n$; weak sensitivity in extreme distribution tails |
| Wasserstein-1 | Yes | $[0, \infty)$ | Yes | Unit-dependent; sensitive to extreme single-point outliers |

**Alerting and retraining trigger logic:** Before firing a retraining pipeline, gate alerts sequentially:
1. Check **data integrity first** (missing-rate spikes, broken ETL, unit changes)—retraining on corrupted pipelines bakes bugs into the model.
2. Require **multi-window persistence** (e.g., drift sustained across $k$ consecutive windows) plus **minimum sample size** ($m \ge m_{\min}$).
3. Track **effect size, not just $p$-value** (e.g., normalized $W_1 / \sigma_{\text{ref}} > 0.25$, $\text{PSI} > 0.25$, or $D_{\text{JS}} > 0.05$).
4. Apply a **retraining cooldown** and evaluate candidate performance against the champion on mature labeled holdouts before promotion.

## When to use

- Monitor **feature and prediction drift continuously** in any production model facing non-stationary users, seasonality, or delayed ground truth.
- Pair **Wasserstein-1 (normalized)** and **JS divergence** for robust cross-feature alerting, adding **PSI** when stakeholders (e.g., credit/risk) expect standard regulatory scorecards.
- Add **delayed label evaluation** pipelines (tracking precision/recall, calibration/Brier score, MAE/RMSE) the moment labels mature to catch true concept drift.

## When not to use

- Do not automatically trigger unattended retraining solely because a KS $p$-value dropped below $0.05$ on a feature with low model importance—this wastes compute and causes alert fatigue.
- Do not treat zero feature drift as proof of safety; pure **concept drift** leaves $P(X)$ completely unchanged while destroying accuracy.
- Avoid applying histogram-based metrics (PSI, KL, JS) to tiny sample windows ($m < 100$) where bin noise dominates true shifts.

## Implementation

The following deterministic CPU script using `numpy 2.5.1` and `scipy 1.18.0` computes PSI, smoothed KL divergence, Jensen-Shannon divergence, two-sample KS statistic (`ks_2samp`), and normalized Wasserstein distance (`wasserstein_distance`) across clean, mean-shifted, and variance-inflated production windows, feeding them into a guarded retraining trigger.

```python
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def _binned_probs(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    p_cnt, _ = np.histogram(ref, bins=edges)
    q_cnt, _ = np.histogram(cur, bins=edges)
    p = (p_cnt + eps) / (p_cnt.sum() + eps * len(p_cnt))
    q = (q_cnt + eps) / (q_cnt.sum() + eps * len(q_cnt))
    return p, q


def compute_drift_metrics(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> dict:
    p, q = _binned_probs(ref, cur, bins=bins)
    m = 0.5 * (p + q)
    psi = float(np.sum((q - p) * np.log(q / p)))
    kl = float(np.sum(p * np.log(p / q)))
    js = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    ks_res = ks_2samp(ref, cur)
    w1 = float(wasserstein_distance(ref, cur))
    w1_norm = w1 / (float(np.std(ref, ddof=1)) + 1e-8)
    return {
        "psi": round(psi, 4),
        "kl": round(kl, 4),
        "js": round(js, 4),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_p": round(float(ks_res.pvalue), 4),
        "w1": round(w1, 4),
        "w1_norm": round(w1_norm, 4),
    }


def evaluate_retrain_trigger(
    metrics: dict,
    data_quality_ok: bool,
    consecutive_breaches: int,
    required_persistence: int = 2,
) -> str:
    if not data_quality_ok:
        return "halt_fix_pipeline"
    drifted = (metrics["psi"] > 0.25) or (metrics["js"] > 0.05) or (metrics["w1_norm"] > 0.25)
    if drifted and consecutive_breaches >= required_persistence:
        return "trigger_retraining"
    if drifted:
        return "warn_monitor"
    return "healthy"


def main() -> None:
    rng = np.random.default_rng(2026)
    ref = rng.normal(loc=50.0, scale=10.0, size=2000)
    clean = rng.normal(loc=50.3, scale=10.1, size=1000)
    mean_shift = rng.normal(loc=56.0, scale=10.0, size=1000)
    var_shift = rng.normal(loc=50.0, scale=18.0, size=1000)

    m_clean = compute_drift_metrics(ref, clean)
    m_mean = compute_drift_metrics(ref, mean_shift)
    m_var = compute_drift_metrics(ref, var_shift)

    a_clean = evaluate_retrain_trigger(m_clean, data_quality_ok=True, consecutive_breaches=0)
    a_mean_1 = evaluate_retrain_trigger(m_mean, data_quality_ok=True, consecutive_breaches=1)
    a_mean_2 = evaluate_retrain_trigger(m_mean, data_quality_ok=True, consecutive_breaches=2)
    a_bad_dq = evaluate_retrain_trigger(m_mean, data_quality_ok=False, consecutive_breaches=3)

    assert a_clean == "healthy"
    assert a_mean_1 == "warn_monitor"
    assert a_mean_2 == "trigger_retraining"
    assert a_bad_dq == "halt_fix_pipeline"
    assert m_mean["w1_norm"] > m_clean["w1_norm"] and m_var["psi"] > m_clean["psi"]
    assert 0.0 <= m_mean["js"] <= np.log(2) + 1e-6

    print(
        f"clean(psi={m_clean['psi']},w1n={m_clean['w1_norm']}) "
        f"mean_shift(psi={m_mean['psi']},js={m_mean['js']},w1n={m_mean['w1_norm']}) "
        f"var_shift(psi={m_var['psi']},ks={m_var['ks_stat']}) actions={a_clean}/{a_mean_2}/{a_bad_dq}"
    )


if __name__ == "__main__":
    main()
```

## Best practices

- **Prioritize high-importance features:** Weight drift alerts by SHAP/permutation feature importance so noise features do not drown out critical shifts.
- **Monitor slices, not just global averages:** Opposite shifts across regions, device types, or user segments cancel out in aggregate histograms; stratify drift checks on core cohorts.
- **Use quantile edges from the reference window:** Quantile binning produces equal-mass reference bins, reducing empty-bin volatility compared to equal-width bins on skewed features.
- **Always compare against a fixed reference baseline *and* a rolling recent window:** Fixed references catch slow gradual drift; rolling comparisons catch sudden step-change outages.
- **Log drift alerts alongside model actions:** Record every triggered retraining run, its rationale, and whether the candidate actually beat the champion.

## Common mistakes

- **Retraining on upstream data corruption:** Changing currency units (USD to cents) or sending zeros on a failed join triggers massive drift; running automated CT on broken data destroys the production model.
- **Multiple-testing explosion:** Testing 200 features at $\alpha = 0.05$ yields ~10 false alerts per hour purely by chance; apply Bonferroni/Benjamini-Hochberg adjustments or effect-size thresholds.
- **Ignoring JS saturation on completely disjoint data:** Once reference and production distributions stop overlapping, $D_{\text{JS}}$ flattens at $\ln 2$ even if the shift keeps growing; pair with Wasserstein-1 to preserve distance scale.
- **Choosing static KS thresholds without sample-size awareness:** At $n = 100{,}000$, $D_{\text{KS}} = 0.01$ has an extreme $p$-value despite negligible operational impact.

## Evaluation and validation

- **Synthetic sensitivity calibration:** Inject controlled mean shifts, variance inflation, outlier spikes, and category swaps into held-out reference splits to verify each metric's true-positive and false-positive rates before setting alert thresholds.
- **Historical backtest against incidents:** Replay past labeled degradation incidents to measure lead time between the first drift alert and observable business KPI drop.

## Computational considerations

- Histogram-based metrics (PSI, KL, JS) run in $O(n + B)$ time and $O(B)$ memory per feature once quantile edges are fixed—ideal for streaming dashboards across thousands of features.
- Exact `ks_2samp` and `wasserstein_distance` require sorting samples in $O(n \log n)$ time; bound window size via reservoir sampling (e.g., 5,000–20,000 samples per slice) to keep monitoring jobs fast and memory-bounded.

## References

- [Evidently AI Documentation](https://docs.evidentlyai.com/)
- [SciPy Statistical Functions Reference (scipy.stats)](https://docs.scipy.org/doc/scipy/reference/stats.html)
- [Google Cloud MLOps Architecture: Continuous delivery and automation pipelines in machine learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

## Related entries

- `mlops-lifecycle-governance`
- `mlops-production-reliability`
- `llmops-observability-routing`
- `stats-hypothesis-tests`
- `math-information-theory`
- `se-debugging-ml-data-pipelines`
