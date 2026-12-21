---
{
  "id": "ts-advanced-probabilistic",
  "title": "Probabilistic time series, quantile loss, anomaly detection and concept drift",
  "domain": "time-series",
  "subdomain": "Advanced time series",
  "tags": [
    "probabilistic-ts",
    "quantile-loss",
    "prediction-intervals",
    "anomaly-detection",
    "change-point",
    "concept-drift"
  ],
  "aliases": [
    "pinball loss",
    "hierarchical time series",
    "intermittent demand",
    "streaming time series"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "ts-foundations-stationarity",
    "stats-descriptive",
    "ml-anomaly-detection"
  ],
  "related_entries": [
    "ts-forecast-evaluation",
    "ts-dl-forecasting",
    "ml-anomaly-detection",
    "stats-descriptive"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Forecasting: Principles and Practice (3rd ed.)",
      "url": "https://otexts.com/fpp3/",
      "version": "3rd edition accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "textbook",
      "claims": [
        "Distributional/quantile prediction intervals, hierarchical reconciliation coherence and intermittent demand considerations."
      ],
      "reuse": "Original summary only; no textbook prose reproduced."
    },
    {
      "title": "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting",
      "url": "https://arxiv.org/abs/1912.09363",
      "version": "arXiv:1912.09363 (IJF 2021)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Pinball (quantile) loss for multi-horizon prediction intervals."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic local time series with injected spikes and level shift."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative pinball loss asymmetry, empirical prediction-interval coverage, causal rolling-MAD spike anomaly detection, and CUSUM change-point shift detection executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Probabilistic time series, quantile loss, anomaly detection and concept drift

## Summary

Quantify forecast uncertainty with quantile/probabilistic prediction intervals trained via pinball loss, detect temporal anomalies and regime change points causally, and handle specialized regimes including hierarchical reconciliation, intermittent demand, time series classification, and streaming concept drift.

## Definition and mathematical foundations

- **Pinball (quantile) loss** for quantile level \(\tau \in (0, 1)\), target \(y\), and prediction \(\hat{q}_\tau\):
\[
L_\tau(y, \hat{q}_\tau) = \max\!\big(\tau(y - \hat{q}_\tau),\; (\tau - 1)(y - \hat{q}_\tau)\big).
\]
For \(\tau = 0.5\), \(L_{0.5}(y, \hat{q}) = \frac{1}{2}|y - \hat{q}|\) (proportional to MAE). For \(\tau = 0.9\), under-prediction costs \(9\times\) more than over-prediction.
- **Prediction interval coverage:** An \((1-\alpha)\) interval \([\hat{q}_{\alpha/2}, \hat{q}_{1-\alpha/2}]\) should cover approximately \((1-\alpha)\) of held-out future observations while remaining as narrow (sharp) as possible.
- **Change-point detection (CUSUM):** Accumulates deviations from baseline mean \(\mu_0\): \(S_t^+ = \max(0, S_{t-1}^+ + (y_t - \mu_0 - k))\) and flags a regime shift when \(S_t^+ > h\).
- **Hierarchical forecasting:** Enforces aggregation coherence \(y_{\text{total}} = \sum_i y_i\) across levels (bottom-up, top-down, or optimal MinT reconciliation).
- **Intermittent demand:** Series with many zeros (spare parts) break MAPE and Gaussian assumptions; Croston's method / SBA or zero-inflated / count distributions model demand size and inter-arrival interval separately.

## Mechanism and assumptions

- **Anomaly detection vs change-point detection:** Point/contextual anomalies are brief spikes or local deviations (detectable via causal rolling median/MAD or forecast residual z-scores); change points are persistent structural shifts in mean, variance, or seasonality.
- **Time series classification:** Classifies whole fixed/variable-length sequences (e.g., ECG beats, vibration signatures) using shapelets, ROCKET/random convolutional kernels, 1D-CNNs, or DTW nearest neighbors.
- **Streaming & concept drift:** When the underlying mapping \(P(y_t \mid X_t)\) shifts over time, rolling error/residual drift monitors (Page-Hinkley, ADWIN, CUSUM) trigger model retraining or sliding-window adaptation.

## When to use and when not to use

- **Use quantile / probabilistic forecasting** whenever downstream decisions are asymmetric (inventory safety stock, capacity planning, risk limits).
- **Use causal rolling-MAD** (robust median + MAD) instead of rolling mean/std for anomaly detection because a single extreme spike inflates std and masks itself.
- **Do not** ignore quantile crossing (\(\hat{q}_{0.1} > \hat{q}_{0.9}\)) when training independent quantile models; sort or enforce monotonicity structurally.
- **Computational requirements:** Rolling MAD, CUSUM, and quantile metrics run in \(O(T)\) streaming time with \(O(W)\) window memory on CPU.

## Implementation

Executable CPU example verifying pinball loss asymmetry, empirical interval coverage, causal rolling-MAD anomaly detection on a synthetic spike, and one-sided CUSUM detection of a persistent mean shift:

```python
import numpy as np

# 1. Pinball loss: tau=0.5 equals 0.5*MAE; tau=0.9 penalizes under-prediction 9x more
def pinball(y, q_hat, tau):
    err = y - q_hat
    return np.mean(np.maximum(tau * err, (tau - 1.0) * err))

y_val = np.array([10.0])
assert np.isclose(pinball(y_val, np.array([8.0]), 0.5), 1.0)
assert np.isclose(pinball(y_val, np.array([8.0]), 0.9), 9.0 * pinball(y_val, np.array([12.0]), 0.9))

# 2. Empirical coverage of a prediction interval
rng = np.random.default_rng(5)
obs = rng.normal(0.0, 1.0, size=2000)
lo, hi = -1.645, 1.645  # theoretical 90% normal interval
cov = np.mean((obs >= lo) & (obs <= hi))
assert abs(cov - 0.90) < 0.02

# 3. Causal rolling-MAD anomaly detection flags injected spike at t=40
series = rng.normal(10.0, 0.5, size=60)
series[40] = 25.0  # anomaly spike
win = 15
flags = []
for t in range(win, len(series)):
    past = series[t - win:t]  # strictly causal past window
    med = np.median(past)
    mad = np.median(np.abs(past - med)) * 1.4826 + 1e-6
    if abs(series[t] - med) / mad > 6.0:
        flags.append(t)
assert 40 in flags and len(flags) == 1

# 4. One-sided CUSUM detects persistent +3.0 mean shift starting at t=50
stream = np.concatenate([rng.normal(0.0, 0.5, 50), rng.normal(3.0, 0.5, 30)])
s_pos, alarm = 0.0, None
for t, val in enumerate(stream):
    s_pos = max(0.0, s_pos + (val - 0.0 - 0.5))
    if s_pos > 5.0 and alarm is None:
        alarm = t
assert alarm is not None and 50 <= alarm <= 55
```

## Best practices, common errors and troubleshooting

- **Using non-causal full-series mean/std for anomaly thresholds:** Leaks future anomalies into historical thresholds and fails in live streaming.
- **Evaluating probabilistic forecasts by point MAE alone:** Always score calibration (empirical coverage vs nominal \(1-\alpha\)) AND sharpness (interval width / pinball loss / CRPS).
- **Evaluating intermittent demand with MAPE:** Zero actuals cause division-by-zero (`inf`); use MAE, RMSE, or scaled/cumulative metrics.

## Evaluation and validation

Report nominal vs empirical coverage across rolling-origin folds, mean pinball loss across target quantiles (e.g., P10/P50/P90), and precision/recall with detection delay for anomaly/change-point detectors.

## References

- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 3rd edition accessed 2026-12-21.
- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) — arXiv:1912.09363 (IJF 2021); accessed 2026-12-21.

## Related knowledge entries

- `ts-forecast-evaluation`
- `ts-dl-forecasting`
- `ml-anomaly-detection`
- `stats-descriptive`
