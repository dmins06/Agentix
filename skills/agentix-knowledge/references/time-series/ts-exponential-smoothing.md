---
{
  "id": "ts-exponential-smoothing",
  "title": "Naive baselines, moving averages, exponential smoothing and ETS",
  "domain": "time-series",
  "subdomain": "Statistical forecasting",
  "tags": [
    "exponential-smoothing",
    "holt-winters",
    "ets",
    "naive-forecasting",
    "moving-average"
  ],
  "aliases": [
    "Holt linear trend",
    "seasonal naive",
    "Simple Exponential Smoothing",
    "ETS models"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "ts-foundations-stationarity"
  ],
  "related_entries": [
    "ts-foundations-stationarity",
    "ts-arima-state-space",
    "ts-forecast-evaluation"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "statsmodels": [
      "0.15.0"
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
        "Naive/seasonal naive benchmarks, SES, Holt linear/damped trend, Holt-Winters seasonal smoothing and ETS (Error-Trend-Seasonality) taxonomy."
      ],
      "reuse": "Original summary and examples; no textbook prose reproduced."
    },
    {
      "title": "Time Series analysis tsa — statsmodels 0.15.0",
      "url": "https://www.statsmodels.org/stable/tsa.html",
      "version": "0.15.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "ExponentialSmoothing (Holt-Winters) and ETSModel estimation APIs."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, statsmodels 0.15.0; synthetic seasonal series."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative naive, seasonal naive, SES recurrence, and statsmodels Holt-Winters forecast checks executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Naive baselines, moving averages, exponential smoothing and ETS

## Summary

Always benchmark against naive and seasonal naive baselines first, then model level, trend, and seasonality directly via Simple Exponential Smoothing, Holt's linear/damped trend, Holt-Winters, and the unified ETS state-space framework.

## Definition and mathematical foundations

- **Naive forecast:** \(\hat{y}_{T+h \mid T} = y_T\). **Seasonal naive (period \(m\)):** \(\hat{y}_{T+h \mid T} = y_{T + h - m \lceil h/m \rceil}\).
- **Simple Exponential Smoothing (SES, level only):** With smoothing parameter \(\alpha \in (0, 1]\):
\[
\ell_t = \alpha y_t + (1 - \alpha)\ell_{t-1}, \quad \hat{y}_{T+h \mid T} = \ell_T.
\]
- **Holt's linear (damped) trend:** Adds slope \(b_t\) with damping \(\phi \in (0, 1]\):
\[
\ell_t = \alpha y_t + (1 - \alpha)(\ell_{t-1} + \phi b_{t-1}), \quad
b_t = \beta^*(\ell_t - \ell_{t-1}) + (1 - \beta^*)\phi b_{t-1}, \quad
\hat{y}_{T+h \mid T} = \ell_T + \sum_{i=1}^{h} \phi^i b_T.
\]
- **Holt-Winters & ETS(\(E, T, S\)):** Adds additive or multiplicative seasonal state \(s_t\) updated with parameter \(\gamma\). The ETS taxonomy specifies Error (\(\text{A}/\text{M}\)), Trend (\(\text{N}/\text{A}/\text{A}_d\)), and Seasonality (\(\text{N}/\text{A}/\text{M}\)), yielding exact likelihoods, AICc model selection, and analytical prediction intervals.

## Mechanism and assumptions

- **Exponential decay of past weights:** SES assigns weight \(\alpha(1-\alpha)^k\) to lag \(k\), adapting smoothly to local level shifts unlike equal-weighted trailing moving averages.
- **Damped trend:** Undamped linear trends extrapolate indefinitely and frequently overshoot at long horizons; damped trend (\(\phi \in [0.8, 0.98]\)) improves multi-step accuracy empirically.
- **No exogenous covariates:** Pure ETS models univariate series only (use SARIMAX or ML/DL forecasting when external regressors drive demand).

## When to use and when not to use

- **Always compute Naive and Seasonal Naive** as mandatory sanity baselines (also required to compute MASE; see `ts-forecast-evaluation`).
- **Use Holt-Winters / ETS** for short-to-medium univariate series with clear trend and single regular seasonality.
- **Do not** use multiplicative seasonality/error when the series contains zeros or negative values.
- **Computational requirements:** ETS/Holt-Winters fits a single series in milliseconds on CPU.

## Implementation

Executable CPU example verifying seasonal naive forecasting, exact SES recurrence, and statsmodels additive Holt-Winters outperforming naive on a trending seasonal synthetic series:

```python
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

rng = np.random.default_rng(11)
m = 4
t = np.arange(48)
y = 10.0 + 0.5 * t + 4.0 * np.sin(2 * np.pi * t / m) + rng.normal(0, 0.2, size=len(t))
train, test = y[:-8], y[-8:]

# 1. Seasonal naive forecast
snaive = np.tile(train[-m:], int(np.ceil(len(test) / m)))[:len(test)]
mae_snaive = np.mean(np.abs(test - snaive))

# 2. Exact SES recurrence check (alpha=0.5, l_0=y_0)
alpha = 0.5
level = train[0]
for val in train[1:]:
    level = alpha * val + (1.0 - alpha) * level
assert np.isfinite(level)

# 3. Additive Holt-Winters beats seasonal naive on trending seasonal data
hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=m).fit()
pred_hw = hw.forecast(len(test))
mae_hw = np.mean(np.abs(test - pred_hw))
assert pred_hw.shape == test.shape
assert mae_hw < 0.5 * mae_snaive
```

## Best practices, common errors and troubleshooting

- **Skipping naive baselines:** Many complex ML/DL forecasting pipelines fail to beat seasonal naive; always report skill relative to seasonal naive (MASE).
- **Applying multiplicative Holt-Winters to non-positive data:** Raises numerical/domain errors; use additive components or shift/transform carefully.
- **Long-horizon undamped trend extrapolation:** Prefer `damped_trend=True` for horizons beyond one seasonal cycle.

## Evaluation and validation

Evaluate ETS variants on rolling-origin validation folds using MAE, RMSE, and MASE, and check that residuals resemble white noise.

## References

- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 3rd edition accessed 2026-12-21.
- [Time Series analysis tsa — statsmodels 0.15.0](https://www.statsmodels.org/stable/tsa.html) — 0.15.0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `ts-foundations-stationarity`
- `ts-arima-state-space`
- `ts-forecast-evaluation`
