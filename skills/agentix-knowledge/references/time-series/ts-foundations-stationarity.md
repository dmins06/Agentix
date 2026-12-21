---
{
  "id": "ts-foundations-stationarity",
  "title": "Time series foundations: decomposition, stationarity, differencing, ACF and PACF",
  "domain": "time-series",
  "subdomain": "Time series foundations",
  "tags": [
    "time-series",
    "stationarity",
    "differencing",
    "acf",
    "pacf",
    "seasonality"
  ],
  "aliases": [
    "explain stationarity and differencing",
    "ACF and PACF",
    "trend seasonality decomposition",
    "resampling missing timestamps"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "stats-probability",
    "stats-descriptive"
  ],
  "related_entries": [
    "stats-probability",
    "ts-exponential-smoothing",
    "ts-arima-state-space",
    "ts-temporal-validation"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "pandas": [
      "3.0.3"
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
        "Trend/seasonal/cyclic decomposition, weak stationarity, differencing, autocovariance, ACF and PACF."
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
        "ADF stationarity test (adfuller), acf, pacf and seasonal_decompose APIs."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "Time series / date functionality — pandas 3.1.2 documentation",
      "url": "https://pandas.pydata.org/docs/user_guide/timeseries.html",
      "version": "3.1.2 documentation (executed on pandas 3.0.3)",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "DatetimeIndex resampling, missing timestamp reindexing and timezone-aware UTC normalization."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, pandas 3.0.3, statsmodels 0.15.0; synthetic local time series."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative UTC resampling, additive decomposition, ADF stationarity before/after differencing, and ACF/PACF checks executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Time series foundations: decomposition, stationarity, differencing, ACF and PACF

## Summary

Inspect time-indexed data for frequency regularity, missing timestamps, and time-zone consistency; separate trend, seasonality, cycles, and noise; verify weak stationarity with ADF/KPSS and differencing; and use ACF/PACF to diagnose temporal dependence.

## Definition and mathematical foundations

A time series \(\{y_t\}_{t=1}^{T}\) is **weakly (covariance) stationary** if:
1. Constant mean: \(\mathbb{E}[y_t] = \mu\).
2. Constant finite variance: \(\operatorname{Var}(y_t) = \sigma^2 < \infty\).
3. Autocovariance depends only on lag \(k\): \(\gamma(k) = \operatorname{Cov}(y_t, y_{t+k})\).

- **Autocorrelation Function (ACF):** \(\rho(k) = \gamma(k) / \gamma(0) \in [-1, 1]\).
- **Partial Autocorrelation Function (PACF):** \(\phi_{kk}\), the correlation between \(y_t\) and \(y_{t-k}\) after removing linear dependence on intermediate lags \(y_{t-1}, \dots, y_{t-k+1}\).
- **Differencing:** First difference \(\nabla y_t = y_t - y_{t-1}\) removes linear trend / unit roots; seasonal difference \(\nabla_m y_t = y_t - y_{t-m}\) removes fixed period-\(m\) seasonality.
- **Decomposition:** Additive \(y_t = T_t + S_t + R_t\) (constant seasonal amplitude) vs multiplicative \(y_t = T_t \cdot S_t \cdot R_t\) (amplitude grows with level; additive after \(\log y_t\)).

## Mechanism and assumptions

- **Seasonality vs cycles:** Seasonality has a fixed, known calendar period \(m\) (daily, weekly, annual); cycles have variable, non-fixed duration (e.g., business cycles).
- **Irregular timestamps & time zones:** Store timestamps in UTC internally to avoid Daylight Saving Time (DST) duplicate/missing hours; explicitly reindex to a regular grid (`asfreq`/`resample`) before computing lags or fitting fixed-step models so missing timestamps do not silently shift lag horizons.
- **ADF vs KPSS:** ADF tests \(H_0\): unit root (non-stationary); KPSS tests \(H_0\): stationary. Using both helps separate trend-stationary from difference-stationary series.

## When to use and when not to use

- **Use** differencing and variance-stabilizing transforms (log/Box-Cox) before fitting ARMA/ARIMA/VAR models.
- **Avoid** over-differencing (\(d > 2\)), which injects artificial negative autocorrelation (\(\rho(1) \approx -0.5\)) and inflates forecast variance.
- **Computational requirements:** ACF/PACF, decomposition, and ADF tests run in milliseconds on CPU for typical series lengths (\(T \le 10^5\)).

## Implementation

Executable CPU example verifying timezone-aware resampling, additive trend+seasonality decomposition, ADF stationarity before vs after first differencing of a random walk, and AR(1) ACF/PACF signatures:

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

rng = np.random.default_rng(7)
# 1. Timezone-aware UTC index with missing timestamp explicitly exposed via asfreq
idx = pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC").delete(2)
s = pd.Series([1.0, 2.0, 4.0, 5.0, 6.0], index=idx).asfreq("h")
assert s.isna().sum() == 1 and s.index.tz is not None

# 2. Additive decomposition recovers seasonal period=12
t = np.arange(120)
trend_true = 0.2 * t
season_true = 3.0 * np.sin(2 * np.pi * t / 12.0)
y = trend_true + season_true + rng.normal(0, 0.1, size=len(t))
decomp = seasonal_decompose(y, model="additive", period=12)
assert np.corrcoef(decomp.seasonal, season_true)[0, 1] > 0.99

# 3. Random walk is non-stationary (high ADF p-value); first difference is stationary
rw = np.cumsum(rng.normal(0, 1, size=300))
p_rw = adfuller(rw)[1]
p_diff = adfuller(np.diff(rw))[1]
assert p_rw > 0.05 and p_diff < 0.01

# 4. AR(1) with phi=0.8: ACF decays geometrically (~0.8^k), PACF cuts off after lag 1
ar1 = np.zeros(500)
for i in range(1, 500):
    ar1[i] = 0.8 * ar1[i - 1] + rng.normal(0, 1)
a = acf(ar1, nlags=3)
p = pacf(ar1, nlags=3)
assert abs(a[1] - 0.8) < 0.1 and abs(a[2] - 0.64) < 0.15
assert abs(p[1] - 0.8) < 0.1 and abs(p[2]) < 0.15
```

## Best practices, common errors and troubleshooting

- **Implicit missing timestamps:** Computing `y.shift(1)` on a series with dropped hours mixes 1-hour and 5-hour lags; always call `.asfreq(...)` first and handle missing gaps explicitly.
- **Forward-filling across large outages without flags:** Injects artificial zero-variance plateaus that bias autocorrelation upward.
- **Using `seasonal_decompose` centered moving average as a feature for forecasting:** Centered windows peek into future values and cause severe temporal leakage (see `ts-temporal-validation`).

## Evaluation and validation

Check timestamp monotonicity, duplicate/missing timestamp counts, ACF/PACF confidence bands, and both ADF and KPSS diagnostics on the training split only.

## References

- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 3rd edition accessed 2026-12-21.
- [Time Series analysis tsa — statsmodels 0.15.0](https://www.statsmodels.org/stable/tsa.html) — 0.15.0 documentation; accessed 2026-12-21.
- [Time series / date functionality — pandas 3.1.2 documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html) — 3.1.2 documentation; accessed 2026-12-21.

## Related knowledge entries

- `stats-probability`
- `ts-exponential-smoothing`
- `ts-arima-state-space`
- `ts-temporal-validation`
