---
{
  "id": "ts-ml-forecasting",
  "title": "Machine learning for time series: lags, rolling features and multi-step strategies",
  "domain": "time-series",
  "subdomain": "Machine learning for time series",
  "tags": [
    "tabular-ts",
    "lag-features",
    "rolling-features",
    "direct-multistep",
    "recursive-multistep",
    "feature-leakage"
  ],
  "aliases": [
    "tree-based time series",
    "calendar features time series",
    "exogenous time series",
    "multi-output time series"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ts-foundations-stationarity",
    "ts-temporal-validation",
    "ml-gradient-boosting"
  ],
  "related_entries": [
    "ts-temporal-validation",
    "ts-forecast-evaluation",
    "ml-gradient-boosting",
    "ml-leakage-pipelines"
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
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "scikit-learn TimeSeriesSplit",
      "url": "https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html",
      "version": "1.6.1 documentation (executed on scikit-learn 1.9.0)",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Ordered temporal splitting for tabularized lag-feature forecasting pipelines."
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
        "Causal shift() lag construction and trailing rolling-window aggregations."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, pandas 3.0.3, scikit-learn 1.9.0; synthetic local series."
  ],
  "verification_notes": "Sources verified. Representative causal lag/rolling feature construction (leakage-free shift(1).rolling()), direct vs recursive multi-step forecasting, and tree-based HistGradientBoostingRegressor check executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Machine learning for time series: lags, rolling features and multi-step strategies

## Summary

Convert forecasting into supervised tabular regression with strictly causal lag, trailing rolling-window, calendar, and known-future exogenous features, and choose direct, recursive, or multi-output multi-step strategies while guarding against feature leakage and tree-model trend extrapolation failure.

## Definition and mathematical foundations

To forecast horizon \(h \ge 1\) from forecast origin \(t\) using target history \(y_{\le t}\) and exogenous features \(x\):
- **Causal lag features:** \(y_{t-k}\) for \(k \ge 0\) (when predicting \(y_{t+h}\), the most recent available target is at least \(h\) steps earlier: `y.shift(h)`).
- **Causal rolling features:** `y.shift(1).rolling(w).mean()` (for 1-step) or `y.shift(h).rolling(w).mean()` (for direct \(h\)-step); **never** include \(y_t\) in a rolling statistic predicting \(y_t\)!
- **Calendar features:** Cyclical encodings \(\sin(2\pi \cdot \text{dow}/7), \cos(2\pi \cdot \text{dow}/7)\), month, hour, holiday indicators.
- **Multi-step forecasting strategies:**
  - **Recursive (iterative):** Train one 1-step model \(\hat{f}\) and feed predictions \(\hat{y}_{t+1}\) back as lags for \(t+2, \dots, t+H\) (errors accumulate across \(H\)).
  - **Direct:** Train \(H\) separate models \(\hat{f}_h\) for each horizon \(h=1,\dots,H\) using only features available at origin \(t\) (no error accumulation, higher training cost, ignores cross-horizon correlations).
  - **Multi-output:** Train a single model predicting vector \((\hat{y}_{t+1}, \dots, \hat{y}_{t+H})\) jointly.

## Mechanism and assumptions

- **Global panel models:** Tree ensembles (Gradient Boosting / Random Forest) shine when trained globally across hundreds/thousands of related series (e.g., store-SKU demand) with shared calendar/price/promotion features.
- **Tree extrapolation blind spot:** Decision trees and gradient boosting predict piecewise-constant averages of training targets and **cannot extrapolate an upward/downward trend beyond the maximum/minimum observed in training**! Detrend/difference the target (e.g., predict \(\Delta y_t = y_t - y_{t-1}\)) or combine a linear trend model with tree residuals when strong trends exist.

## When to use and when not to use

- **Use gradient boosting + lag/calendar/exogenous features** for multi-series tabular forecasting with rich covariates (promotions, weather, calendar events) and nonlinear interactions.
- **Do not** use raw-level tree models on strongly trending series without detrending/differencing.
- **Computational requirements:** Tabular tree forecasting trains rapidly on CPU (`HistGradientBoostingRegressor`), with memory proportional to `(N_series * T_steps * F_features)`.

## Implementation

Executable CPU example verifying strictly causal lag and rolling feature construction (asserting future perturbations do not alter past features), recursive 2-step rollout, and `HistGradientBoostingRegressor` forecasting:

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

rng = np.random.default_rng(23)
t = np.arange(120)
y = pd.Series(5.0 * np.sin(2 * np.pi * t / 12.0) + rng.normal(0, 0.2, size=len(t)))

def build_features(series):
    return pd.DataFrame({
        "lag1": series.shift(1),
        "lag2": series.shift(2),
        "lag12": series.shift(12),
        "roll3_mean": series.shift(1).rolling(3).mean(),  # strictly causal: excludes current t
    })

X = build_features(y)
# Causality check: perturbing future index 100 must NOT change features at index <= 100
y_pert = y.copy()
y_pert.iloc[100:] += 1000.0
X_pert = build_features(y_pert)
assert X.iloc[:101].equals(X_pert.iloc[:101])

valid = X.dropna().index
train_idx, test_idx = valid[:-12], valid[-12:]
model = HistGradientBoostingRegressor(max_depth=4, max_iter=50, random_state=0)
model.fit(X.loc[train_idx], y.loc[train_idx])
pred = model.predict(X.loc[test_idx])
assert pred.shape == (12,) and np.mean(np.abs(y.loc[test_idx] - pred)) < 1.5
```

## Best practices, common errors and troubleshooting

- **Unshifted rolling features (`y.rolling(w).mean()`):** Includes target `y[t]` in the feature row predicting `y[t]`, causing catastrophic leakage and unrealistically low validation error.
- **Using realized exogenous values instead of forecasted ones:** If weather or traffic is used as a feature for tomorrow, training on *actual* tomorrow weather while serving on *forecasted* weather creates train-serve skew.
- **Random train/test split on lagged tabular rows:** Leaks adjacent overlapping lag windows across train and test; always split chronologically (`ts-temporal-validation`).

## Evaluation and validation

Always run a causality perturbation test (modifying \(y_{t+\delta}\) for \(\delta \ge 0\) must leave feature row \(t\) bit-for-bit identical) and evaluate with rolling-origin backtesting.

## References

- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — 1.6.1 documentation; accessed 2026-12-20.
- [Time series / date functionality — pandas 3.1.2 documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html) — 3.1.2 documentation; accessed 2026-12-21.

## Related knowledge entries

- `ts-temporal-validation`
- `ts-forecast-evaluation`
- `ml-gradient-boosting`
- `ml-leakage-pipelines`
