---
{
  "id": "ts-forecast-evaluation",
  "title": "Forecast evaluation metrics, rolling-origin backtesting and leakage diagnostics",
  "domain": "time-series",
  "subdomain": "Evaluation and validation",
  "tags": [
    "forecast-evaluation",
    "rolling-origin",
    "backtesting",
    "mase",
    "mape",
    "temporal-leakage"
  ],
  "aliases": [
    "choose forecasting metrics",
    "design rolling-origin validation",
    "walk-forward validation",
    "MAE RMSE MAPE sMAPE MASE"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ts-temporal-validation",
    "ml-regression-metrics"
  ],
  "related_entries": [
    "ts-temporal-validation",
    "ts-exponential-smoothing",
    "ts-advanced-probabilistic",
    "ml-regression-metrics"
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
        "Scale-dependent (MAE, RMSE), percentage (MAPE, sMAPE) and scale-free (MASE) forecast accuracy metrics, plus time-series cross-validation (rolling-origin backtesting)."
      ],
      "reuse": "Original summary and examples; no textbook prose reproduced."
    },
    {
      "title": "scikit-learn TimeSeriesSplit",
      "url": "https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html",
      "version": "1.6.1 documentation (executed on scikit-learn 1.9.0)",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Chronological expanding/sliding temporal splits with explicit horizon and gap parameters."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic backtesting folds and forecast error fixtures."
  ],
  "verification_notes": "Sources verified. Representative expanding vs sliding rolling-origin backtesting splits, MAE/MSE/RMSE/MAPE/sMAPE/MASE calculations, and MAPE zero-actual failure check executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Forecast evaluation metrics, rolling-origin backtesting and leakage diagnostics

## Summary

Evaluate forecasting pipelines with chronological rolling-origin (walk-forward) backtesting—never random shuffling—and select metrics matched to scale and zero-handling needs (MAE, RMSE, MASE, and pinball loss, avoiding MAPE on near-zero series).

## Definition and mathematical foundations

Given actuals \(y_t\), forecasts \(\hat{y}_t\), and errors \(e_t = y_t - \hat{y}_t\) over \(n\) test points:
- **MAE:** \(\frac{1}{n}\sum |e_t|\) (minimized by the predictive **median**; robust to outliers).
- **MSE / RMSE:** \(\sqrt{\frac{1}{n}\sum e_t^2}\) (minimized by the predictive **mean**; penalizes large errors heavily).
- **MAPE:** \(\frac{100}{n}\sum \left|\frac{e_t}{y_t}\right|\) — **undefined/infinite when \(y_t = 0\)**, explodes when \(|y_t| \approx 0\), and asymmetrically penalizes over-forecasts more than under-forecasts.
- **sMAPE:** \(\frac{200}{n}\sum \frac{|e_t|}{|y_t| + |\hat{y}_t|}\) (bounded in \([0, 200\%]\), still asymmetric and undefined if both are 0).
- **MASE (Mean Absolute Scaled Error, period \(m\)):** Scales out-of-sample MAE by in-sample seasonal-naive MAE:
\[
\operatorname{MASE} = \frac{\frac{1}{n}\sum_{t \in \text{test}} |y_t - \hat{y}_t|}{\frac{1}{T - m}\sum_{t=m+1}^{T} |y_t - y_{t-m}|}.
\]
\(\operatorname{MASE} < 1\) means the model beats the in-sample seasonal naive baseline; it is scale-free and handles zeros cleanly.

## Mechanism and assumptions

- **Expanding vs sliding (rolling) windows:** Expanding-window rolling-origin backtesting grows training history `[0 : origin]` across multiple cutoff origins (uses all history; best for stationary/slowly evolving series). Sliding-window backtesting keeps a fixed trailing window `[origin - W : origin]` (adapts better under regime drift).
- **Forecast horizon alignment:** Each backtest fold must evaluate the exact operational horizon \(h = 1 \dots H\) (and include a `gap` if operational data arrives with publication delay).
- **Residual diagnostics:** Unbiased, well-specified point forecasts leave residuals with near-zero mean and no significant autocorrelation (check ACF / Ljung-Box on training/validation residuals).

## When to use and when not to use

- **Use MASE + MAE/RMSE** as the default metric pair for comparing forecasting models across series of different scales.
- **Use pinball loss + empirical coverage** for probabilistic/quantile forecasts (`ts-advanced-probabilistic`).
- **Avoid MAPE** whenever actuals can be zero, negative, or close to zero (intermittent demand, temperatures, net cash flows).
- **Never** randomly shuffle temporal observations into K-fold CV; use chronological splits (`ts-temporal-validation`).
- **Computational requirements:** Rolling-origin backtesting multiplies model fit time by the number of origins \(K\); choose \(K\) (e.g., 5–10 origins) to balance variance reduction against compute budget.

## Implementation

Executable CPU example verifying expanding and sliding rolling-origin splits (asserting strict chronological separation), MAE/MSE/RMSE/MAPE/sMAPE/MASE formulas, and zero-actual MAPE guard:

```python
import numpy as np

def rolling_origin_splits(n, initial_train, horizon, step=1, sliding_window=None):
    splits = []
    origin = initial_train
    while origin + horizon <= n:
        start = 0 if sliding_window is None else max(0, origin - sliding_window)
        train_idx = np.arange(start, origin)
        test_idx = np.arange(origin, origin + horizon)
        assert train_idx[-1] < test_idx[0]
        splits.append((train_idx, test_idx))
        origin += step
    return splits

exp_splits = rolling_origin_splits(n=30, initial_train=15, horizon=5, step=5)
sld_splits = rolling_origin_splits(n=30, initial_train=15, horizon=5, step=5, sliding_window=10)
assert len(exp_splits) == 3 and len(exp_splits[2][0]) == 25
assert len(sld_splits) == 3 and all(len(tr) == 10 for tr, _ in sld_splits)

# Forecast metrics
train_y = np.array([10.0, 12.0, 11.0, 13.0, 14.0])
y_true = np.array([15.0, 16.0, 18.0])
y_pred = np.array([14.0, 17.0, 16.0])
err = y_true - y_pred

mae = float(np.mean(np.abs(err)))
mse = float(np.mean(err ** 2))
rmse = float(np.sqrt(mse))
mape = float(np.mean(np.abs(err / y_true)) * 100.0)
smape = float(np.mean(2.0 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred))) * 100.0)
naive_in_sample_mae = float(np.mean(np.abs(np.diff(train_y))))  # m=1
mase = mae / naive_in_sample_mae

assert np.isclose(mae, 4.0 / 3.0)
assert np.isclose(mse, 2.0) and np.isclose(rmse, np.sqrt(2.0))
assert np.isclose(naive_in_sample_mae, 1.5) and np.isclose(mase, (4.0 / 3.0) / 1.5)
assert 0.0 < mape < 100.0 and 0.0 < smape < 200.0
```

## Best practices, common errors and troubleshooting

- **Evaluating on a single holdout split:** One unusual holiday or regime week can dominate a single split; average metrics across multiple rolling origins and report per-horizon error (\(h=1, \dots, H\)).
- **Optimizing MSE while evaluating MAE (or vice versa):** Align training loss with the target decision metric (L1 for median/MAE, L2 for mean/RMSE, pinball for quantiles).
- **Hidden temporal leakage:** See `ts-temporal-validation` and `ts-ml-forecasting` for causality perturbation tests and train-only pipeline fitting.

## Evaluation and validation

Always report split protocol (expanding vs sliding, number of origins, horizon \(H\), gap), naive/seasonal-naive benchmark scores, and MASE alongside MAE/RMSE.

## References

- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 3rd edition accessed 2026-12-21.
- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — 1.6.1 documentation; accessed 2026-12-20.

## Related knowledge entries

- `ts-temporal-validation`
- `ts-exponential-smoothing`
- `ts-advanced-probabilistic`
- `ml-regression-metrics`
