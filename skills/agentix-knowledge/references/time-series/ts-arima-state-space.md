---
{
  "id": "ts-arima-state-space",
  "title": "ARIMA, SARIMAX, VAR, state-space Kalman filtering and Prophet",
  "domain": "time-series",
  "subdomain": "Statistical forecasting",
  "tags": [
    "arima",
    "sarima",
    "sarimax",
    "var",
    "kalman-filter",
    "state-space"
  ],
  "aliases": [
    "ARIMA vs LSTM",
    "AR MA ARMA",
    "Prophet concepts",
    "Box-Jenkins diagnostics"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ts-foundations-stationarity",
    "stats-estimation"
  ],
  "related_entries": [
    "ts-foundations-stationarity",
    "ts-dl-forecasting",
    "ts-forecast-evaluation",
    "cv-tracking-video-multimodal"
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
      "title": "Time Series Analysis by State Space Methods statespace — statsmodels 0.15.0",
      "url": "https://www.statsmodels.org/stable/statespace.html",
      "version": "0.15.0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "ARIMA/SARIMAX state-space estimation via Kalman filter, AIC/BIC selection and residual Ljung-Box diagnostics."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "Forecasting: Principles and Practice (3rd ed.)",
      "url": "https://otexts.com/fpp3/",
      "version": "3rd edition accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "textbook",
      "claims": [
        "AR(p), MA(q), ARMA, ARIMA(p,d,q), seasonal SARIMA, dynamic regression (SARIMAX) and VAR formulations."
      ],
      "reuse": "Original summary only; no textbook prose reproduced."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1, statsmodels 0.15.0; synthetic AR(1)/ARIMA(1,1,0) series."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative statsmodels ARIMA(1,1,0) estimation, forecast shape/accuracy check, and 1D Kalman filter update executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# ARIMA, SARIMAX, VAR, state-space Kalman filtering and Prophet

## Summary

Model linear autocorrelation dynamics with ARIMA/SARIMAX (for univariate/exogenous series), VAR (for coupled stationary multivariate series), linear-Gaussian state-space Kalman filters, or additive decomposable regression (Prophet) — choosing ARIMA over deep learning on small/short univariate series where statistical parsimony and analytical intervals excel.

## Definition and mathematical foundations

Using backshift operator \(B y_t = y_{t-1}\):
- **\(\operatorname{ARIMA}(p, d, q)\):** Combines \(p\) autoregressive (AR) lags, \(d\) differences, and \(q\) moving-average (MA) error lags:
\[
\big(1 - \sum_{i=1}^{p} \phi_i B^i\big)(1 - B)^d y_t = c + \big(1 + \sum_{j=1}^{q} \theta_j B^j\big)\varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, \sigma^2).
\]
- **\(\operatorname{SARIMAX}(p,d,q)(P,D,Q)_m\):** Adds seasonal polynomials at lag \(m\) and linear exogenous regressors \(X_t \beta\).
- **\(\operatorname{VAR}(p)\):** Models a stationary \(k\)-vector \(y_t = c + \sum_{i=1}^{p} A_i y_{t-i} + \varepsilon_t\) capturing bidirectional cross-series feedback.
- **Linear-Gaussian State-Space / Kalman Filter:** Latent state transition \(x_t = F x_{t-1} + w_t\) (\(w_t \sim \mathcal{N}(0, Q)\)) and observation \(y_t = H x_t + v_t\) (\(v_t \sim \mathcal{N}(0, R)\)); Kalman filtering recursively computes exact posterior state mean and covariance and evaluates exact Gaussian log-likelihood even with missing observations.
- **Prophet concepts:** Fits an additive GAM \(y(t) = g(t) + s(t) + h(t) + \varepsilon_t\) with piecewise-linear/logistic trend \(g(t)\), Fourier seasonality \(s(t)\), and holiday indicators \(h(t)\).

## Mechanism and assumptions

- **Order selection & diagnostics:** Select \(d, D\) via unit-root tests; inspect ACF/PACF and minimize AICc/BIC across candidate \((p, q)\) **on the same differencing order \(d\)** (never compare AIC across different \(d\) because likelihoods are defined on different transformed data!). Verify residuals pass Ljung-Box white-noise test (no remaining autocorrelation).
- **MA in forecasting vs moving average in optimization:** In ARIMA, **MA(\(q\))** denotes regression on past forecast *errors* \(\varepsilon_{t-1}, \dots, \varepsilon_{t-q}\), completely distinct from exponential moving averages of gradients in Adam/RMSProp (`math-gradient-optimizers`).
- **ARIMA vs LSTM:** Prefer ARIMA/ETS on single short/medium univariate series (\(T < 10^3\)) with linear autocorrelation and interpretability/interval needs; prefer ML/DL (`ts-ml-forecasting`, `ts-dl-forecasting`) on large panels of related series with complex nonlinearities and rich exogenous features.

## When to use and when not to use

- **Use ARIMA/SARIMAX** for single-series forecasting with moderate length, linear autocorrelation, and known future exogenous variables.
- **Use VAR** for small sets of jointly interacting stationary economic/sensor series.
- **Do not** feed future-unknown exogenous variables into SARIMAX at test time (requires forecasting \(X_{T+h}\) first or avoiding them).
- **Computational requirements:** State-space SARIMA estimation cost grows quickly with large seasonal period \(m\) (e.g., \(m = 365\) daily data); use Fourier seasonal regressors or Prophet/ML for long or multiple seasonalities.

## Implementation

Executable CPU example fitting `statsmodels` `ARIMA(1, 1, 0)` on a synthetic integrated AR(1) series (verifying recovered \(\hat{\phi}_1\) and residual white noise) plus a 1D Kalman filter predict-update cycle:

```python
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

# 1. Synthetic ARIMA(1, 1, 0) with true phi1 = 0.6
rng = np.random.default_rng(19)
n = 250
dy = np.zeros(n)
for t in range(1, n):
    dy[t] = 0.6 * dy[t - 1] + rng.normal(0, 1.0)
y = np.cumsum(dy)

fit = ARIMA(y[:-10], order=(1, 1, 0)).fit()
assert abs(fit.arparams[0] - 0.6) < 0.15
fc = fit.forecast(steps=10)
assert fc.shape == (10,) and np.isfinite(fc).all()
# Ljung-Box p-value on residuals > 0.05 indicates no obvious leftover autocorrelation
lb_p = float(acorr_ljungbox(fit.resid[2:], lags=[10], return_df=True)["lb_pvalue"].iloc[0])
assert lb_p > 0.05

# 2. Exact 1D Kalman filter predict + update step
x_hat, P = 0.0, 1.0
Q, R, z = 0.1, 0.5, 2.0
P_pred = P + Q
K = P_pred / (P_pred + R)  # Kalman gain
x_upd = x_hat + K * (z - x_hat)
P_upd = (1.0 - K) * P_pred
assert 0.0 < K < 1.0 and P_upd < P_pred and np.isclose(x_upd, K * z)
```

## Best practices, common errors and troubleshooting

- **Comparing AIC across different differencing orders \(d\):** Invalid because differencing changes the response variable and sample size; fix \(d\) first, then compare \((p, q)\) by AICc/BIC, or compare all models via out-of-sample rolling-origin error.
- **High-period SARIMA (`m=168` or `m=365`):** Causes massive state vectors and OOM/slowness; model high-period seasonality with Fourier terms in `exog`.
- **Ignoring exogenous variable leakage:** Any `exog` column used in SARIMAX must actually be known at forecast origin \(T\) for horizon \(T+h\).

## Evaluation and validation

Check residual Ljung-Box test, normality/heteroscedasticity of residuals, and rolling-origin out-of-sample MAE/RMSE/MASE against seasonal naive.

## References

- [Time Series Analysis by State Space Methods statespace — statsmodels 0.15.0](https://www.statsmodels.org/stable/statespace.html) — 0.15.0 documentation; accessed 2026-12-21.
- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 3rd edition accessed 2026-12-21.

## Related knowledge entries

- `ts-foundations-stationarity`
- `ts-dl-forecasting`
- `ts-forecast-evaluation`
- `cv-tracking-video-multimodal`
