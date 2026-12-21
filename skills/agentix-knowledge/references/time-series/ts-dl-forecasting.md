---
{
  "id": "ts-dl-forecasting",
  "title": "Deep learning for time series: LSTM, TCN, N-BEATS, TFT and patch models",
  "domain": "time-series",
  "subdomain": "Deep learning for time series",
  "tags": [
    "lstm-ts",
    "tcn",
    "n-beats",
    "temporal-fusion-transformer",
    "transformer-ts",
    "patch-time-series"
  ],
  "aliases": [
    "LSTM vs ARIMA",
    "Temporal Convolutional Network",
    "Time series foundation models",
    "Transformer time series"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "dl-recurrent-networks",
    "dl-transformer",
    "ts-ml-forecasting"
  ],
  "related_entries": [
    "dl-recurrent-networks",
    "dl-transformer",
    "ts-arima-state-space",
    "ts-advanced-probabilistic"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting",
      "url": "https://arxiv.org/abs/1905.10437",
      "version": "arXiv:1905.10437 (ICLR 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Pure MLP backward/forward residual basis expansion blocks decomposing forecasts into trend and seasonality without recurrence."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting",
      "url": "https://arxiv.org/abs/1912.09363",
      "version": "arXiv:1912.09363 (IJF 2021)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Multi-horizon quantile forecasting combining static metadata encoders, variable selection networks, LSTM local processing and interpretable multi-head attention."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; lightweight synthetic LSTM multi-horizon model."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative lightweight PyTorch LSTM multi-horizon forecaster executed on CPU and CUDA; TCN, N-BEATS, TFT, patch models and TS foundation models described architecturally (not benchmarked end-to-end).",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Deep learning for time series: LSTM, TCN, N-BEATS, TFT and patch models

## Summary

Use deep sequence models (LSTM/GRU, causal dilated TCNs, N-BEATS, Temporal Fusion Transformers, and patch-based Transformers) when forecasting large panels of complex, nonlinear, or multi-horizon time series, while benchmarking strictly against seasonal naive, ARIMA/ETS, and gradient boosting.

## Definition and mathematical foundations

Given a lookback window \(X_{t-L+1:t} \in \mathbb{R}^{L \times d}\) and optional known-future covariates \(Z_{t+1:t+H}\), a neural forecaster predicts multi-horizon targets \(\hat{Y}_{t+1:t+H} \in \mathbb{R}^{H \times q}\) (point forecasts for \(q=1\), or \(q\) quantiles trained with pinball loss; see `ts-advanced-probabilistic`).

Key architectural families (clearly distinguishing the tested LSTM fixture below from conceptual descriptions of larger architectures):
- **RNN / LSTM / GRU & Seq2Seq:** Processes lookback steps sequentially into hidden state \(h_t\), decoded directly into horizon \(H\) or autoregressively with attention.
- **Temporal Convolutional Network (TCN):** Stacks **causal** dilated 1D convolutions (padding strictly on the left so output at \(t\) never sees \(>t\)) with exponential dilation \(d = 1, 2, 4, \dots\) and residual skips for parallelizable long receptive fields.
- **N-BEATS:** Pure fully connected stacks with double residual backcast/forecast links and optional polynomial/Fourier basis functions for interpretable trend+seasonality decomposition.
- **Temporal Fusion Transformer (TFT):** Combines static covariate encoders, Gated Residual Networks for variable selection, local LSTM encoder-decoder, and interpretable multi-head self-attention for multi-horizon quantile forecasts.
- **Patch-based & TS Foundation Models (e.g., PatchTST, Chronos/TimesFM concepts):** Group consecutive time steps into local patches (reducing Transformer token length from \(L\) to \(L/P\) and preserving local temporal semantics) or pretrain large cross-domain forecasters for zero-shot forecasting.

## Mechanism and assumptions

- **Global cross-learning:** Deep forecasting models require thousands of series or long high-frequency histories to amortize parameter capacity; on a single short series (\(T < 500\)), ARIMA/ETS or simple linear baselines frequently outperform complex Transformers.
- **Channel independence vs cross-variate mixing:** Channel-independent patch models often generalize better than naive multivariate point-wise attention when covariates are noisy.
- **Per-window normalization (RevIN):** Normalizing each lookback window by its own mean/std and denormalizing predictions mitigates non-stationary distribution shift across time.

## When to use and when not to use

- **Use LSTM / TCN / N-BEATS / TFT** when forecasting large panels of related series with complex multi-horizon or probabilistic requirements.
- **Do not** deploy heavy Transformer forecasters on a single small univariate series without first checking whether seasonal naive, ARIMA, or HistGradientBoosting matches or beats them.
- **Computational requirements:** Small LSTM/TCN forecasters fit easily on CPU or 4GB GPU; keep lookback \(L\) and batch size moderate and use patching if using self-attention over long histories (\(L > 512\)).

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) of a lightweight multi-horizon LSTM forecaster verifying exact output horizon shape `(B, H)` and finite training-step loss decrease on synthetic sinusoidal windows (architectural smoke test, not a benchmark of TFT/N-BEATS):

```python
import os
import numpy as np
import torch
from torch import nn

torch.manual_seed(43)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class MiniLSTMForecaster(nn.Module):
    def __init__(self, in_dim=1, hidden=16, horizon=4):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])  # forecast H steps from final causal state

# Synthetic sliding windows (L=12 -> H=4)
t = np.arange(60, dtype=np.float32)
series = np.sin(2 * np.pi * t / 12.0)
L, H = 12, 4
X = np.stack([series[i:i + L] for i in range(len(series) - L - H)])[..., None]
Y = np.stack([series[i + L:i + L + H] for i in range(len(series) - L - H)])

xt = torch.tensor(X, device=device)
yt = torch.tensor(Y, device=device)
model = MiniLSTMForecaster(1, 16, H).to(device)
opt = torch.optim.Adam(model.parameters(), lr=2e-2)
loss_fn = nn.MSELoss()

with torch.no_grad():
    init_loss = float(loss_fn(model(xt), yt).item())
for _ in range(30):
    opt.zero_grad()
    loss = loss_fn(model(xt), yt)
    loss.backward()
    opt.step()
with torch.inference_mode():
    pred = model(xt)
    final_loss = float(loss_fn(pred, yt).item())
assert pred.shape == (len(X), H) and torch.isfinite(pred).all()
assert final_loss < init_loss
```

## Best practices, common errors and troubleshooting

- **Symmetric padding in 1D convolutions (TCN):** Standard `padding="same"` looks ahead into future time steps; TCNs must pad strictly on the left (`F.pad(x, (left_pad, 0))`).
- **Global scaling across train+test:** Leaks future trend/scale; fit scalers on training history only or use strictly causal per-window normalization.
- **Confusing architectural smoke tests with real forecasting superiority:** Always benchmark neural forecasters on rolling-origin validation against seasonal naive and ARIMA/ETS.

## Evaluation and validation

Evaluate multi-horizon deep forecasters with rolling-origin backtesting across all horizons \(1 \dots H\), reporting MAE, RMSE, MASE, and pinball loss / interval coverage for probabilistic models.

## References

- [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437) — arXiv:1905.10437 (ICLR 2020); accessed 2026-12-21.
- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) — arXiv:1912.09363 (IJF 2021); accessed 2026-12-21.

## Related knowledge entries

- `dl-recurrent-networks`
- `dl-transformer`
- `ts-arima-state-space`
- `ts-advanced-probabilistic`
