---
{
  "id": "anomaly-detection-advanced",
  "title": "Anomaly detection: Isolation Forest, LOF, Mahalanobis distance, and rare-event evaluation",
  "domain": "anomaly-detection",
  "subdomain": "Outlier and novelty detection",
  "tags": [
    "anomaly-detection",
    "isolation-forest",
    "local-outlier-factor",
    "mahalanobis-distance",
    "alert-fatigue"
  ],
  "aliases": [
    "contextual and collective anomalies",
    "precision-recall under rarity",
    "scikit-learn IsolationForest LOF"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-anomaly-detection",
    "ml-imbalance-calibration",
    "stats-probability"
  ],
  "related_entries": [
    "ml-anomaly-detection",
    "ml-imbalance-calibration",
    "ml-clustering",
    "mlops-drift-monitoring"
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
      "title": "IsolationForest — scikit-learn documentation",
      "url": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents tree-based random partitioning anomaly scores, contamination thresholding, and decision_function conventions."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "LocalOutlierFactor — scikit-learn documentation",
      "url": "https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents local density deviation via k-nearest neighbors and the novelty=True setting required for scoring unseen test observations."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1 and scikit-learn 1.9.0; synthetic rare-anomaly benchmark fixture."
  ],
  "verification_notes": "Both scikit-learn API references verified HTTP 200 on 2026-12-22. IsolationForest, LocalOutlierFactor (novelty=True), and regularized Mahalanobis distance evaluated via Average Precision and Precision@K on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Anomaly detection: Isolation Forest, LOF, Mahalanobis distance, and rare-event evaluation

## Summary

Anomaly detection identifies rare point, contextual, or collective deviations across unsupervised and semi-supervised regimes using Isolation Forest, Local Outlier Factor, and Mahalanobis distance, evaluated strictly with precision-recall metrics and alert-budget constraints to prevent alert fatigue.

## Definition

Anomalies fall into three operational categories:
- **Point anomalies**: individual instances far from the bulk distribution (e.g., an isolated $50{,}000 card charge).
- **Contextual anomalies**: values normal globally but abnormal given context such as time, season, or location (e.g., high heating load in July).
- **Collective anomalies**: a sequence or group of individually plausible events whose joint pattern is anomalous (e.g., coordinated low-rate port scanning or a sustained flatline sensor freeze).

In **unsupervised** mode, training data contains mostly normal points plus an unknown small fraction of anomalies. In **semi-supervised (novelty)** mode, training uses verified normal-only observations and scores incoming points for deviation.

## Mathematical foundations

- **Mahalanobis distance**: Accounting for feature scale and linear correlation via mean $\mu$ and covariance $\Sigma$ (regularized as $\Sigma + \epsilon I$ when ill-conditioned):

  $$D_M(x) = \sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)}$$

  For multivariate Gaussian data in $p$ dimensions, $D_M(x)^2 \sim \chi^2_p$.

- **Isolation Forest**: Recursively partitions samples by randomly choosing a feature and split threshold. Anomalies are sparse and distinct, so they require far fewer splits to isolate. Given average path length $E[h(x)]$ across trees and harmonic-number normalization $c(\psi)$ for subsample size $\psi$:

  $$s(x, \psi) = 2^{-E[h(x)] / c(\psi)} \in (0, 1]$$

  Values near $1$ indicate anomalies; scikit-learn negates/shifts scores in `decision_function` so lower/negative values are more anomalous.

- **Local Outlier Factor (LOF)**: Compares a point's **local reachability density** $\operatorname{lrd}_k(x)$ against the average local reachability density of its $k$ nearest neighbors:

  $$\operatorname{LOF}_k(x) = \frac{1}{k}\sum_{o \in \mathcal{N}_k(x)} \frac{\operatorname{lrd}_k(o)}{\operatorname{lrd}_k(x)}$$

  Scores near $1$ reflect uniform local density; scores $\gg 1$ signal local density drops, catching outliers next to tight clusters even when global density varies across clusters.

## Mechanism

Global covariance estimators (`Mahalanobis`) excel when normal behavior is unimodal and roughly elliptical, capturing correlated violations where each individual coordinate looks benign. **Isolation Forest** scales linearly in sample size via subsampling ($\psi = 256$ default) and handles nonlinear axis-aligned regions and high dimensions better than distance metrics. **LOF** excels when normal data forms multiple clusters of differing densities, though setting `novelty=True` is mandatory in scikit-learn to call `score_samples` on unseen test data without refitting.

## When to use

- Fraud, intrusion detection, predictive maintenance, manufacturing defect screening, and telemetry observability where anomalies are scarce ($< 1\%$) and constantly evolving.
- Screening unlabeled batches to prioritize human analyst review queues under a fixed daily investigation capacity (`Precision@K`).

## When not to use

- Abundant, accurately labeled examples of **known** anomaly classes exist (prefer calibrated supervised classifiers, using unsupervised scores only as auxiliary features).
- Unscaled features are fed into distance-based LOF (dominant-unit columns drown out informative low-magnitude signals).
- Setting arbitrary contamination rates blindly without checking the operational false-positive budget (**alert fatigue**).

## Implementation

The CPU fixture injects rare anomalies (2.5% prevalence) into a correlated two-cluster normal distribution, fits `IsolationForest`, `LocalOutlierFactor(novelty=True)`, and regularized Mahalanobis distance strictly on normal training data, and evaluates them with Average Precision (PR-AUC) and `Precision@K` matching the anomaly budget.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def mahalanobis_scores(x_train: np.ndarray, x_test: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = x_train.mean(axis=0)
    cov = np.cov(x_train, rowvar=False) + eps * np.eye(x_train.shape[1])
    inv_cov = np.linalg.inv(cov)
    diff = x_test - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    top_idx = np.argsort(-scores)[:k]
    return float(np.mean(y_true[top_idx]))


rng = np.random.default_rng(42)
# Normal data: correlated Gaussian cluster
cov_mat = np.array([[1.0, 0.85], [0.85, 1.0]])
x_train = rng.multivariate_normal([0.0, 0.0], cov_mat, size=600)

# Test set: 390 normal + 10 off-diagonal correlation-breaking anomalies (2.5% prevalence)
x_norm_te = rng.multivariate_normal([0.0, 0.0], cov_mat, size=390)
signs = rng.choice([-1.0, 1.0], size=10)
a_x = signs * rng.uniform(1.6, 2.6, size=10)
a_y = -a_x + rng.normal(scale=0.15, size=10)
x_anom_te = np.column_stack([a_x, a_y])
x_test = np.vstack([x_norm_te, x_anom_te])
y_test = np.array([0] * 390 + [1] * 10)

scaler = StandardScaler().fit(x_train)
x_tr_s = scaler.transform(x_train)
x_te_s = scaler.transform(x_test)

# Negate scikit-learn scores so HIGHER = more anomalous
iforest = IsolationForest(n_estimators=150, random_state=42).fit(x_tr_s)
s_if = -iforest.decision_function(x_te_s)

lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(x_tr_s)
s_lof = -lof.decision_function(x_te_s)

s_mahal = mahalanobis_scores(x_tr_s, x_te_s)

ap_if = average_precision_score(y_test, s_if)
ap_lof = average_precision_score(y_test, s_lof)
ap_m = average_precision_score(y_test, s_mahal)
p10_m = precision_at_k(y_test, s_mahal, k=10)

assert ap_m > 0.9 and ap_lof > 0.8 and ap_m > ap_if
assert p10_m >= 0.8

print(
    f"prev={y_test.mean():.3f}, AP(IF)={ap_if:.3f}, AP(LOF)={ap_lof:.3f}, "
    f"AP(Mahal)={ap_m:.3f}, P@10(Mahal)={p10_m:.2f}"
)
```

## Best practices

- Select alert thresholds directly from operational review capacity (e.g., max $K$ alerts/day or target false-positive rate per 1,000 events) to minimize **alert fatigue**.
- Always fit scalers, covariance matrices, and `LOF(novelty=True)` exclusively on training folds.
- Pair global/local anomaly scores with top contributing feature diagnostics or residual breakdowns so on-call engineers can triage alerts quickly.
- Aggregate noisy point alerts into time-windowed incidents or deduplicate repeating alerts by entity ID.

## Common mistakes

- **Using ROC-AUC or accuracy at extreme rarity**: At 0.1% anomaly prevalence, predicting "all normal" gives 99.9% accuracy, and a false-positive rate of 1% yields a 10:1 false-to-true alert ratio (severe alert fatigue).
- **Calling `LocalOutlierFactor(novelty=False)` on mixed test data**: Fails to evaluate a frozen model and leaks test-set density into thresholds.
- **Masking effects in naive covariance**: Using sample mean/covariance on heavily contaminated data lets extreme outliers inflate $\Sigma$, shrinking their own Mahalanobis distance (use Minimum Covariance Determinant / robust estimation when training data is dirty).
- **Confusing data drift with anomalies**: Seasonal shifts raise alarm rates globally; update rolling baselines or condition on context features.

## Evaluation and validation

- Report **PR-AUC (Average Precision)**, `Precision@K`, and **recall at fixed false-alert budget** alongside base prevalence (random baseline for PR-AUC equals prevalence).
- Include temporal evaluation splits so seasonal or collective anomalies do not leak across adjacent timestamps.
- Track analyst feedback (confirmed true positive vs benign false alert) continuously to measure true alert fatigue and drift.

## Computational considerations

- Isolation Forest trains in $O(t \psi \log \psi)$ and scores in $O(n t \log \psi)$, making it very fast for large streams.
- Exact LOF is $O(n^2)$ in high dimensions due to k-NN search; use approximate nearest neighbors or feature reduction above $10^5$ points.
- Mahalanobis scoring takes $O(np^2)$ once $\Sigma^{-1}$ (or Cholesky factor) is cached.

## References

- [IsolationForest — scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) — stable snapshot; accessed 2026-12-22.
- [LocalOutlierFactor — scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html) — stable snapshot; accessed 2026-12-22.

## Related entries

- `ml-anomaly-detection`
- `ml-imbalance-calibration`
- `ml-clustering`
- `mlops-drift-monitoring`
