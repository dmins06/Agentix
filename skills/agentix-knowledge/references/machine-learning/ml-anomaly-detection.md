---
{
  "id": "ml-anomaly-detection",
  "title": "Anomaly detection and novelty scoring",
  "domain": "machine-learning",
  "subdomain": "Anomaly detection",
  "tags": [
    "anomaly-detection",
    "isolation-forest",
    "novelty"
  ],
  "aliases": [
    "anomaly detection",
    "Isolation Forest",
    "novelty detection"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-descriptive",
    "ml-feature-engineering"
  ],
  "related_entries": [
    "stats-descriptive",
    "ml-feature-engineering"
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
    ],
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "2.7. Novelty and Outlier Detection — scikit-learn 1.9.1 documentation — Novelty versus outlier detection; Isolation Forest; LOF warning",
      "url": "https://scikit-learn.org/1.9/modules/outlier_detection.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Score/threshold separation, isolation paths and novelty API boundaries."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU; synthetic or bundled local data; no dataset downloads."
  ],
  "verification_notes": "Listed source sections manually reviewed; authored CPU example assertions executed successfully. Representative behavior only; no human acceptance or universal correctness claim.",
  "promotion_approval": "User Phase 2.4 brief authorizes scoped reviewed entries; human acceptance remains pending."
}
---

# Anomaly detection and novelty scoring

## Summary

Distinguish contaminated training-data outliers from novel deployment observations, and calibrate an alert threshold separately from the anomaly score.

## Problem, notation and mechanism

Let \(s(x)\) be a normality score and \(\tau\) an operating threshold; an alert occurs when \(s(x)<\tau\). The sign convention is estimator-specific. sklearn IsolationForest isolates points through random feature splits: unusually short average paths suggest abnormalities. This ranking is not a calibrated probability of maliciousness or failure.

Outlier detection permits contamination in training data. Novelty detection fits an expected normal population and evaluates new observations. LocalOutlierFactor uses neighborhood density comparisons; its default fit_predict mode and novelty=True mode have different evaluation contracts.

## Implementation and decision guidance

Define normal training coverage, likely contamination and the cost of review. Fit preprocessing and detector only on training records; choose a threshold with labeled validation incidents if available, or a documented alert budget. Audit false alarms by subgroup and time. The fixture checks score ordering on an obvious distant point, output labels and repeated fitting under a fixed seed; no real-world detection-rate claim follows.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
rng=np.random.default_rng(5)
x=rng.normal(0,.15,size=(80,2))
args=dict(n_estimators=60,contamination=.05,random_state=6,n_jobs=1)
m=IsolationForest(**args).fit(x)
q=np.array([[0.,0.],[8.,8.]])
s=m.score_samples(q)
assert s[1] < s[0]
assert m.predict(q)[1] == -1
np.testing.assert_allclose(s,IsolationForest(**args).fit(x).score_samples(q),atol=1e-12)
```

## Common mistakes, failure modes and limitations

Anomalies can be dense, and rare valid populations may appear abnormal. Contamination is a threshold assumption, not an estimate of the true incident rate. Do not evaluate novelty-mode LOF on its training observations as though they were fresh. Shift can produce many alerts without any actual failures.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [2.7. Novelty and Outlier Detection — scikit-learn 1.9.1 documentation — Novelty versus outlier detection; Isolation Forest; LOF warning](https://scikit-learn.org/1.9/modules/outlier_detection.html) — 1.9.1 documentation; accessed 2026-12-21.
