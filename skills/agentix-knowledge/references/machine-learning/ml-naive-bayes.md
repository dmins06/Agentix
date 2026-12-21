---
{
  "id": "ml-naive-bayes",
  "title": "Naive Bayes and conditional independence",
  "domain": "machine-learning",
  "subdomain": "Naive Bayes",
  "tags": [
    "naive-bayes",
    "conditional-independence",
    "smoothing"
  ],
  "aliases": [
    "Naive Bayes",
    "MultinomialNB"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-probability",
    "math-stable-numerics"
  ],
  "related_entries": [
    "stats-probability",
    "math-stable-numerics"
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
      "title": "1.9. Naive Bayes — scikit-learn 1.9.1 documentation — Conditional independence; Gaussian, multinomial and Bernoulli variants",
      "url": "https://scikit-learn.org/1.9/modules/naive_bayes.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Bayes scoring, smoothed count estimates and probability limitations."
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

# Naive Bayes and conditional independence

## Summary

Build a fast generative classification baseline using a feature likelihood appropriate to the data and smoothed log probabilities.

## Problem, notation and mechanism

For class \(c\) and feature vector \(x\), conditional independence gives score \(\log P(c)+\sum_j\log P(x_j\mid c)\). Normalizing log scores with log-sum-exp gives posterior probabilities under the model. Independence is conditional on class, not unconditional independence of features.

For multinomial counts, let \(N_{cj}\) count feature j in class c, \(N_c\) sum those counts, V be vocabulary size and \(\alpha>0\) smoothing. Then \(\theta_{cj}=(N_{cj}+\alpha)/(N_c+\alpha V)\). GaussianNB instead models a per-class Gaussian feature density; BernoulliNB models binary occurrence including absence. These are different sampling assumptions, not interchangeable names.

## Implementation and decision guidance

Use count-based multinomial NB for a cheap text baseline, Gaussian NB for approximately continuous class-conditional features and Bernoulli NB for occurrence indicators. Fit any vocabulary only on training data. Compute in log space and evaluate calibration separately from classification accuracy. The example derives smoothed likelihoods and posterior normalization independently of the estimator.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from scipy.special import logsumexp
from sklearn.naive_bayes import MultinomialNB
x = np.array([[2.,0.], [1.,0.], [0.,2.], [0.,1.]])
y = np.array([0,0,1,1])
m = MultinomialNB(alpha=1.).fit(x,y)
np.testing.assert_allclose(np.exp(m.feature_log_prob_), [[.8,.2],[.2,.8]], atol=1e-12)
q = np.array([[2.,1.]])
log_joint = np.log([.5,.5]) + q @ np.log([[.8,.2],[.2,.8]]).T
expected = np.exp(log_joint-logsumexp(log_joint,axis=1,keepdims=True))
np.testing.assert_allclose(m.predict_proba(q),expected,atol=1e-12)
assert m.predict(q)[0] == 0
```

## Common mistakes, failure modes and limitations

Correlated features may double-count evidence and produce overconfident probabilities. Negative standardized features violate multinomial count semantics. Smoothing avoids zero likelihoods but cannot repair shift or an inappropriate event model. A good predicted class does not establish reliable probabilities.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.9. Naive Bayes — scikit-learn 1.9.1 documentation — Conditional independence; Gaussian, multinomial and Bernoulli variants](https://scikit-learn.org/1.9/modules/naive_bayes.html) — 1.9.1 documentation; accessed 2026-12-21.
