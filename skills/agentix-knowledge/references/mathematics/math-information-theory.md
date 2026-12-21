---
{
  "id": "math-information-theory",
  "title": "Entropy, cross-entropy, KL divergence and mutual information",
  "domain": "mathematics",
  "subdomain": "Information theory",
  "tags": [
    "entropy",
    "cross-entropy",
    "kl",
    "mutual-information"
  ],
  "aliases": [
    "KL divergence",
    "Shannon entropy",
    "cross entropy"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Discrete probabilities and logarithms"
  ],
  "related_entries": [
    "dl-pytorch-cnn",
    "rl-ppo-dqn"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "SciPy stats.entropy \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.entropy.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Entropy, relative entropy, cross-entropy identity and log-base units."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "scikit-learn mutual_info_score \u2014 definition",
      "url": "https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.mutual_info_score.html",
      "version": "1.6.1",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Discrete mutual information from a contingency table; symmetry and nats."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; SciPy 1.18.0"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Entropy, cross-entropy, KL divergence and mutual information

## Summary

Entropy measures uncertainty within a distribution. Cross-entropy scores predictions against outcomes; KL divergence measures a directed mismatch between distributions. Mutual information detects dependence through the joint distribution. Always state support and logarithm units.

## Definition and notation

Let \(p_i,q_i\) be normalized probabilities on the same finite outcomes, \(p_{ij}\) a joint mass function, and \(p_i,p_j\) its respective marginals when used in the mutual-information formula. Let \(X,Y\) denote the corresponding random variables. Logs below are natural (nats); base two gives bits. An outcome of positive probability \(p_i\) has information content \(-\log p_i\).

## Formula and mechanism

\[
H(p)=-\sum_i p_i\log p_i,\quad
H(p,q)=-\sum_i p_i\log q_i,\quad
D_{KL}(p\|q)=\sum_i p_i\log(p_i/q_i)=H(p,q)-H(p).
\]

Zero-mass terms contribute zero. If \(p_i>0\) and \(q_i=0\), cross-entropy and KL are infinite. KL is nonnegative but not symmetric or a metric. It is the expected extra log loss from using \(q\) for data distributed as \(p\), not a percentage difference.

\[
I(X;Y)=\sum_{ij}p_{ij}\log\frac{p_{ij}}{p_ip_j}
      =D_{KL}(p_{XY}\|p_Xp_Y).
\]

MI is symmetric and zero exactly for independent finite discrete variables. Empirical estimates can be positively biased on small samples or large alphabets.

## Applications and implementation

With one-hot labels, cross-entropy is the negative log predicted probability of the observed class. Averaging this loss fits probabilistic classifiers. Information gain in a decision tree is parent entropy minus weighted child entropy. Distribution-matching terms in generative models or policy updates must specify KL direction; detailed VAE and policy derivations remain planned.

```python
import numpy as np
from scipy.stats import entropy
p = np.array([0.25, 0.75]); q = np.array([0.5, 0.5])
H = -np.sum(p*np.log(p)); CE = -np.sum(p*np.log(q))
KL = np.sum(p*np.log(p/q))
np.testing.assert_allclose(CE, np.log(2), atol=1e-12)
np.testing.assert_allclose(KL, CE-H, atol=1e-12)
np.testing.assert_allclose(KL, entropy(p, q), atol=1e-12)
assert not np.isclose(KL, entropy(q, p))
joint = np.array([[0.5, 0.], [0., 0.5]])
independent = joint.sum(1)[:, None]*joint.sum(0)[None, :]
mask = joint > 0
MI = np.sum(joint[mask]*np.log(joint[mask]/independent[mask]))
np.testing.assert_allclose(MI, np.log(2), atol=1e-12)
assert np.isinf(entropy([1., 0.], [0., 1.]))
```

## Mistakes and limitations

Validate normalization yourself: `scipy.stats.entropy` normalizes inputs, which can conceal an upstream bug. Use log probabilities directly for extreme classifier logits. Continuous differential entropy can be negative and depends on coordinates; this finite-discrete entry does not establish properties for all continuous estimators. Dependence is not causation.

## Evaluation and validation

Checks compare hand expressions, a library result, KL asymmetry, deterministic dependence and disjoint support. They do not test a trained classifier or a continuous mutual-information estimator.

## References

- [SciPy stats.entropy — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.entropy.html) — 1.16.2; checked 2026-12-20. Entropy, relative entropy, cross-entropy identity and log-base units.
- [scikit-learn mutual_info_score — definition](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.mutual_info_score.html) — 1.6.1; checked 2026-12-20. Discrete mutual information from a contingency table; symmetry and nats.

## Related knowledge

`dl-pytorch-cnn`, `rl-ppo-dqn`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
