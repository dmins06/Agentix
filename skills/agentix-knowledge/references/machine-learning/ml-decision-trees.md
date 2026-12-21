---
{
  "id": "ml-decision-trees",
  "title": "Decision Trees and splitting criteria",
  "domain": "machine-learning",
  "subdomain": "Decision trees",
  "tags": [
    "trees",
    "gini",
    "entropy",
    "pruning"
  ],
  "aliases": [
    "decision tree",
    "CART"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-information-theory",
    "ml-learning-foundations"
  ],
  "related_entries": [
    "math-information-theory",
    "ml-learning-foundations"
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
      "title": "1.10. Decision Trees — scikit-learn 1.9.1 documentation — Mathematical formulation; classification criteria; pruning",
      "url": "https://scikit-learn.org/1.9/modules/tree.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Weighted impurity splits and greedy tree complexity."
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

# Decision Trees and splitting criteria

## Summary

Fit interpretable partition rules with explicit impurity reduction, stopping conditions and validation-based complexity control.

## Problem, notation and mechanism

A node holds n samples with class proportions \(p_k\). Gini impurity is \(1-\sum_kp_k^2\), and entropy is \(-\sum_kp_k\log p_k\), treating zero terms as zero. A split divides the node into left and right subsets with sizes \(n_L,n_R\). Its gain is parent impurity minus \((n_LH_L+n_RH_R)/n\), where H is the selected impurity. Regression trees can instead minimize squared residuals around leaf means.

Greedy optimization selects one feature and threshold at a time; it does not find a globally optimal tree. Predictions are constant within each leaf. Increasing depth fragments the sample, reducing training error while making estimates sensitive to small data changes.

## Implementation and decision guidance

Use shallow trees when readable rules matter. Limit depth and minimum leaf size, or select a cost-complexity pruning parameter on validation data. Keep category encoding explicit because scikit-learn trees do not directly interpret nominal strings. The fixture verifies a known split, exact root impurity and leaf predictions; inspect tree depth and sample counts alongside metrics.

## Numerical example

The assertions state the expected behavior of this small CPU fixture; they are not a general performance benchmark.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
x = np.array([[0.],[1.],[2.],[3.]])
y = np.array([0,0,1,1])
m = DecisionTreeClassifier(max_depth=1,random_state=7).fit(x,y)
np.testing.assert_allclose(m.tree_.threshold[0],1.5,atol=1e-12)
np.testing.assert_allclose(m.tree_.impurity[0],0.5,atol=1e-12)
assert m.get_n_leaves() == 2
np.testing.assert_array_equal(m.predict([[.2],[2.7]]),[0,1])
```

## Common mistakes, failure modes and limitations

Impurity-based importance favors some high-cardinality features and is not causal evidence. Regression leaves extrapolate poorly outside the training target range. Small leaf probabilities are unreliable. Tree-specific missing-value support depends on estimator and settings; do not generalize it to every implementation.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [1.10. Decision Trees — scikit-learn 1.9.1 documentation — Mathematical formulation; classification criteria; pruning](https://scikit-learn.org/1.9/modules/tree.html) — 1.9.1 documentation; accessed 2026-12-21.
