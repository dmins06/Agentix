---
{
  "id": "stats-regression",
  "title": "Linear regression assumptions, residuals and logistic regression",
  "domain": "probability-statistics",
  "subdomain": "Regression",
  "tags": [
    "regression",
    "ols",
    "logistic",
    "residuals",
    "multicollinearity"
  ],
  "aliases": [
    "linear regression",
    "ordinary least squares",
    "logistic regression assumptions"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Least squares, likelihood and statistical estimation"
  ],
  "related_entries": [
    "math-projections",
    "math-calculus-backprop",
    "stats-estimation"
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
      "title": "NIST \u2014 4.2.1 Process modeling assumptions",
      "url": "https://www.itl.nist.gov/div898/handbook/pmd/section2/pmd21.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Mean-zero errors, independence, constant variation and normality."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NIST \u2014 4.4.4 Model validation",
      "url": "https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm",
      "version": "web handbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Residual-based model checking; R-squared alone is insufficient."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "scikit-learn \u2014 Linear Models, 1.1.1 and 1.1.11.1",
      "url": "https://scikit-learn.org/1.6/modules/linear_model.html",
      "version": "1.6.1",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "OLS objective and collinearity; binary logistic probabilities and loss."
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

# Linear regression assumptions, residuals and logistic regression

## Summary

OLS minimizes squared prediction errors. Its statistical interpretation needs assumptions beyond solvability. Diagnose residual structure and collinearity; distinguish fitting, coefficient inference and causality. Logistic regression instead models a binary conditional probability through linear log odds.

## Definition and notation

Let \(X\in\mathbb R^{n\times d}\) be the design matrix including an intercept column when required, \(y\in\mathbb R^n\) responses, \(\beta\) coefficients, \(\varepsilon\) errors, and \(r=y-X\hat\beta\) residuals. For logistic regression, \(y_i\in\{0,1\}\), row \(x_i^T\) is a feature vector and \(p_i=P(y_i=1\mid x_i)\).

## Formula and assumptions

\[
y=X\beta+\varepsilon,\qquad
\hat\beta=\arg\min_b\|y-Xb\|_2^2.
\]

Full column rank gives unique coefficients. Conditional mean-zero errors, \(E[\varepsilon\mid X]=0\), yield unbiased OLS coefficients under the stated linear model. Constant conditional variance \(\sigma^2\) and uncorrelated errors give the classical covariance \(\sigma^2(X^TX)^{-1}\). Normal errors additionally justify exact finite-sample t/F inference. Normality of predictors is not required; normal errors are not required merely to compute OLS. Robust or clustered uncertainty calculations need their own sampling assumptions.

A residual pattern against fitted values suggests misspecification; changing spread suggests heteroscedasticity; temporal structure suggests dependent errors. QQ plots inspect tail behavior. Multicollinearity means columns nearly duplicate information, making coefficients unstable even when predictions change little. Exact collinearity makes them nonunique. Inspect singular values and design, not just an aggregate fit score.

For logistic regression,
\[
\log\frac{p_i}{1-p_i}=x_i^T\beta,\quad
p_i=\frac{1}{1+e^{-x_i^T\beta}},\quad
\ell(\beta)=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].
\]
This assumes an appropriate Bernoulli conditional model with linear log odds; independent units support the product likelihood. Logistic errors are not assumed homoscedastic Gaussian. Perfect separation can prevent a finite unregularized MLE. Regularization changes estimation and inference.

## Applications and implementation

```python
import numpy as np
from scipy.special import expit
x = np.arange(5., dtype=float); X = np.column_stack([np.ones(5), x])
y = np.array([1.,3.,5.,7.,9.])
beta = np.linalg.lstsq(X,y,rcond=None)[0]
np.testing.assert_allclose(beta,[1.,2.],atol=1e-12)
np.testing.assert_allclose(X.T@(y-X@beta),0.,atol=1e-12)
assert np.linalg.matrix_rank(np.column_stack([X,x])) == 2
labels = np.array([0.,0.,1.,1.,1.]); w = np.array([0.2,-0.1])
def objective(v):
    z = X@v
    return np.sum(np.logaddexp(0,z)-labels*z)
grad = X.T@(expit(X@w)-labels)
h = 1e-5
numerical = [(objective(w+h*e)-objective(w-h*e))/(2*h) for e in np.eye(2)]
np.testing.assert_allclose(grad,numerical,atol=1e-9,rtol=1e-8)
```

## Mistakes and limitations

Association coefficients do not establish causal effects. A variable affecting both exposure and outcome can confound an association; indiscriminately adding controls can also bias a causal analysis. Avoid extrapolation beyond supported features and time periods. High training fit is not evidence of generalization; evaluate on a suitable held-out set.

## Evaluation and validation

Tests recover known line coefficients, check orthogonal residuals, expose an exactly redundant feature and compare logistic gradients with finite differences. No real-data residual diagnostics, coefficient intervals or causal identification are claimed.

## References

- [NIST — 4.2.1 Process modeling assumptions](https://www.itl.nist.gov/div898/handbook/pmd/section2/pmd21.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Mean-zero errors, independence, constant variation and normality.
- [NIST — 4.4.4 Model validation](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm) — web handbook accessed 2026-12-20; checked 2026-12-20. Residual-based model checking; R-squared alone is insufficient.
- [scikit-learn — Linear Models, 1.1.1 and 1.1.11.1](https://scikit-learn.org/1.6/modules/linear_model.html) — 1.6.1; checked 2026-12-20. OLS objective and collinearity; binary logistic probabilities and loss.

## Related knowledge

`math-projections`, `math-calculus-backprop`, `stats-estimation`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
