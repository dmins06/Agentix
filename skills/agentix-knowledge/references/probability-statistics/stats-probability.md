---
{
  "id": "stats-probability",
  "title": "Probability, Bayes theorem, moments and limit laws",
  "domain": "probability-statistics",
  "subdomain": "Probability theory",
  "tags": [
    "probability",
    "bayes",
    "expectation",
    "variance",
    "covariance",
    "clt"
  ],
  "aliases": [
    "conditional probability",
    "law of large numbers",
    "central limit theorem"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Real arithmetic and elementary functions"
  ],
  "related_entries": [
    "math-information-theory",
    "rl-ppo-dqn",
    "ts-temporal-validation"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "Stanford CS229 Review of Probability \u2014 sections 1\u20133",
      "url": "https://cs229.stanford.edu/section/cs229-prob.pdf",
      "version": "Maleki and Do; undated course notes accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "university-course",
      "claims": [
        "Events, conditional probability, Bayes theorem, random variables and moments."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Pishro-Nik probability course \u2014 7.1.1",
      "url": "https://www.probabilitycourse.com/chapter7/7_1_1_law_of_large_numbers.php",
      "version": "online textbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "IID sample mean and weak law."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Pishro-Nik probability course \u2014 7.1.2",
      "url": "https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php",
      "version": "online textbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "IID finite positive variance CLT and normalization."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Probability, Bayes theorem, moments and limit laws

## Summary

Probability models uncertainty; conditioning updates information. Expectation and covariance summarize random quantities. LLN concerns convergence of averages, whereas CLT describes their scaled fluctuations under explicit assumptions.

## Definition and notation

Let \(\Omega\) be outcomes, \(A,B\) events (measurable subsets), and \(P\) a probability measure: nonnegative, normalized and additive over disjoint events. A random variable \(X\) maps outcomes to numbers. Its PMF is \(p(x)=P(X=x)\); a PDF \(f(x)\) integrates to interval probabilities. The CDF is \(F(x)=P(X\le x)\). Let \(\mu_X=E[X]\), \(\sigma_X^2=\operatorname{Var}(X)\), and similarly for \(Y\).

## Formula and mechanism

For \(P(B)>0\),
\[
P(A\mid B)=\frac{P(A\cap B)}{P(B)}=\frac{P(B\mid A)P(A)}{P(B)}.
\]
Independence means \(P(A\cap B)=P(A)P(B)\). Disjoint positive-probability events are not independent. For finite moments,
\[
E[X]=\sum_x xp(x)\quad\text{or}\quad\int xf(x)\,dx,\quad
\operatorname{Var}(X)=E[(X-\mu_X)^2]=E[X^2]-\mu_X^2,
\]
\[
\operatorname{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)],\quad
\rho=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}.
\]
Correlation needs positive finite variances. Zero covariance generally does not imply independence.

## Limit laws and applications

Let \(\mu\) and \(\sigma^2\) denote a common mean and variance. For independent identically distributed observations \(X_1,\ldots,X_n\), define \(\bar X_n=\sum_iX_i/n\). With finite absolute first moment, LLN gives \(\bar X_n\to\mu\) in probability. With finite variance, \(\operatorname{Var}(\bar X_n)=\sigma^2/n\). If additionally \(\sigma^2>0\), CLT gives
\[
\frac{\sqrt n(\bar X_n-\mu)}{\sigma}\ \xrightarrow{d}\ N(0,1).
\]

The symbol \(\xrightarrow{d}\) means convergence in distribution. Averages can concentrate even when individual observations are not normal. There is no universal sample size that makes the approximation accurate. Heavy tails and dependence can invalidate this IID version. Expected returns motivate RL objectives. Lagged covariance motivates time-series autocorrelation, but dependent observations require different uncertainty calculations. Naive Bayes additionally assumes feature conditional independence given the class; that classifier is planned.

## Numerical example and implementation

A synthetic detector has event prevalence 0.1, detection probability 0.8, and false-positive probability 0.2. In 100 expected cases, true detections number 8 and false detections 18; a positive signal's event probability is therefore 8/26.

```python
import numpy as np
prior, sensitivity, false_positive = 0.1, 0.8, 0.2
posterior = sensitivity*prior/(sensitivity*prior+false_positive*(1-prior))
np.testing.assert_allclose(posterior, 8/26, atol=1e-12)
x = np.array([0., 1., 2.]); p = np.array([0.25, 0.5, 0.25])
mean = p@x; variance = p@((x-mean)**2)
np.testing.assert_allclose([mean, variance], [1., 0.5], atol=1e-12)
np.testing.assert_allclose(p@(x*x)-mean**2, variance, atol=1e-12)
# Dependent but uncorrelated: Y=X^2 on symmetric three-point support.
u = np.array([-1., 0., 1.]); v = u*u
assert np.isclose(np.mean((u-u.mean())*(v-v.mean())), 0.)
assert v[1] == 0. and v[0] == v[2] == 1.
```

## Mistakes and limitations

A density can exceed one; probability is its integral, not its point value. Do not reverse conditional probabilities or omit base rates. LLN does not promise monotonic improvement for every sample path, and CLT does not make raw data Gaussian.

## Evaluation and validation

Checks cover Bayes arithmetic, discrete moments and a counterexample to uncorrelated-implies-independent. Limit laws are source-reviewed statements, not proven by finite numerical samples.

## References

- [Stanford CS229 Review of Probability — sections 1–3](https://cs229.stanford.edu/section/cs229-prob.pdf) — Maleki and Do; undated course notes accessed 2026-12-20; checked 2026-12-20. Events, conditional probability, Bayes theorem, random variables and moments.
- [Pishro-Nik probability course — 7.1.1](https://www.probabilitycourse.com/chapter7/7_1_1_law_of_large_numbers.php) — online textbook accessed 2026-12-20; checked 2026-12-20. IID sample mean and weak law.
- [Pishro-Nik probability course — 7.1.2](https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php) — online textbook accessed 2026-12-20; checked 2026-12-20. IID finite positive variance CLT and normalization.

## Related knowledge

`math-information-theory`, `rl-ppo-dqn`, `ts-temporal-validation`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
