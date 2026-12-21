---
{
  "id": "stats-monte-carlo",
  "title": "Monte Carlo estimation, random seeds and reproducibility",
  "domain": "probability-statistics",
  "subdomain": "Simulation",
  "tags": [
    "monte-carlo",
    "simulation",
    "rng",
    "seed",
    "reproducibility",
    "uncertainty"
  ],
  "aliases": [
    "Monte Carlo simulation",
    "random seed management",
    "sampling uncertainty"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Expectation, variance and limit laws"
  ],
  "related_entries": [
    "stats-probability",
    "stats-estimation",
    "stats-continuous-distributions"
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
      "title": "NumPy random \u2014 Compatibility policy",
      "url": "https://numpy.org/doc/2.4/reference/random/compatibility.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Same bit generator, seed, call sequence, build and environment required for stream compatibility."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "NumPy random \u2014 Parallel random number generation",
      "url": "https://numpy.org/doc/2.4/reference/random/parallel.html",
      "version": "2.4",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "SeedSequence spawning for separate worker streams."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy stats.sem \u2014 Parameters and Notes",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.sem.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Standard error of the mean and ddof=1 default."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Pishro-Nik \u2014 7.1.2 CLT",
      "url": "https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php",
      "version": "online textbook accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "textbook",
      "claims": [
        "Finite-variance IID scaling of uncertainty for averages."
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

# Monte Carlo estimation, random seeds and reproducibility

## Summary

Monte Carlo estimates expectations by averaging sampled values. Reproduce the random stream and computation, then quantify sampling uncertainty separately. A fixed seed makes one run repeatable; it does not make that estimate accurate or remove model error.

## Definition and notation

Let \(X_1,\ldots,X_N\) be IID draws from distribution \(p\), \(h\) a measurable function, \(\mu=E_p[h(X)]\) the target, \(\hat\mu_N\) its sample estimate, and \(s_h\) the sample standard deviation of the evaluated values. Assume finite variance for the standard-error calculation.

## Formula and mechanism

\[
\hat\mu_N=\frac1N\sum_i h(X_i),\qquad
\widehat{SE}(\hat\mu_N)=\frac{s_h}{\sqrt N}.
\]

LLN motivates consistency; CLT motivates approximate intervals for sufficiently well-behaved averages. Under these IID assumptions, reducing standard error by half requires about four times as many draws. Correlated simulations require effective-sample-size or dependence-aware methods; infinite variance invalidates the usual standard error.

For an original toy integral, let \(X\) be uniform on \([0,1]\) and \(h(X)=X^2\). Direct integration gives \(E[X^2]=1/3\), \(E[X^4]=1/5\), and variance \(1/5-1/9=4/45\). These analytical values provide an external check on a Monte Carlo implementation.

## Implementation and reproducibility

```python
import numpy as np
from scipy.stats import sem
def estimate(seed, size):
    rng = np.random.Generator(np.random.PCG64(seed))
    values = rng.random(size)**2
    return values.mean(), values.std(ddof=1)/np.sqrt(size), values
N = 100_000
mean, se, values = estimate(7023, N)
again, again_se, repeated = estimate(7023, N)
np.testing.assert_array_equal(values, repeated)
assert mean == again and se == again_se
np.testing.assert_allclose(se, sem(values), atol=1e-12)
# Six-standard-error tolerance is a representative statistical check, not a theorem.
assert abs(mean-1/3) < 6*np.sqrt((4/45)/N)
np.testing.assert_allclose(se, np.sqrt((4/45)/N), rtol=0.02)
children = np.random.SeedSequence(7023).spawn(2)
a, b = [np.random.Generator(np.random.PCG64(s)).random(8) for s in children]
assert not np.array_equal(a,b)
```

## Applications, mistakes and limitations

Simulation can test estimator uncertainty, approximate integrals or propagate a specified input distribution. Record code, inputs, seed, bit-generator name, library/build versions, sample count, call ordering and worker stream assignment. Save RNG state to resume midway. Use separate spawned streams for workers; reseeding each worker identically duplicates draws. Different streams in one finite check do not prove independence.

NumPy stream compatibility has strict conditions; a seed alone is not a cross-version or cross-hardware guarantee. Chunking, parallel reduction order and distribution-sampling algorithms can change results. Evaluate sensitivity across seeds and sample sizes; distinguish Monte Carlo error from uncertain inputs, biased sampling and model misspecification.

## Evaluation and validation

Tests check exact repeatability in the recorded environment, analytical mean/variance consistency with an explicit statistical tolerance, and nonidentical spawned samples. They do not guarantee every seed falls within a confidence interval or validate dependent MCMC output.

## References

- [NumPy random — Compatibility policy](https://numpy.org/doc/2.4/reference/random/compatibility.html) — 2.4; checked 2026-12-20. Same bit generator, seed, call sequence, build and environment required for stream compatibility.
- [NumPy random — Parallel random number generation](https://numpy.org/doc/2.4/reference/random/parallel.html) — 2.4; checked 2026-12-20. SeedSequence spawning for separate worker streams.
- [SciPy stats.sem — Parameters and Notes](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.sem.html) — 1.16.2; checked 2026-12-20. Standard error of the mean and ddof=1 default.
- [Pishro-Nik — 7.1.2 CLT](https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php) — online textbook accessed 2026-12-20; checked 2026-12-20. Finite-variance IID scaling of uncertainty for averages.

## Related knowledge

`stats-probability`, `stats-estimation`, `stats-continuous-distributions`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
