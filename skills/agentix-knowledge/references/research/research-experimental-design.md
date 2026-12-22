---
{
  "id": "research-experimental-design",
  "title": "Experimental design, ablations, benchmarks and fair evaluation",
  "domain": "research",
  "subdomain": "Experimental design",
  "tags": [
    "experimental-design",
    "ablation-studies",
    "factorial-design",
    "benchmarking",
    "data-leakage",
    "multi-seed-evaluation"
  ],
  "aliases": [
    "ablation study design",
    "factorial sensitivity analysis",
    "hyperparameter budget fairness"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Train/validation/test splits, basic hypothesis testing and variance estimation"
  ],
  "related_entries": [
    "research-methodology-reproducibility",
    "research-statistical-evaluation",
    "stats-experiments",
    "ml-cross-validation",
    "ml-leakage-pipelines",
    "ts-temporal-validation"
  ],
  "technology_versions": {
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
      "title": "NIST/SEMATECH Engineering Statistics Handbook",
      "url": "https://www.itl.nist.gov/div898/handbook/",
      "version": "web handbook; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Factorial designs, randomization, blocking, main effects, interaction terms and sensitivity analysis."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Machine Learning Reproducibility Checklist",
      "url": "https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf",
      "version": "v2.0 checklist; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "university-course",
      "claims": [
        "Reporting evaluation splits, tuning budgets, number of runs, variance and baseline comparison details."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Statistical Comparisons of Classifiers over Multiple Data Sets",
      "url": "https://jmlr.org/papers/v7/demsar06a.html",
      "version": "JMLR vol. 7 (2006); accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Paired multi-dataset benchmarking avoids drawing conclusions from a single arbitrary train-test split."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; scikit-learn 1.9.0"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python 2x2 factorial ablation and leakage-comparison example executed deterministically on CPU with CPython 3.13.15, NumPy 2.5.1 and scikit-learn 1.9.0.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Experimental design, ablations, benchmarks and fair evaluation

## Summary

Sound experiments isolate causal drivers of performance using strong controls, structured ablations, factorial analysis and matched compute budgets. Eliminate split and preprocessing leakage, evaluate across multiple independent random seeds, and report dispersion alongside central tendency so apparent gains are not artifacts of tuning effort, lucky splits or hidden confounding.

## Controls, baselines and benchmark design

Every experimental claim depends on its comparator. Include at least three baseline tiers whenever practical:

1. **Sanity/trivial baseline:** Majority class, mean predictor, persistence forecast or random policy to establish the metric floor.
2. **Simple strong baseline:** Tuned linear/ridge/logistic model, tree ensemble or well-known heuristic providing a competitive low-complexity reference.
3. **State-of-the-art or incumbent comparator:** Re-executed under the identical split, metric implementation and preprocessing contract rather than copied from a paper with mismatched settings.

Good benchmarks define representative workloads, frozen test splits, clear resource envelopes (latency, memory, FLOPs or dollar cost), and robustness slices (tail groups, rare classes, shifted time periods) rather than reducing performance to one aggregate scalar.

## Ablation studies

An **ablation study** removes, replaces or disables one component at a time relative to a full system (or adds components cumulatively from a minimal baseline) to attribute observed performance changes. Two complementary protocols clarify different questions:

- **Leave-one-out ablation:** Start from full system $S$ and measure $\Delta_j = M(S) - M(S \setminus \{j\})$ to quantify the marginal contribution of component $j$ given all others.
- **Additive (forward) build-up:** Start from minimal baseline $B$ and add components sequentially; sensitive to ordering when components interact strongly.

Whenever removing a component changes parameter count, feature dimension or training speed, include a **capacity-matched control** (for example, replacing a specialized module with a generic block of equal parameters) so gains cannot be attributed solely to extra model size or steps.

## Factorial design and sensitivity analysis

Single-factor-at-a-time (OFAT) sweeps miss **interactions** between components. A $2^k$ full factorial design tests all combinations of $k$ binary factors $x_j \in \{-1, +1\}$ (for example, factor $A$: standardization; factor $B$: nonlinear interaction features). Let $\bar{y}(x_A, x_B)$ denote the mean metric across replicates at corner $(x_A, x_B)$.

The linear response model for a $2^2$ factorial design is:
$$
\bar{y}(x_A, x_B) = \beta_0 + \beta_A x_A + \beta_B x_B + \beta_{AB} x_A x_B
$$
where $\beta_0$ is the grand mean, the **main effect** of factor $A$ is
$$
E_A = \frac{\bar{y}(+1, -1) + \bar{y}(+1, +1)}{2} - \frac{\bar{y}(-1, -1) + \bar{y}(-1, +1)}{2} = 2\beta_A,
$$
the main effect $E_B = 2\beta_B$ is symmetric, and the **interaction effect** is
$$
E_{AB} = \frac{\bar{y}(+1, +1) + \bar{y}(-1, -1)}{2} - \frac{\bar{y}(+1, -1) + \bar{y}(-1, +1)}{2} = 2\beta_{AB}.
$$
When $|E_{AB}|$ is large relative to seed variability, factors are synergistic ($E_{AB} > 0$) or redundant/antagonistic ($E_{AB} < 0$), so main effects alone mislead. For continuous hyperparameters (learning rate, regularization $\lambda$, threshold $\tau$), complement factorial grids with local **sensitivity curves** or Latin-hypercube/sobol sweeps measuring performance stability across realistic perturbations.

## Dataset and split leakage traps

Leakage occurs whenever information unavailable at inference time influences training, feature construction or model selection:

- **Preprocessing leakage:** Fitting scalers, imputers, PCA, target encoders or feature selectors on the full dataset before splitting.
- **Entity or group leakage:** Placing records from the same user, patient, device or document in both train and test splits (mitigate with group-aware splits).
- **Temporal leakage:** Randomly shuffling time-ordered data or computing lag/rolling features across future timestamps (mitigate with forward-chaining or purged temporal splits).
- **Duplicate and near-duplicate leakage:** Identical or templated rows duplicated across splits after data augmentation before splitting.
- **Test-set selection leakage:** Repeatedly inspecting test scores to choose architectures, thresholds or early-stopping epochs (the test set effectively becomes validation data).

## Hyperparameter budget fairness

Comparing a heavily tuned proposed method against a default-hyperparameter baseline measures **search effort**, not algorithmic superiority. Enforce fairness with:

- Equal total wall-clock compute or equal number of hyperparameter evaluations (trials) per method.
- Identical search strategy (e.g., random search over declared log-uniform priors) and nested cross-validation when comparing tuned model families.
- Reporting the **tuning curve** (best validation score vs trial count/compute) alongside final held-out test metrics.

## Multi-seed reporting and variance

Model outcomes vary across initialization seeds, mini-batch orders, data splits and stochastic augmentations. Let $m_1, \dots, m_R$ be scores from $R$ independent runs. Report:

- Central tendency: sample mean $\bar{m}$ (for roughly symmetric scores) or median (for skewed/outlier-prone scores).
- Dispersion: sample standard deviation $s$ (with $R - 1$ degrees of freedom), interquartile range (IQR), or min–max range—explicitly stating which measure and how many seeds $R$ were used.
- For comparing methods across multiple seeds or datasets, retain **paired** run indices (same split per seed) and pass paired differences to appropriate inference procedures rather than visually eyeballing overlapping error bars.

Note that variance across random **training** seeds on one fixed split does not capture uncertainty from drawing a finite **test** set; combine cross-validation/resampling with seed variation when feasible.

## When to use and when not to use

Use $2^k$ factorial designs when $k$ is small (typically $k \le 5$, up to 32 corners) and interactions are plausible; switch to fractional factorial designs or randomized screening when $k$ is large and evaluating all corners exceeds budget. Use paired multi-seed evaluations whenever stochastic training variance is non-negligible relative to the effect size of interest.

## Common mistakes

- Comparing a tuned method (50 trials) against an untuned default baseline (1 trial) and crediting the architecture.
- Reporting only the best seed ("cherry-picking max over 5 runs") instead of mean/median and dispersion across all runs.
- Dropping interaction terms by running OFAT ablations on tightly coupled components (e.g., normalization plus learning-rate schedule).
- Fitting a scaler or `SelectKBest` before calling `train_test_split`, inflating held-out scores especially in high-dimensional low-sample regimes.
- Treating error bars representing $\pm 1\text{ SD}$ interchangeably with $\pm 1\text{ SE}$ or 95% confidence intervals.

## Implementation

The following deterministic CPU script runs a $2^2$ factorial ablation across 10 fixed seeds comparing raw vs standardized features (factor $A$) and linear vs polynomial-interaction features (factor $B$) inside clean scikit-learn pipelines, computes exact main and interaction effects, and contrasts clean versus leaky pre-split feature selection on pure noise to expose leakage inflation.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def make_xor_like(rng: np.random.Generator, n: int = 360):
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x3 = rng.normal(0.0, 5.0, n)  # uninformative high-variance distractor
    logit = 1.6 * (x1 * x2) + 0.35 * x1 - 0.25 * x2
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)
    return np.column_stack([x1, x2, x3]), y


def build_pipeline(use_scaler: bool, use_interactions: bool) -> Pipeline:
    steps = []
    if use_interactions:
        steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", LogisticRegression(C=1.0, max_iter=500)))
    return Pipeline(steps)


seeds = list(range(100, 110))
configs = [(-1, -1), (+1, -1), (-1, +1), (+1, +1)]
scores = {cfg: [] for cfg in configs}

for seed in seeds:
    rng = np.random.default_rng(seed)
    X, y = make_xor_like(rng, n=360)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.33, stratify=y, random_state=seed
    )
    for a, b in configs:
        pipe = build_pipeline(use_scaler=(a == 1), use_interactions=(b == 1))
        pipe.fit(X_tr, y_tr)
        scores[(a, b)].append(accuracy_score(y_te, pipe.predict(X_te)))

means = {cfg: float(np.mean(vals)) for cfg, vals in scores.items()}
stds = {cfg: float(np.std(vals, ddof=1)) for cfg, vals in scores.items()}

main_A = 0.5 * (means[(1, -1)] + means[(1, 1)]) - 0.5 * (
    means[(-1, -1)] + means[(-1, 1)]
)
main_B = 0.5 * (means[(-1, 1)] + means[(1, 1)]) - 0.5 * (
    means[(-1, -1)] + means[(1, -1)]
)
inter_AB = 0.5 * (means[(1, 1)] + means[(-1, -1)]) - 0.5 * (
    means[(1, -1)] + means[(-1, 1)]
)

# Leakage trap on pure random noise (true accuracy = 0.50)
rng_noise = np.random.default_rng(2026)
X_noise = rng_noise.normal(size=(120, 400))
y_noise = rng_noise.integers(0, 2, size=120)

selector_leak = SelectKBest(f_classif, k=10).fit(X_noise, y_noise)
Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(
    selector_leak.transform(X_noise), y_noise, test_size=0.3, random_state=7
)
acc_leaky = accuracy_score(
    yl_te, LogisticRegression().fit(Xl_tr, yl_tr).predict(Xl_te)
)

Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    X_noise, y_noise, test_size=0.3, random_state=7
)
clean_pipe = Pipeline(
    [("sel", SelectKBest(f_classif, k=10)), ("clf", LogisticRegression())]
)
acc_clean = accuracy_score(yc_te, clean_pipe.fit(Xc_tr, yc_tr).predict(Xc_te))

print(
    f"factorial_full={means[(1, 1)]:.3f}+/-{stds[(1, 1)]:.3f} "
    f"main_A={main_A:+.3f} main_B={main_B:+.3f} inter_AB={inter_AB:+.3f} "
    f"noise_leaky={acc_leaky:.3f} noise_clean={acc_clean:.3f}"
)
```

## Evaluation and validation

Verify experimental integrity by checking: (1) all preprocessing resides inside fold-isolated pipelines; (2) unit tests confirm zero entity/time overlap between train and test splits; (3) pure-noise or shuffled-label sanity tests yield baseline-level scores; and (4) reported improvement exceeds both multi-seed dispersion and a matched-budget baseline.

## Computational considerations

A $2^k$ factorial run across $R$ seeds requires $R \cdot 2^k$ training jobs. Reduce wall-clock time without sacrificing validity by using common random splits across configurations, lower-cost pilot runs for screening before full confirmation, and stratified or fractional factorial designs when $k \ge 5$.

## References

- NIST/SEMATECH, *Engineering Statistics Handbook*: [https://www.itl.nist.gov/div898/handbook/](https://www.itl.nist.gov/div898/handbook/)
- Joelle Pineau, *Machine Learning Reproducibility Checklist*: [https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
- Janez Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7 (2006): [https://jmlr.org/papers/v7/demsar06a.html](https://jmlr.org/papers/v7/demsar06a.html)

## Related entries

- `research-methodology-reproducibility`
- `research-statistical-evaluation`
- `stats-experiments`
- `ml-cross-validation`
- `ml-leakage-pipelines`
- `ts-temporal-validation`
