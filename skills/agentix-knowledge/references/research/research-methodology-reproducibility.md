---
{
  "id": "research-methodology-reproducibility",
  "title": "Research methodology, validity threats and reproducibility",
  "domain": "research",
  "subdomain": "Methodology and reproducibility",
  "tags": [
    "research-methodology",
    "reproducibility",
    "validity-threats",
    "provenance",
    "hypotheses",
    "research-ethics"
  ],
  "aliases": [
    "reproducible research checklist",
    "scientific validity threats",
    "research provenance tracking"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Basic probability, descriptive statistics and version control concepts"
  ],
  "related_entries": [
    "research-experimental-design",
    "research-statistical-evaluation",
    "stats-experiments",
    "mlops-experiment-versioning",
    "safety-agent-evaluation"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Machine Learning Reproducibility Checklist",
      "url": "https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf",
      "version": "v2.0 checklist; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "university-course",
      "claims": [
        "Structured reporting checklist covering models, theoretical claims, datasets, code, dependencies and experimental results."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "NIST/SEMATECH Engineering Statistics Handbook",
      "url": "https://www.itl.nist.gov/div898/handbook/",
      "version": "web handbook; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Problem formulation, measurement validity, uncertainty reporting and reproducible statistical process analysis."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "NumPy Documentation",
      "url": "https://numpy.org/doc/stable/",
      "version": "stable reference; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Deterministic random number generation using Generator and PCG64 via numpy.random.default_rng."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python provenance-manifest example executed deterministically on CPU with CPython 3.13.15 and NumPy 2.5.1. Conceptual ethics and validity guidelines are summarized from established methodology references without reproducing source text.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Research methodology, validity threats and reproducibility

## Summary

Rigorous empirical research connects a well-scoped problem statement to falsifiable hypotheses, controlled evidence, explicit validity-threat analysis and auditable artifacts. Treat reproducibility as a continuum—repeatability with the same code and data, reproducibility by an independent team with the same artifacts, and replicability on new data—enforced through provenance manifests, fixed seeds, locked environments and honest negative-result reporting.

## Definition and research lifecycle

An empirical study moves through a disciplined cycle where each stage constrains the next so conclusions remain traceable to observations:

1. **Problem framing:** Specify the target phenomenon, population or domain of applicability, success criteria, resource constraints and measurable estimand before looking at test results.
2. **Literature synthesis:** Survey prior work systematically using documented search queries, inclusion/exclusion rules and recency cutoffs to reduce cherry-picking and citation bias.
3. **Hypothesis formulation:** Express testable, falsifiable claims with explicit null and alternative statements, directionality, minimum meaningful effect size and failure conditions.
4. **Protocol and pre-specification:** Fix datasets, splits, metrics, stopping rules, preprocessing steps and statistical tests before confirmatory evaluation.
5. **Execution and provenance capture:** Record immutable hashes for inputs, code revisions, configuration parameters, software versions, hardware metadata and random seeds.
6. **Analysis and threat auditing:** Evaluate estimates with uncertainty intervals, report null or negative outcomes, and document assumptions and threats to validity.
7. **Archival and peer scrutiny:** Publish runnable artifacts, documentation, licenses and limitations so independent researchers can audit or refute the claim.

Distinguish **exploratory** analysis (generating hypotheses from data) from **confirmatory** evaluation (testing pre-specified hypotheses on untouched data). Presenting exploratory findings as confirmatory inflates false-positive rates even when calculations are bug-free.

## Literature review bias and quality appraisal

Unstructured literature reviews amplify several systematic distortions:

- **Selection bias:** Citing supportive studies while omitting contradictory or weak results.
- **Publication bias (file-drawer effect):** Over-representation of positive, statistically significant findings in published venues relative to null outcomes.
- **Survivorship and benchmark bias:** Focusing only on methods that survived iterative tuning on a small set of popular benchmarks.
- **Citation distortion:** Repeating secondary summaries without verifying primary assumptions, dataset versions or evaluation metrics.

Mitigate these by grading primary sources on sample adequacy, baseline strength, statistical rigor, code/data availability and known errata, and by keeping a brief synthesis table logging inclusion criteria and conflicting evidence.

## Falsifiable hypotheses and estimands

A useful scientific hypothesis specifies what observable pattern would **refute** it. Denote the population parameter of interest (estimand) by $\theta$, a null reference value by $\theta_0$, and the minimum practically meaningful effect by $\delta > 0$.

- A vague claim such as "method A improves performance" is weak because any tiny gain on any metric could be cited.
- A falsifiable claim specifies population, metric, comparator and threshold: "On dataset distribution $P$, method A changes mean balanced accuracy by $\theta = \mu_A - \mu_B$, testing $H_0: \theta \le 0$ against $H_1: \theta > 0$, with practical relevance threshold $\delta = 0.02$ evaluated at fixed compute budget."

State both **statistical significance** (evidence against $H_0$) and **practical significance** (whether the estimated effect and its interval clear $\delta$).

## Threats to validity

Borrowing from empirical methodology, categorize threats along four axes so mitigations target the right failure mode:

| Validity type | Core question | Typical threats | Primary mitigations |
| --- | --- | --- | --- |
| **Internal** | Did the intervention cause the observed change? | Confounding, data leakage, unequal tuning budgets, silent implementation bugs, regression to the mean | Controlled baselines, strict pipeline isolation, balanced budgets, unit tests, randomization |
| **External** | Does the finding generalize beyond this study? | Single-benchmark overfitting, narrow demographics/domains, outdated snapshots, synthetic-only tests | Diverse datasets, out-of-distribution splits, sensitivity sweeps, explicit scope limits |
| **Construct** | Do metrics measure the intended concept? | Goodhart's law, proxy mismatch, uncalibrated scores, leaderboard gaming | Multiple complementary metrics, human/domain audits, construct-check ablations |
| **Conclusion** | Are statistical inferences justified? | Underpowered samples, p-hacking, multiple-comparison neglect, violated independence assumptions | Pre-specified tests, power analysis, effect sizes, confidence intervals, multiplicity correction |

## Reproducibility checklist and provenance

Adapted from the ML Reproducibility Checklist principles, verify these items before claiming a result is reproducible:

- **Models and methods:** Exact mathematical definitions, assumptions, approximations, hyperparameter ranges and selection criterion.
- **Theoretical claims:** Full statement of assumptions, boundary conditions and proof sketches or references.
- **Datasets:** Source URL or DOI/version, split counts, licensing, filtering steps, preprocessing order and checksums.
- **Code and environment:** Entry-point commands, dependency lockfile versions, OS/CPU/GPU details, floating-point precision and non-determinism warnings.
- **Evaluation:** Exact metric definitions, number of independent runs/seeds, central tendency plus dispersion, compute cost and negative/failed runs.

Represent each experiment run as a content-addressed provenance manifest containing canonicalized JSON configuration, SHA-256 hashes of input arrays or files, runtime versions and explicit RNG seed streams. Note that identical seeds guarantee repeatability only within matching library versions, threading orders and numeric backends; cross-hardware floating-point summation differences can still introduce small perturbations.

## Research ethics and integrity

Empirical integrity rests on verifiable honesty rather than spotless narratives:

- **No fabrication, falsification or selective omission:** Preserve raw logs, failed ablations and discarded hypotheses; report deviations from initial plans transparently.
- **Data governance and privacy:** Obtain appropriate consent/licensing, minimize personally identifiable attributes, respect terms of use and document dataset harms or representational gaps.
- **Authorship, attribution and conflicts:** Credit contributors accurately, cite primary sources rather than only secondary blogs, and disclose funding or commercial conflicts.
- **Dual-use and safety assessment:** Evaluate foreseeable misuse, error disparities across subgroups and operational failure modes before releasing models or artifacts.

## When to use and when not to use

Use full pre-specification, provenance manifests and formal validity audits for benchmark papers, clinical/regulated decisions, production model promotions and claims intended for external reuse. During early feasibility spikes or rapid prototyping, lightweight lab notebooks and seed logging suffice, provided exploratory artifacts are clearly labeled and never promoted as confirmatory evidence without a clean re-run.

## Common mistakes

- Treating a single fixed-seed run as proof of deterministic generalization rather than one draw of training noise.
- Recording the final test accuracy without storing the dataset hash, preprocessing commit or dependency versions.
- Changing the primary metric or pruning underperforming runs after inspecting the test set (post-hoc HARKing: hypothesizing after results are known).
- Relying on implicit global random state instead of isolated generator instances passed explicitly to components.
- Confusing **replicability** (new data, new analysis team) with **repeatability** (same code, same data, same machine).

## Implementation

The following self-contained example builds a deterministic provenance manifest using canonical JSON hashing (`hashlib.sha256`), isolated NumPy `Generator` instances (`default_rng`), and exact round-trip verification comparing identical runs versus a drifted seed or configuration.

```python
import hashlib
import json
import platform
import sys
import numpy as np


def sha256_array(arr: np.ndarray) -> str:
    arr_c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(arr_c.dtype).encode("utf-8"))
    h.update(str(arr_c.shape).encode("utf-8"))
    h.update(arr_c.tobytes())
    return h.hexdigest()


def canonical_digest(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_study(seed: int, noise_scale: float, n_samples: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    y = 0.35 * x + rng.normal(loc=0.0, scale=noise_scale, size=n_samples)
    estimate = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    config = {"seed": seed, "noise_scale": noise_scale, "n_samples": n_samples}
    manifest = {
        "schema_version": "1.0",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.system(),
        },
        "config": config,
        "config_sha256": canonical_digest(config),
        "data_sha256": {"x": sha256_array(x), "y": sha256_array(y)},
        "result": {"slope_estimate": round(estimate, 12)},
    }
    manifest["manifest_sha256"] = canonical_digest(manifest)
    return manifest


run_a = run_study(seed=20261222, noise_scale=0.5)
run_b = run_study(seed=20261222, noise_scale=0.5)
run_drifted = run_study(seed=20261223, noise_scale=0.5)

assert run_a["manifest_sha256"] == run_b["manifest_sha256"]
assert run_a["data_sha256"] != run_drifted["data_sha256"]
assert run_a["config_sha256"] != run_drifted["config_sha256"]

slope_a = run_a["result"]["slope_estimate"]
slope_d = run_drifted["result"]["slope_estimate"]
print(
    f"provenance_ok=True match={run_a['manifest_sha256'][:12]} "
    f"slope_exact={slope_a:.6f} slope_drifted={slope_d:.6f}"
)
```

## Evaluation and validation

Audit reproducibility claims with a three-step verification check: (1) re-run the entry point in a clean environment and confirm manifest hashes and key metrics match within declared numeric tolerances; (2) perform a negative-control test (label permutation or synthetic no-effect input) verifying the pipeline produces null findings; and (3) inspect whether conclusions survive minor reasonable changes in split seed, preprocessing or threshold (sensitivity check).

## Computational considerations

Hashing large multi-gigabyte datasets with SHA-256 is I/O bound (~0.3–1.0 GB/s on modern NVMe CPUs); store digests per immutable shard and cache them with file metadata rather than re-reading unchanged shards every run. Canonical JSON serialization and explicit `default_rng` initialization add negligible overhead (microseconds per experiment).

## References

- Joelle Pineau, *Machine Learning Reproducibility Checklist*: [https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
- NIST/SEMATECH, *Engineering Statistics Handbook*: [https://www.itl.nist.gov/div898/handbook/](https://www.itl.nist.gov/div898/handbook/)
- NumPy Developers, *NumPy Documentation*: [https://numpy.org/doc/stable/](https://numpy.org/doc/stable/)

## Related entries

- `research-experimental-design`
- `research-statistical-evaluation`
- `stats-experiments`
- `mlops-experiment-versioning`
- `safety-agent-evaluation`
