---
{
  "id": "se-testing-data-ml-systems",
  "title": "Testing data and ML systems: pyramid, invariants, data contracts, and golden fixtures",
  "domain": "testing",
  "subdomain": "Automated verification for ML pipelines",
  "tags": [
    "testing",
    "unit-tests",
    "data-contracts",
    "property-based-testing",
    "determinism",
    "ml-testing"
  ],
  "aliases": [
    "ML testing pyramid",
    "schema and invariant assertions",
    "unittest and pytest fixtures"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "se-python-ds-packaging",
    "ml-leakage-pipelines",
    "Python exceptions and assertions"
  ],
  "related_entries": [
    "se-python-ds-packaging",
    "se-git-cicd-reproducible-builds",
    "se-debugging-ml-data-pipelines",
    "de-quality-governance",
    "ml-leakage-pipelines"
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
      "title": "pytest Documentation",
      "url": "https://docs.pytest.org/en/stable/",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents automated test discovery, fixtures, parametrization, and assertion conventions for Python software suites (external pytest package not installed in this environment; stdlib unittest executed)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with stdlib unittest and NumPy 2.5.1; pytest concepts referenced without requiring pytest installation."
  ],
  "verification_notes": "pytest documentation URL verified HTTP 200 on 2026-12-22. Self-contained unittest suite covering unit checks, schema/data-contract validation, mathematical invariants, determinism, and golden fixture assertions executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Testing data and ML systems: pyramid, invariants, data contracts, and golden fixtures

## Summary

Testing data and ML systems adapts the classic testing pyramid with schema/data-contract checks, mathematical property and invariant tests, deterministic seed verification, golden input-output fixtures, and fast end-to-end smoke runs using standard `unittest` or `pytest` suites.

## Definition

The **ML testing pyramid** layers verification from fast, numerous low-level checks to slow end-to-end runs:
1. **Unit tests**: Verify individual transforms, parsers, feature encoders, and loss functions on tiny synthetic arrays (milliseconds).
2. **Property / invariant tests**: Check mathematical truths across varied generated inputs (e.g., probabilities sum to 1, output shapes match inputs, row shuffling does not change aggregated sums, scaling is idempotent or invertible).
3. **Data-contract / schema tests**: Enforce expected column names, dtypes, value ranges, non-null guarantees, primary-key uniqueness, and temporal monotonicity before training or serving.
4. **Integration & smoke tests**: Run the complete train -> evaluate -> predict pipeline on a tiny deterministic fixture (`< 2s` on CPU) to catch wiring, serialization, and leakage bugs.
5. **Model quality / regression gates**: Assert a candidate beats trivial baselines (majority/mean predictor) and meets slice-level thresholds against a pinned **golden fixture**.

## Mechanism

Classic software tests check exact expected outputs for fixed inputs (`f(2) == 4`), whereas ML code introduces stochastic initialization, floating-point tolerances, and shifting real-world data. Combining **fixed-seed determinism checks** (`np.testing.assert_allclose(..., rtol=1e-6)`) with **behavioral invariants** (e.g., monotonicity of calibrated risk, directional sensitivity on synthetic extremes, invariance to feature column order) catches silent bugs that never raise Python exceptions—such as transposed matrices, dropped rows during joins, or target leakage.

In Python ecosystems, `pytest` adds concise `assert` introspection, composable fixtures, and `@pytest.mark.parametrize` (referenced conceptually, not installed in this environment). Built-in **`unittest`** executes identically with zero third-party dependencies.

## When to use

- Every reusable feature pipeline, evaluation metric, data ingestion loader, and inference endpoint.
- Before refactoring preprocessing, upgrading NumPy/scikit-learn versions, or promoting a model artifact to production.

## When not to use

- Asserting brittle exact float equality (`==`) across hardware architectures or BLAS libraries (use `atol`/`rtol` tolerances).
- Putting multi-minute GPU training runs inside default pre-commit unit tests (isolate slow benchmarks behind explicit opt-in markers).

## Implementation

The self-contained script uses Python's built-in `unittest` module to verify a small tabular scoring pipeline across five distinct test types: schema/data-contract validation, unit edge-case behavior, permutation/range invariants, fixed-seed determinism, and golden-fixture regression tolerance.

```python
import unittest
import numpy as np


def validate_contract(rows: list[dict[str, object]], required: set[str]) -> None:
    if not rows:
        raise ValueError("Empty batch violates data contract")
    seen_ids: set[object] = set()
    for r in rows:
        missing = required - set(r.keys())
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if r["id"] in seen_ids:
            raise ValueError(f"Duplicate primary key: {r['id']}")
        seen_ids.add(r["id"])
        val = float(r["score"])
        if not np.isfinite(val):
            raise ValueError(f"Non-finite score for id={r['id']}")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / exp_v.sum(axis=-1, keepdims=True)


def deterministic_sample(n: int, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n)


class TestMLPipeline(unittest.TestCase):
    def test_data_contract_valid_and_invalid(self) -> None:
        good = [{"id": 1, "score": 0.2}, {"id": 2, "score": 0.8}]
        validate_contract(good, {"id", "score"})
        with self.assertRaises(ValueError):
            validate_contract([{"id": 1, "score": 0.2}, {"id": 1, "score": 0.5}], {"id", "score"})
        with self.assertRaises(ValueError):
            validate_contract([{"id": 1, "score": float("nan")}], {"id", "score"})

    def test_softmax_invariants(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(scale=50.0, size=(10, 4))  # stress overflow stability
        p = softmax(x)
        self.assertEqual(p.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
        np.testing.assert_allclose(p.sum(axis=1), np.ones(10), atol=1e-12)
        # Shift invariance: softmax(x + c) == softmax(x)
        np.testing.assert_allclose(softmax(x + 123.4), p, atol=1e-12)

    def test_determinism_and_golden_fixture(self) -> None:
        s1 = deterministic_sample(4, seed=42)
        s2 = deterministic_sample(4, seed=42)
        np.testing.assert_array_equal(s1, s2)
        # Golden fixture regression check (first element pinned within tolerance)
        np.testing.assert_allclose(s1[0], 0.30471708, rtol=1e-6, atol=1e-6)


suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMLPipeline)
result = unittest.TextTestRunner(verbosity=0).run(suite)
assert result.wasSuccessful() and result.testsRun == 3
print(f"tests_run={result.testsRun}, failures={len(result.failures)}, errors={len(result.errors)}, ok={result.wasSuccessful()}")
```

## Best practices

- Test **failure paths explicitly**: empty arrays, all-NaN columns, unseen categorical levels, duplicate primary keys, and zero-variance constant features.
- Include a **leakage canary test**: verify pipeline accuracy on shuffled random labels collapses to chance (~50% binary AUC), and check train/test entity IDs have zero intersection.
- Separate unit/contract tests (`< 5s` total) so they run on every pull request without friction.
- Use `tempfile.TemporaryDirectory()` for any I/O serialization tests so suites leave zero stray files in the repo.

## Common mistakes

- **Mocking out the actual transformation under test**: Achieves high line coverage while failing to catch real shape or math bugs.
- **Testing only happy-path clean data**: Production outages almost always come from nulls, schema drift, ties, or empty batches.
- **Overfitting golden fixtures blindly**: Updating expected golden numbers whenever a test fails without verifying *why* outputs shifted defeats regression protection.
- **Sharing mutable global RNG state across tests**: Causes test outcomes to depend on execution order.

## Evaluation and validation

- Measure both **behavioral/invariant coverage** (contract violations caught, edge cases tested) and fast runtime budget.
- Inject deliberate synthetic bugs (mutation sanity check—e.g., flip a sign or drop NaN check) to confirm the test suite actually fails.
- Pair unit/contract tests with live monitoring once deployed, because unit tests cannot detect future real-world distribution drift.

## Computational considerations

- Keep fixture tensors small (tens to hundreds of rows) so entire unit suites finish in under 2 seconds on CPU.
- Run parameterized edge-case tests in CI using matrix jobs only where platform or dependency versions truly differ.

## References

- [pytest Documentation](https://docs.pytest.org/en/stable/) — stable snapshot; accessed 2026-12-22.

## Related entries

- `se-python-ds-packaging`
- `se-git-cicd-reproducible-builds`
- `se-debugging-ml-data-pipelines`
- `de-quality-governance`
- `ml-leakage-pipelines`
