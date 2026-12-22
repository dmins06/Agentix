---
{
  "id": "se-debugging-ml-data-pipelines",
  "title": "Debugging ML and data pipelines: triage loop, silent bugs, bisect, and tracebacks",
  "domain": "troubleshooting",
  "subdomain": "Root-cause analysis for data and ML failures",
  "tags": [
    "debugging",
    "troubleshooting",
    "ml-pipelines",
    "git-bisect",
    "silent-bugs",
    "root-cause-analysis"
  ],
  "aliases": [
    "reproduce-diagnose-isolate-fix loop",
    "silent ML bug triage",
    "shape NaN dtype debugging"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "se-testing-data-ml-systems",
    "ml-leakage-pipelines",
    "reading Python tracebacks and logs"
  ],
  "related_entries": [
    "se-testing-data-ml-systems",
    "se-python-ds-packaging",
    "se-git-cicd-reproducible-builds",
    "dl-training-diagnostics",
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
      "title": "Git Reference Documentation (git bisect)",
      "url": "https://git-scm.com/docs",
      "version": "Official docs snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents binary-search commit isolation via git bisect to pinpoint the exact revision introducing a regression."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "pytest Documentation",
      "url": "https://docs.pytest.org/en/stable/",
      "version": "stable snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Covers turning minimal failing reproducers into permanent automated regression tests."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1; demonstrates diagnostic stage auditing, broadcasting/NaN/dtype triage, and binary-search regression isolation."
  ],
  "verification_notes": "Git and pytest documentation URLs verified HTTP 200 on 2026-12-22. Pipeline stage auditor catching silent broadcasting/NaN/dtype/leakage bugs and binary-search bisect simulation executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Debugging ML and data pipelines: triage loop, silent bugs, bisect, and tracebacks

## Summary

Debugging ML and data pipelines requires a disciplined reproduce-diagnose-isolate-fix loop using minimal reproducers, systematic stage assertions for silent shape, NaN, dtype, and leakage bugs, binary-search regression isolation (`git bisect`), and structured traceback/log inspection.

## Definition

Unlike crash bugs that raise clear stack traces, **silent ML bugs** run cleanly to completion while producing degraded, biased, or subtly wrong outputs—for example, accidental NumPy broadcasting `(n, 1) + (n,) -> (n, n)`, integer truncation during assignment, unaligned join keys dropping half a cohort, or train/test leakage inflating validation scores.

The **structured debugging loop** proceeds in four gates:
1. **Reproduce**: Capture the smallest deterministic input, seed, config, and environment that reliably exhibits the symptom (**minimal reproducer**).
2. **Diagnose**: Read the full traceback bottom-up (root exception first, then call frame entering user code) and inspect structured stage telemetry (shapes, dtypes, null/Inf counts, min/mean/max, row counts before/after joins).
3. **Isolate**: Narrow the fault via **binary search**—either bisecting pipeline stages/data batches or running `git bisect` across commit history ($O(\log N)$ steps).
4. **Fix & lock in**: Patch the root cause (not a downstream symptom), convert the minimal reproducer into a permanent regression test, and verify the exact failing scenario now passes.

## Mechanism

High-signal triage checks common failure classes in order of frequency:
- **Shape & broadcasting bugs**: Unintended `(N,)` vs `(N, 1)` operations silently expand memory and corrupt loss averages.
- **NaN / Inf propagation**: A single `0/0`, `log(0)`, or `exp(1000)` poisons downstream batch means, gradients, or metrics.
- **Dtype coercion**: Assigning floats (`0.7`) into an `int64` array silently truncates to `0`; uint8 subtraction (`np.uint8(2) - np.uint8(5)`) wraps around to `253`.
- **Join & split integrity**: One-to-many accidental joins explode row counts; unaligned index sorting mispairs features `X` with labels `y`; future timestamps leak into training features.
- **Seed & determinism drift**: Check whether instability persists across fixed seeds before tuning hyperparameters.

When regressions appear between two known commits (`good` vs `bad`), **`git bisect`** performs binary search over the DAG, executing a minimal pass/fail check script at each midpoint to identify the exact offending commit in $\lceil \log_2 K \rceil$ runs.

## When to use

- Training loss diverges to `NaN`, plateaus near random chance, or yields suspiciously near-perfect validation metrics.
- ETL row counts drop/explode unexpectedly, schema mismatches appear in production, or an upgrade breaks numeric parity.

## When not to use

- Guessing multiple hyperparameter/code changes simultaneously without first establishing a reproducible baseline (masks which change fixed or hid the bug).
- Disabling warnings/NaN checks or dropping failing rows blindly to "make the job green."

## Implementation

The CPU script demonstrates (1) a reusable stage-audit helper that detects silent broadcasting, NaN/Inf contamination, silent integer truncation, and train/test ID leakage; (2) a minimal simulation of binary-search regression isolation (`git bisect` logic) finding the first bad commit across 16 revisions in at most 4 probes; and (3) clean traceback summarization extracting the root exception message and deepest user frame.

```python
import traceback
import numpy as np


def audit_array(name: str, arr: np.ndarray, expected_shape: tuple[int, ...], expected_kind: str = "f") -> list[str]:
    issues: list[str] = []
    if arr.shape != expected_shape:
        issues.append(f"{name}: shape mismatch {arr.shape} != {expected_shape}")
    if arr.dtype.kind != expected_kind:
        issues.append(f"{name}: dtype kind {arr.dtype.kind!r} != {expected_kind!r} (dtype={arr.dtype})")
    if expected_kind == "f":
        n_bad = int(np.sum(~np.isfinite(arr)))
        if n_bad > 0:
            issues.append(f"{name}: contains {n_bad} NaN/Inf values")
    return issues


def check_split_leakage(train_ids: set[int], val_ids: set[int]) -> list[str]:
    overlap = train_ids & val_ids
    return [f"leakage: {len(overlap)} overlapping entity IDs"] if overlap else []


def bisect_first_bad(commits: list[str], is_bad_fn) -> tuple[str, int]:
    lo, hi = 0, len(commits) - 1
    probes = 0
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if is_bad_fn(mid):
            hi = mid
        else:
            lo = mid + 1
    return commits[lo], probes


# 1. Catch silent broadcasting bug: (4, 1) - (4,) -> (4, 4) instead of (4, 1)
y_true = np.array([[1.0], [2.0], [3.0], [4.0]])
y_pred_bad = np.array([1.1, 1.9, 3.2, 3.8])  # forgot keepdims / reshape
err_bad = y_true - y_pred_bad
issues_broadcast = audit_array("residual", err_bad, expected_shape=(4, 1))
assert len(issues_broadcast) == 1 and "shape mismatch (4, 4)" in issues_broadcast[0]

# 2. Catch NaN and wrong dtype
probs_int = np.array([0, 1, 0], dtype=np.int64)
assert audit_array("probs", probs_int, (3,), expected_kind="f")
arr_nan = np.array([0.2, np.nan, 0.8])
assert audit_array("scores", arr_nan, (3,), expected_kind="f")

# 3. Catch entity overlap leakage
assert check_split_leakage({1, 2, 3}, {3, 4, 5})
assert check_split_leakage({1, 2}, {3, 4}) == []

# 4. Binary-search commit bisect (find exact bad commit in <= 4 probes for 16 commits)
commits = [f"c{i:02d}" for i in range(16)]
first_bad, n_probes = bisect_first_bad(commits, lambda idx: idx >= 11)
assert first_bad == "c11" and n_probes <= 4

# 5. Structured traceback extraction
try:
    _ = {"a": 1}["missing_key"]
except KeyError as exc:
    tb_lines = traceback.format_exception_only(type(exc), exc)
    root_msg = tb_lines[-1].strip()
assert root_msg == "KeyError: 'missing_key'"

print(
    f"broadcast_caught=True, leak_caught=True, bisect={first_bad} in {n_probes} probes, root={root_msg}"
)
```

## Best practices

- Shrink failing data down to 5-20 synthetic rows (or a single mini-batch to overfit in deep learning—if a model cannot memorize 1 batch, suspect a bug before data quality).
- Log concise stage checkpoints (`step`, `rows_in`, `rows_out`, `null_pct`, `shape`, `dtype`, `elapsed_ms`) using structured JSON or key-value logs.
- Change **one hypothesis at a time** and keep a written lab note of ruled-out causes so you do not re-test dead ends.
- Save every hard-won minimal reproducer directly into the repository's unit/regression test suite.

## Common mistakes

- **Reading only the top line of a Python traceback**: The root cause and exact offending expression sit at the **bottom**, while top frames show entrypoint wrappers.
- **Debugging on full multi-GB datasets directly**: Slows iteration cycles from seconds to hours; isolate on a tiny deterministic slice first.
- **Assuming clean exceptions mean bug-free ML**: Broadcasting, index misalignment, inverted labels, and leakage all finish with exit code `0`.
- **Applying defensive `.fillna(0)` or `np.nan_to_num()` blindly**: Hides upstream sensor/join failures instead of fixing their root cause.

## Evaluation and validation

- Confirm the fix against both (a) the exact original failing reproducer and (b) broader unit/contract tests so no adjacent regression slips in.
- Run a baseline sanity check (random labels -> chance score; single-batch overfit -> near-zero loss) after major pipeline rewrites.
- Verify no leftover debug breakpoints, hardcoded temp overrides, or verbose dump prints remain before closing the fix.

## Computational considerations

- Stage audits (`shape`, `dtype`, `np.isfinite().all()`) are lightweight $O(n)$ vectorized scans adding negligible runtime on typical tabular batches; sample or aggregate per chunk for streaming pipelines.
- Binary-search bisection cuts debugging iterations exponentially: finding one bad commit among 1,024 revisions requires at most 10 checks.

## References

- [Git Reference Documentation (git bisect)](https://git-scm.com/docs) — snapshot; accessed 2026-12-22.
- [pytest Documentation](https://docs.pytest.org/en/stable/) — snapshot; accessed 2026-12-22.

## Related entries

- `se-testing-data-ml-systems`
- `se-python-ds-packaging`
- `se-git-cicd-reproducible-builds`
- `dl-training-diagnostics`
- `ml-leakage-pipelines`
