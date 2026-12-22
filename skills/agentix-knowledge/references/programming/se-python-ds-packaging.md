---
{
  "id": "se-python-ds-packaging",
  "title": "Python data science packaging: pyproject.toml, typing, dataclasses, and modular design",
  "domain": "programming",
  "subdomain": "Software engineering for data and ML codebases",
  "tags": [
    "python",
    "packaging",
    "pyproject-toml",
    "type-hints",
    "dataclasses",
    "clean-architecture"
  ],
  "aliases": [
    "PEP 621 pyproject.toml",
    "modular ML package layout",
    "deterministic config loading"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "basic Python functions and modules",
    "virtual environment concepts",
    "file I/O and serialization basics"
  ],
  "related_entries": [
    "se-testing-data-ml-systems",
    "se-git-cicd-reproducible-builds",
    "se-debugging-ml-data-pipelines",
    "mlops-lifecycle-governance"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Writing your pyproject.toml — Python Packaging User Guide",
      "url": "https://packaging.python.org/en/latest/guides/writing-pyproject-toml/",
      "version": "latest snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Specifies standard pyproject.toml sections ([build-system], [project], dependencies, optional-dependencies, tool configuration) for reproducible Python packaging."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library only (dataclasses, pathlib, tomllib, typing)."
  ],
  "verification_notes": "Python Packaging User Guide verified HTTP 200 on 2026-12-22. Standard-library tomllib pyproject.toml parsing, immutable dataclass config validation, modular I/O-transform-model separation, and explicit exception hygiene executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Python data science packaging: pyproject.toml, typing, dataclasses, and modular design

## Summary

Maintainable data science repositories graduate from ad-hoc notebooks into installable Python packages defined by `pyproject.toml`, isolated virtual environments, explicit type hints, frozen dataclasses for validated configuration, clean separation of I/O, transformation, and modeling, and disciplined exception handling.

## Definition

A **reproducible Python package** declares its build backend, runtime metadata, dependency bounds, and optional developer tooling inside a single root **`pyproject.toml`** file (PEP 517/518/621). Adopting a `src/` layout (`src/<pkg>/`) prevents accidentally importing an uninstalled working directory instead of the installed package inside an isolated **virtual environment** (`.venv/`).

## Mechanism

Separating a data/ML pipeline into cohesive layers keeps logic testable and reusable across notebooks, CLI scripts, and APIs:
1. **Configuration**: Immutable `@dataclass(frozen=True)` schemas parsed from TOML/JSON/YAML with explicit defaults and validation at startup (fail fast before expensive compute).
2. **I/O layer**: Reads/writes files, databases, or APIs with explicit encodings and paths—no business logic mixed in.
3. **Pure transform layer**: Deterministic functions mapping typed inputs to typed outputs with zero hidden global state or side effects.
4. **Model/evaluation layer**: Fits, predicts, and scores using injected random seeds (`seed: int`) and validated hyperparameters.
5. **Exception hygiene**: Catch narrow specific exceptions (`FileNotFoundError`, `ValueError`, `KeyError`), enrich context with `raise ... from err`, and never silence failures with bare `except:` blocks.

## When to use

- Code moves beyond one-off exploration into recurring jobs, shared team libraries, or production training/inference pipelines.
- Multiple contributors or CI runners must install identical package versions without `sys.path` hacks.

## When not to use

- Quick 20-line throwaway scratch analysis whose results will not be rerun or shared (though still prefer pinning a virtual environment).
- Prematurely introducing deep inheritance hierarchies or micro-packages before real module boundaries emerge.

## Implementation

The self-contained Python 3.13 stdlib example parses an embedded `pyproject.toml` manifest via `tomllib`, validates an immutable typed pipeline config dataclass, demonstrates clean separation of transform/model logic with fixed seed determinism, and verifies explicit error chaining via custom domain exceptions.

```python
from dataclasses import dataclass
import tomllib


class ConfigError(ValueError):
    """Raised when pipeline configuration fails validation."""


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    seed: int
    train_frac: float
    learning_rate: float

    def __post_init__(self) -> None:
        if not (0.0 < self.train_frac < 1.0):
            raise ConfigError(f"train_frac must be in (0, 1), got {self.train_frac}")
        if self.learning_rate <= 0.0:
            raise ConfigError(f"learning_rate must be positive, got {self.learning_rate}")


def load_project_meta(pyproject_text: str) -> tuple[str, list[str]]:
    data = tomllib.loads(pyproject_text)
    project = data["project"]
    return str(project["name"]), list(project.get("dependencies", []))


def standardize_column(values: list[float]) -> tuple[list[float], float, float]:
    if not values:
        raise ValueError("Cannot standardize empty sequence")
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = var ** 0.5
    if std == 0.0:
        return [0.0 for _ in values], mean, 0.0
    return [(v - mean) / std for v in values], mean, std


def parse_config(raw: dict[str, object]) -> PipelineConfig:
    try:
        return PipelineConfig(
            name=str(raw["name"]),
            seed=int(raw["seed"]),
            train_frac=float(raw["train_frac"]),
            learning_rate=float(raw["learning_rate"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid pipeline config: {raw}") from exc


SAMPLE_PYPROJECT = """
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "agentix-demo-pipeline"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=2.0", "scikit-learn>=1.5"]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.6"]
"""

pkg_name, deps = load_project_meta(SAMPLE_PYPROJECT)
assert pkg_name == "agentix-demo-pipeline" and len(deps) == 2

cfg = parse_config({"name": "baseline", "seed": 42, "train_frac": 0.8, "learning_rate": 0.01})
scaled, mu, sigma = standardize_column([2.0, 4.0, 6.0])
assert abs(mu - 4.0) < 1e-12 and abs(sum(scaled)) < 1e-12

try:
    parse_config({"name": "bad", "seed": 42, "train_frac": 1.5, "learning_rate": 0.01})
    raise AssertionError("Expected ConfigError")
except ConfigError:
    bad_caught = True

assert bad_caught
print(f"pkg={pkg_name}, deps={len(deps)}, cfg_seed={cfg.seed}, mu={mu:.1f}, sigma={sigma:.3f}, validated=True")
```

## Best practices

- Keep notebooks thin: import reusable functions from the installed package (`pip install -e ".[dev]"` inside your venv) rather than copy-pasting blocks across notebooks.
- Annotate public function signatures with modern Python type hints (`list[float]`, `dict[str, object]`, `float | None`) and run a static checker (`mypy` or `pyright`) in CI.
- Pin exact tested environment versions via lockfiles for reproducible production deployments while keeping looser ranges in library `pyproject.toml`.
- Keep all config parsing, logging setup, and filesystem paths at the CLI/entrypoint boundary, leaving core math pure and side-effect-free.

## Common mistakes

- **Mutating global config dicts mid-run**: Makes experiments impossible to reproduce and breaks concurrent tests (use `frozen=True` dataclasses).
- **Swallowing exceptions (`except Exception: pass`)**: Masks corrupt data rows, missing keys, or silent NaN explosions until downstream metrics collapse.
- **Hardcoding machine-specific absolute paths**: Breaks portability across teammates, containers, and CI runners.
- **Installing into system Python**: Causes version conflicts across projects; always isolate per-project virtual environments.

## Evaluation and validation

- Verify clean installation in a fresh virtual environment without leftover caches or implicit `PYTHONPATH` overrides.
- Validate config parsers with both valid manifests and malformed edge cases (missing keys, out-of-range floats, wrong types).
- Confirm pure transformation functions return identical outputs across repeated deterministic runs.

## Computational considerations

- Dataclass instantiation and `tomllib` config parsing execute in microseconds—negligible overhead compared to data loading or model fitting.
- Avoiding heavy top-level imports (lazy-loading optional ML dependencies inside entrypoints) keeps CLI startup fast and lightweight.

## References

- [Writing your pyproject.toml — Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) — latest snapshot; accessed 2026-12-22.

## Related entries

- `se-testing-data-ml-systems`
- `se-git-cicd-reproducible-builds`
- `se-debugging-ml-data-pipelines`
- `mlops-lifecycle-governance`
