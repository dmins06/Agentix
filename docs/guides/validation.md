# Scaffold validation

Run from the repository root:

```sh
python3 scripts/validate_scaffold.py
python3 skills/agentix-knowledge/scripts/validate.py
python3 skills/agentix-knowledge/scripts/index.py --check
python3 -m unittest discover -s tests/knowledge -v
python3 -m unittest discover -s tests/integration -v
git diff --check
git status --short
```

The validator checks required scaffold paths, local inline Markdown links and heading fragments, strict JSON syntax, simple skill frontmatter, project-map paths and module dependencies, state fields, and basic Mermaid structure. It verifies this repository's small YAML subset (plain single-line `name` and `description` strings), not arbitrary YAML. Markdown uses inline links, ATX headings, and fenced code blocks; reference-style links, raw HTML links and complex nested link syntax are outside this checker. External URLs are not fetched.

The file map deliberately lists meaningful files rather than `.gitkeep` markers or every file on disk. Template maps have no fabricated source paths. Mermaid checks require `flowchart TD` and known node references; they do not replace a Mermaid parser or visual rendering. Manually review diagram relationships against actual folders and lifecycle instructions. No Mermaid renderer is bundled.

The original ten scaffold tests exercise rejection of broken links, bad JSON, invalid skill metadata, unsafe or missing mapped paths, invalid dependencies and undeclared diagram nodes. Knowledge tests cover entry/catalog validation, ranking and filters, selective loading, stale content, deterministic behavior, context budgets and benchmark metrics. Integration tests also exercise the real seed library through its CLI. Only the FlowMap engine test directory remains reserved.

Knowledge metadata uses JSON-compatible frontmatter and a declarative JSON Schema subset implemented with the standard library. Unknown schema keywords fail closed; this is not a general JSON Schema validator. Knowledge validation compares generated artifacts and checks local evidence fields but cannot establish factual truth, live source freshness, licensing or approval authenticity. Review those explicitly. Section/full retrieval checks selected-body digests; metadata/summary search uses the validated catalog snapshot.

The current repository has baseline commit `bd37e2a`. Ordinary `git diff` still does not include new untracked files. Inspect them directly, use the validator's whitespace checks, and optionally use an isolated temporary Git index to review a candidate staged diff without changing the real index. Never report an empty diff as proof that untracked content was reviewed.

For import preservation, compare the complete imported file set and file contents with the global source if that installation is available. The recorded digest is in [the import record](../architecture/workflow-import.md). Review tracked candidates for accidental credentials; ignore rules alone do not prove the absence of secrets.

The [retrieval evaluation](../evaluation/knowledge-retrieval.md) reports actual local ranking/context measurements. These checks do not establish end-to-end task correctness, automatic FlowMap freshness, live Antigravity integration or agent token savings. Seed implementation examples were source-checked but not executed with their external libraries.

## Numerical foundation and retrieval comparisons

The numerical suite is separate from search regressions:

```sh
# Optional: install into your chosen virtual environment if needed.
python3 -m pip install -r requirements-numerical.txt
python3 -m unittest discover -s tests/numerical -v
python3 scripts/compare_retrieval.py
```

No packages were installed during Phase 2.3; the recorded versions were already available. Numerical tests execute the single Python block in each authored mathematics/statistics entry and fail if dependencies are absent. They do not execute remotely retrieved references. Checks include known solutions, reconstruction identities, independent quadrature, distribution moments and finite-difference comparisons with explicit tolerances. They do not prove every claim or validate a real application.

The comparison runner exports the specified local baseline library into a temporary directory, checks that the common parser is identical, and applies both search versions with the same metrics. It preserves the real Git index and historical report. Source URLs and mathematical assumptions still require substantive review.

## Phase 2.4 CPU and CUDA validation

The standard regression commands remain unchanged. The optional numerical suite now executes 50 authored examples; use `AGENTIX_DEVICE=cpu scripts/ml_python.sh -m unittest discover -s tests/numerical -v` after the approved environment setup. The numerical test manifest is an explicit local allowlist, not retrieved external code. No dependencies are silently skipped. `.venv-ml` is excluded from static validation and isolated scaffold copies.

The [ML/DL guide](machine-learning-deep-learning.md) provides the explicit CUDA subset and synchronized device benchmark commands. `python3 scripts/compare_ml_dl.py` reconstructs the preserved uncommitted Phase 2.3 catalog, checks entry/parser/matcher digests and compares identical legacy/foundation queries and budgets. Its new-query baseline labels are intersected with available IDs and identified in raw evidence; those coverage denominators differ. See the [final validation evidence](../evaluation/phase-2.4-validation.json).
