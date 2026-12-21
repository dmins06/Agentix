# AI usage

| Date | AI Tool | Task | AI Contribution | Human Review | Validation Status |
| --- | --- | --- | --- | --- | --- |
| 2026-12-20 | OpenAI Codex, GPT-6 | P07 Phase 1 initialization | Inspected repository and installed workflow; preserved import; authored scaffold, skill instructions, templates, project map, documentation and static validator/tests | Approved by Diminn (2026-12-21); Diminn supplied the project brief and constraints | Static validator passed; 10 regression tests passed; all 3 skills passed metadata validation; import preservation and initial-diff checks passed |
| 2026-12-20 | OpenAI Codex, GPT-6 | P07 Phase 2.1–2.2 knowledge architecture and search | Verified Phase 1; authored taxonomy/schema/template, catalog/search/validation, six primary-source seeds, tests, retrieval evaluation, maps and synchronized docs | Approved by Diminn (2026-12-21); Diminn explicitly requested and approved the six verified seeds | 28 knowledge tests and 12 integration tests passed; catalog/entry validation passed; retrieval-only benchmark executed |
| 2026-12-20 | OpenAI Codex, GPT-6 | P07 Phase 2.3 foundation and retrieval relevance | Authored 20 mathematics/statistics entries, numerical checks, relevance gate, benchmark comparison, source ledger and manual maps | Approved by Diminn (2026-12-21) | 36 knowledge, 12 integration and 20 numerical tests passed; final artifact checks recorded in Phase 2.3 evidence |
| 2026-12-21 | OpenAI Codex, GPT-6 | Phase 2.4 ML/DL foundation and requested CUDA execution | Authored 30 entries, examples, source ledger, comparison/device runners, tests and manual maps; installed approved project dependencies | Approved by Diminn (2026-12-21); user approved CPU installation then requested GPU | 104 standard tests and 11 CUDA example executions passed; raw evidence records scope and limitations |
| 2026-12-21 | Antigravity Gemini Neon | Phase 2.5 Specialized AI (CV, NLP, RL, Time Series) | Authored 33 entries (10 CV, 8 NLP incl. Vietnamese, 8 RL, 7 TS), CPU/CUDA numerical tests, 56-vs-89 retrieval comparison with MRR, synchronized GPU inference microbenchmarks, source ledger, manual FlowMap sync and Phase 2.5 report | Approved by Diminn (2026-12-21); no package installs, no global edits | 142 CPU tests (47 knowledge + 12 integration + 83 numerical) and 21 CUDA executions passed; 0 failures, 0 skips |
| 2026-12-21 | Antigravity Gemini Neon | Phase 2.6 Data Engineering, Databases, Big Data, Distributed Systems & Cloud | Authored 30 entries (8 DE, 6 DB/SQL, 4 Big Data, 5 Distributed Systems, 7 Cloud/Cross-Cloud), SQLite/PyArrow/simulation/static-IaC tests, failure injection, 50k-row SQL/Parquet/pipeline perf benchmarks, 89-vs-119 retrieval comparison, source ledger, FlowMap sync and Phase 2.6 report | Approved by Diminn (2026-12-21); no package installs, no live cloud deployments | 179 CPU tests (52 knowledge + 12 integration + 115 numerical/SQL/data-infra) and 21 CUDA executions passed; 0 failures, 0 skips |

The imported workflow was authored before this session; no authorship of that existing content is claimed. The original repository file was identical to the global installation and was relocated without content changes. The global skill was not modified.

Diminn remains responsible for project direction, acceptance, licensing and commit/push approval. Phase 2 delivers local knowledge search; automatic FlowMap synchronization and live Antigravity invocation remain unverified. The explicit seed request authorizes those six promotions, not human review of their final content or automatic future promotion.

Phase 1 validation record:

- `python3 scripts/validate_scaffold.py` — passed required paths, local links, heading anchors, strict JSON, metadata, file mappings, basic Mermaid structure and whitespace checks.
- `python3 -m unittest discover -s tests/integration -v` — all 10 tests passed on Python 3.13.15.
- Skill-creator's local `quick_validate.py` — passed for all three skills. This was an environment-provided check, not a new project dependency.
- Complete workflow file-set/content comparison and recorded SHA-256 comparison — passed; global and imported copies remain unchanged.
- `git diff --check`, plus `git diff --cached --check` using an isolated temporary index containing all 52 candidate files — passed after correcting README whitespace. The real index was not modified.
- Targeted credential-pattern scan of all candidate files — no findings; content review found no credentials. This is not a comprehensive secret-detection guarantee.
- Manual review — checked architecture against actual folders, lifecycle relationships, mapped paths, planned/implemented claims, and all authored content.

Skipped/unverified: full Mermaid rendering (no renderer installed), live Antigravity discovery/invocation, automatic map freshness, runtime engines and performance benchmarks. Python 3.10 compatibility is intended but only Python 3.13.15 was exercised. See the [validation guide](docs/guides/validation.md) for supported checks and boundaries.

Phase 2 validation record:

- Re-ran the Phase 1 scaffold validator and ten original tests before editing; verified the workflow digest and global byte-for-byte equality.
- `python3 -m unittest discover -s tests/knowledge -v` — 28 tests passed, covering metadata, catalog staleness, filters/ranking, selective reads, budgets, deterministic behavior and benchmark metric definitions.
- `python3 -m unittest discover -s tests/integration -v` — 12 tests passed, including all ten original tests and two real-library CLI integration tests.
- `python3 skills/agentix-knowledge/scripts/validate.py` and `index.py --check` — passed entry, schema/template, domain hierarchy, relationships and generated-artifact consistency checks.
- Reviewed accessible official documentation, original research preprints and maintainer source for six seeds. Entry metadata records claim support and actual access dates; example execution is explicitly unverified.
- `python3 scripts/benchmark_knowledge.py --output docs/evaluation/retrieval-results.json` — executed ten retrieval-only scenarios. See [results and limitations](docs/evaluation/knowledge-retrieval.md); no full agent comparison, task execution or token-savings claim.
- Corrected two reproduced issues: function words causing spurious retrieval, and malformed catalog domain parents causing an unhandled error. Regression tests passed after fixes.
- Final static validation and updated knowledge-skill metadata validation passed. Rechecked the complete global/imported workflow contents and benchmark catalog/engine digests.
- Reviewed all 94 candidate files using an isolated Git index: initial-diff whitespace checks passed, common credential patterns had no findings, and the real index remained unchanged. The targeted scan is not a comprehensive secret-detection guarantee.

No global skill modifications, new runtime dependencies, license selection, commit or push occurred. Source reuse terms are recorded conservatively; no books, papers or documentation sites were mirrored. Python 3.13.15 is the tested interpreter. Human acceptance, external-library examples, full Mermaid rendering and live Antigravity integration remain pending.

Phase 2.3 validation record:

- Recovered the real clean baseline commit `bd37e2a`, correcting stale unborn-branch map claims. All 40 baseline tests passed before edits.
- Completed batches A–G with source review, representative numerical execution, metadata/catalog checks, title retrieval and manual map checkpoints. Added 20 entries; total verified count is 26, with zero drafts.
- Reviewed 76 source records across 74 URLs; [source ledger](docs/evaluation/foundation-source-review.json) records exact scopes. No content promotion is based solely on metadata or passing examples.
- Executed the authored examples on Python 3.13.15, NumPy 2.5.1 and SciPy 1.18.0. Packages were already installed; retrieval acquired no dependencies. Original six seed snippets remain unexecuted.
- Reproduced summary-only model-monitoring false positives, added a topical-evidence gate and preserved baseline regressions. Synthetic unrelated-topic fixtures exercise matching independently of seed vocabulary.
- Executed six comparative reports at 20 repeats per query: original/revised matchers, original/expanded catalogs and declared legacy/foundation scenarios. [Results](docs/evaluation/phase-2.3-retrieval.md) include MAP/mAP ambiguity and broad-query budget limits. No human-held-out relevance labels or end-to-end agent savings experiment exists.
- Final test, artifact and workflow preservation results are in [validation evidence](docs/evaluation/phase-2.3-validation.json). Full Mermaid rendering, version matrix and live Antigravity integration remain unverified.

No global workflow change, license change, real-index staging, commit or push occurred during Phase 2.3. Human acceptance remains pending.

Phase 2.4 evidence is recorded in the [final report](docs/phase-2.4-report.md), [source ledger](docs/evaluation/phase-2.4-sources.json), [runtime inventory](docs/evaluation/phase-2.4-runtime.json) and [validation record](docs/evaluation/phase-2.4-validation.json). Baseline 68 tests were reproduced before content work. Sequential batches preserve the original 26 entries and uncommitted work. The first integration copy attempted to copy the new environment and was interrupted; the fixture now shares the validator exclusion set, and all regressions pass. Two interrupted CUDA wheel downloads were replaced by checksum-verified range downloads from official package URLs. No dataset download, global workflow edit, system driver change, real-index staging, reset, commit or push occurred. Retrieval judgments are implementation-authored; original seed snippets and controlled agent savings remain untested.

Phase 2.5 evidence is recorded in the [Phase 2.5 report](docs/phase-2.5-report.md), [source ledger](docs/evaluation/phase-2.5-sources.json), [56-vs-89 retrieval results](docs/evaluation/phase-2.5-results.json) and [GPU inference results](docs/evaluation/phase-2.5-gpu-results.json). Baseline 104 CPU tests and 11 CUDA executions were verified before edits. Added 33 source-verified entries across Computer Vision (10), NLP (8, including Vietnamese NLP), Reinforcement Learning (8) and Time Series (7), bringing the library to 89 verified entries and 0 drafts. OpenCV, TorchVision and Gymnasium were not installed; examples use existing NumPy, SciPy, scikit-learn, statsmodels, pandas and project-local PyTorch 2.9.1+cu128. `docs.opencv.org` returned HTTP 403 and was substituted with verified accessible SciPy, TorchVision 0.29 and arXiv sources.

Phase 2.6 evidence is recorded in the [Phase 2.6 report](docs/phase-2.6-report.md), [source ledger](docs/evaluation/phase-2.6-sources.json), [50k-row performance benchmarks](docs/evaluation/phase-2.6-perf-results.json) and [89-vs-119 retrieval results](docs/evaluation/phase-2.6-retrieval-results.json). Added 30 source-verified entries across Data Engineering (8), Databases & Advanced SQL (6), Big Data (4), Distributed Systems (5) and Cloud Computing & Cross-Cloud (7), bringing the library to 119 verified entries and 0 drafts, with 179 passing CPU tests and 21 preserved CUDA executions.

Human review update (2026-12-21): Diminn reviewed and approved Phases 1 through 2.6 recorded above.
