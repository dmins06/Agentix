# AI usage

| Date | AI Tool | Task | AI Contribution | Human Review | Validation Status |
| --- | --- | --- | --- | --- | --- |
| 2026-12-20 | OpenAI Codex, GPT-6 | P07 Phase 1 initialization | Inspected repository and installed workflow; preserved import; authored scaffold, skill instructions, templates, project map, documentation and static validator/tests | Pending Diminn review; Diminn supplied the project brief and constraints | Static validator passed; 10 regression tests passed; all 3 skills passed metadata validation; import preservation and initial-diff checks passed |
| 2026-12-20 | OpenAI Codex, GPT-6 | P07 Phase 2.1–2.2 knowledge architecture and search | Verified Phase 1; authored taxonomy/schema/template, catalog/search/validation, six primary-source seeds, tests, retrieval evaluation, maps and synchronized docs | Human review pending; Diminn explicitly requested the six verified seeds; no future promotion approval inferred | 28 knowledge tests and 12 integration tests passed; catalog/entry validation passed; retrieval-only benchmark executed |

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
