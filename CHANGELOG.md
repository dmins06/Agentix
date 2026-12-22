# Changelog

## Unreleased

### Phase 2.8–2.10 (Phase 2 Completion)

- **Phase 2.8 (+18 verified entries):** Added MLOps & LLMOps (`mlops/`, 8), Model Optimization (`model-optimization/`, 5), and High Performance Computing (`high-performance-computing/`, 5), with real FastAPI 0.165.0 validation, CPU/CUDA test suite (`18 CPU + 6 CUDA`), and RTX 3050 benchmarks (`docs/evaluation/phase-2.8-performance-results.json`: dense vs 70% masked pruning, INT8 per-channel vs per-tensor RMSE, distillation, FP32 vs FP16 AMP `2.10×`, NumPy `48.6×`).
- **Phase 2.9 (+24 verified entries):** Populated `research` (5), `data-visualization` (2), all 12 `specialized/*` sub-domains (12), `data-science` (+1), and 4 SE priority domains (`programming`, `testing`, `devops`, `troubleshooting`) with 24 passing CPU examples.
- **Phase 2.10 (Final Audit & Evaluation):** Independent read-only QA audit (`PASS WITH NOTES`; 6 surgical defects resolved), unified 145-vs-187 retrieval eval (`56/56 Top-1, MRR 1.000, nDCG@3 0.9716, 6/6 unsupported gaps rejected`), context efficiency (`99.26%` FlowMap read-volume reduction vs 336 repo files), performance scaling (`17.71 ms` in-process median), and 9/9 targeted safety checks.
- Catalog now holds **187 verified entries, 0 drafts** across **37/44 taxonomy nodes** (`catalog.json` SHA-256 `378143592dca734e7dd7cda9df45cd3579dc00a53d98ef66fb61af3ff633e012`). Preserved all 145 prior entries, `search.py`, schema, taxonomy, and workflow v1.2 unchanged.

### Phase 2.7

- Added 26 source-verified entries across Generative AI (+4), LLMs/Retrieval/RAG/Fine-Tuning/Agents/MCP/Context/Memory (+19), and Responsible AI/Evaluation/Safety (+3); total 145 verified entries, 0 drafts.
- Added 26 executable examples (8 new CUDA-capable PyTorch fixtures → 29 total CUDA executions) plus 12 controlled benign agent-safety fixtures (210 passing CPU tests, 0 failures, 0 skips).
- Added Section 19 context-efficiency benchmarks (A–E: selective retrieval, isolated experimental BM25+RRF, deduplication/budgeting, FlowMap context recovery, handoff compaction), 119-vs-145 retrieval comparison with MRR & nDCG@3, and Agentix self-application evolution proposals (`docs/architecture/agentix-evolution-proposals.md`).
- Preserved all 119 prior entries, stable lexical matcher, schema, taxonomy, and workflow v1.2 unchanged; synchronized manual FlowMap and Phase 2.7 report.

### Phase 2.6

- Added 30 source-verified Data Infrastructure entries across Data Engineering (+8, incl. Fuel Price/Drone/E-commerce case studies), Databases & Advanced SQL (+6), Big Data (+4), Distributed Systems (+5) and Cloud Computing & Cross-Cloud (+7); total 119 verified entries, 0 drafts.
- Added 30 executable local SQLite 3.50.4, PyArrow 26.0.1 Parquet, pipeline, distributed simulation, and static Dockerfile/Kubernetes/Terraform/IAM examples plus 2 controlled failure-injection tests (179 passing CPU tests, 21 CUDA executions preserved).
- Added 50,000-row SQL (502× covering index), processing, CSV/JSONL/Parquet storage, and pipeline throughput benchmarks plus 89-vs-119 retrieval comparison with MRR.
- Preserved all 89 prior entries, lexical matcher, schema, taxonomy, and workflow v1.2 unchanged; synchronized manual FlowMap and Phase 2.6 report.

### Phase 2.5

- Added 33 source-verified Specialized AI entries across Computer Vision (+10), Natural Language Processing (+8, including Vietnamese NLP), Reinforcement Learning (+8) and Time Series (+7); total 89 verified entries, 0 drafts.
- Added 33 executable numerical examples (83 total CPU numerical tests) and 10 additional CUDA-capable PyTorch examples (21 total CUDA executions on RTX 3050).
- Added Specialized AI retrieval scenarios (dev/held-out/ambiguous/unsupported), contract tests, 56-vs-89 catalog comparison with MRR, and synchronized CPU vs CUDA CV/NLP/TS inference microbenchmarks.
- Preserved all 56 prior entries, the lexical matcher, schema, taxonomy, and workflow v1.2 unchanged. Synchronized manual FlowMap maps and Phase 2.5 report.

### Phase 2.4

- Added 30 source-reviewed ML/DL entries and explicit CPU numerical examples; total 56 verified, zero drafts.
- Added six real-library retrieval contracts, preserved-baseline catalog comparison, natural-language/ambiguity/budget probes and runtime/source evidence.
- Installed user-approved project-local PyTorch, then switched to CUDA on request; checked 11 DL examples on RTX 3050 and measured transfer-inclusive timing.
- Excluded the optional ML environment from Git and scaffold test copies. Matcher, schema, taxonomy, original 26 entries and workflow v1.2 are unchanged.
- Synchronized manual maps and documented limitations, inventory and Phase 2.5 handoff.

### Phase 2.3

- Added 20 source-checked mathematics/statistics entries across seven batches and explicit coverage/depth gaps.
- Executed 20 numerical examples with NumPy/SciPy as optional test-only dependencies; retrieval remains standard-library-only.
- Added a topical-evidence gate for multiword search and independent-vocabulary regression fixtures.
- Added 24 foundation retrieval scenarios and reproducible old/new matcher and catalog comparisons with explicit precision, recall, unsupported-query false-positive rate and context metrics.
- Synchronized manual maps against the actual existing baseline commit `bd37e2a`; no commit or push performed in this phase.

### Phase 2.1–2.2

- Added the complete intended taxonomy with 44 nodes across 23 requested groups, retaining existing reference domains.
- Added a metadata schema, draft template, source verification/promotion policy and generated coverage tracking.
- Implemented deterministic catalog generation, validation, ranked local search, exact version filters, selective section loading and UTF-8 output budgets with approximate token counts.
- Added six source-checked seeds across Deep Learning, RL, CV, Time Series, Data Engineering and Cloud Computing.
- Added knowledge tests, CLI integration tests and reproducible retrieval-only evaluation across ten scenarios, including explicit content gaps and false positives.
- Synchronized project maps and added retrieval, ingestion, catalog, source verification, search and context recovery diagrams.

At the Phase 2.1–2.2 checkpoint, Phase 2.3–2.10 content expansion/full evaluation, automatic FlowMap synchronization and live platform integration remain planned. No dependencies, license, commit or push were added.

### Phase 1 foundation

- Phase 1 Agentix scaffold and manual three-skill lifecycle contract.
- Unmodified import of Diminn Development Workflow v1.2.
- Knowledge skill instructions, domain index and reference contribution contract.
- FlowMap skill instructions, reusable templates and metadata contract.
- Agentix's own architecture, file map, state, decisions and session handoff.
- Installation, usage, validation and roadmap documentation.
- Standard-library scaffold validator and focused regression tests.

At the end of Phase 1, knowledge search, automatic mapping/synchronization and runtime integration were planned. Knowledge search is now delivered by Phase 2.1–2.2 above. No release, commit, push, or license selection is implied by these entries.
