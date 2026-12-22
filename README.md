# Agentix

**P07 · AI Agent Skills & Knowledge-Augmented Development Framework**

Author: **Diminn** · Target platform: **Antigravity**

Agentix combines development instructions, reusable technical knowledge and a project map so an AI agent can recover context and find relevant evidence before exploring a repository. Its objectives are reliable implementation, selective retrieval, continuity between sessions and efficient context use. End-to-end improvements have not been established by an agent comparison.

## Current status

**Phase 5 — Context Recovery Engine is implemented.** Agentix connects the preserved **Diminn Development Workflow v1.2**, **187 verified knowledge entries (0 drafts across 37/44 taxonomy nodes)**, the **Phase 3 FlowMap Automation Engine** (`skills/agentix-flowmap/scripts/flowmap.py`), the **Phase 4 Workflow Integration layer** (`python3 -m integration.cli`), and the **Phase 5 Context Recovery Engine** (`integration/recovery/` — `version 0.5.0`, 10 pure-stdlib modules: session memory, `fcntl.flock`-guarded chained checkpoints, zero-LLM compaction, snapshot-aware invalidation, 11-category conflict detection, portable cross-agent handoffs, and 15-step read-only interrupted-task recovery). See the [Phase 5 report](docs/phase-5-report.md), [Context Recovery guide](docs/guides/context-recovery.md), [Session Handoff guide](docs/guides/session-handoff.md), [Phase 4 report](docs/phase-4-report.md), and [Phase 3 report](docs/phase-3-report.md).

The imported **Diminn Development Workflow v1.2** remains unchanged. See the [import record](docs/architecture/workflow-import.md). Live MCP attachment (`mcp` SDK absent) and Codex/Claude Code/Gemini CLI runtime validation remain unverified (Phase 7 planned).

## Architecture

```mermaid
flowchart TD
    W[diminn-workflow: lifecycle orchestrator]
    K[agentix-knowledge: local retrieval]
    F[agentix-flowmap: context and maps]
    E[Taxonomy and source-grounded entries]
    C[Generated catalog index and coverage]
    S[Filtered ranked selective search]
    P[Project-local .agentix map]
    W --> K
    W -->|Explicit checkpoints| F
    E -->|Validate and index| C
    K --> S
    S --> C
    F --> P
```

| Skill | Responsibility | Implemented capability |
| --- | --- | --- |
| [diminn-workflow](skills/diminn-workflow/SKILL.md) | Lifecycle, tests, review, Git and documentation | Preserved upstream workflow |
| [agentix-knowledge](skills/agentix-knowledge/SKILL.md) | Selective technical retrieval | Taxonomy/schema, deterministic indexing, validation, ranked CLI search and 145 verified entries |
| [agentix-flowmap](skills/agentix-flowmap/SKILL.md) | Project context and session continuity | Manual checkpoints, templates and self-applied maps |

The workflow coordinates explicit checkpoints; no independent background execution is assumed. Source files remain authoritative. See [architecture](docs/architecture/overview.md), [knowledge design](docs/architecture/knowledge-library.md) and [lifecycle](docs/architecture/lifecycle.md).

## Repository layout

```text
Agentix/
├── README.md, AI_USAGE.md, CONTRIBUTING.md, CHANGELOG.md
├── skills/
│   ├── diminn-workflow/       # Preserved v1.2
│   ├── agentix-knowledge/     # Taxonomy, schema, entries, catalog and search
│   └── agentix-flowmap/       # Map contract and templates
├── docs/                     # Architecture, guides, evaluations and roadmap
├── scripts/                  # Scaffold validation and retrieval benchmarking
├── tests/                    # Knowledge, numerical and integration tests
└── .agentix/                 # Context, state, file map, decisions and flows
```

## Getting started

Use the [installation guide](docs/guides/installation.md) for manual skill installation. Python 3.10+ and Git are sufficient for retrieval and static validation; no paid APIs, accounts or environment variables are required. Foundation tests use `requirements-numerical.txt`; ML/DL examples additionally use `requirements-ml.txt` in an approved project environment. CPU execution remains supported; CUDA is optional. See the ML/DL guide for the tested environment and driver setup. Python 3.13.15 is the executed interpreter. Original seed examples remain unexecuted.

Start project work at [.agentix/INDEX.md](.agentix/INDEX.md). Start knowledge retrieval with the [knowledge index](skills/agentix-knowledge/INDEX.md) and [coverage tracker](skills/agentix-knowledge/COVERAGE.md).

```sh
python3 skills/agentix-knowledge/scripts/validate.py
python3 skills/agentix-knowledge/scripts/search.py "CNN PyTorch GPU"
python3 skills/agentix-knowledge/scripts/search.py "PPO" --domain reinforcement-learning --top-k 3
python3 skills/agentix-knowledge/scripts/search.py "forecasting" --section implementation
python3 skills/agentix-knowledge/scripts/search.py "ETL" --format json --budget 4096
```

Search supports domain/tag/status/exact-version filters, aliases, stable ranking, metadata/summary/section/full loading, JSON and rendered-byte budgets. Default search includes verified entries only. Token counts are approximate. See the [search guide](docs/guides/knowledge-search.md) for no-result behavior, freshness boundaries and authoring.

## Validation and evaluation

```sh
python3 scripts/validate_scaffold.py
python3 skills/agentix-knowledge/scripts/index.py --check
python3 skills/agentix-knowledge/scripts/validate.py
python3 -m unittest discover -s tests/knowledge -v
python3 -m unittest discover -s tests/integration -v
# With the optional numerical dependencies installed:
AGENTIX_DEVICE=cpu scripts/ml_python.sh -m unittest discover -s tests/numerical -v
```

The [validation guide](docs/guides/validation.md) defines each check's scope. The [Phase 2.4 retrieval evaluation](docs/evaluation/phase-2.4-retrieval.md) isolates catalog growth with an unchanged matcher and reports legacy, foundation and new ML/DL queries. These are declared-query measurements, not independent held-out judgments or proof of agent task correctness or token savings. Full Mermaid rendering and live Antigravity integration remain untested.

## Roadmap

1. **Foundation — delivered:** preserved workflow, scaffold and manual FlowMap lifecycle.
2. **Phase 2.1–2.2 — delivered:** knowledge architecture, catalog/search/validation, six verified seeds and retrieval smoke evaluation.
3. **Phase 2.3 — delivered:** mathematics/statistics, representative numerical checks and retrieval relevance evaluation.
4. **Phase 2.4 — implemented:** Machine Learning & Deep Learning foundations, CPU/CUDA checks and comparative retrieval evaluation.
5. **Phase 2.5–2.9 — planned:** Specialized AI next, then infrastructure, production and research content.
5. **Phase 2.10 — planned:** comprehensive quality/source audit and controlled agent-with/without-retrieval evaluation.
6. **FlowMap automation — planned:** Git-aware freshness detection and incremental synchronization.

See the [roadmap](docs/roadmap.md) and [handoff](.agentix/HANDOFF.md) for remaining work.

## Ownership and limitations

Diminn owns direction and acceptance. [AI_USAGE.md](AI_USAGE.md) records AI assistance and actual checks; [CONTRIBUTING.md](CONTRIBUTING.md) defines contribution practices.

The 56 entries are a foundation, not a comprehensive knowledge library. Search is lexical, can return partial matches, and checks exact version labels rather than compatibility ranges. Catalog validation cannot prove factual correctness; source checking and future verified promotion require review. No license has been selected or added.

Phase 2.4 validation: 104 standard tests passed (42 knowledge, 12 integration, 50 numerical), plus 11 DL examples on CUDA. [Device results](docs/evaluation/phase-2.4-device-results.json) are microbenchmarks; [retrieval results](docs/evaluation/phase-2.4-retrieval.md) retain known lexical limitations. Next milestone: Phase 2.5 Specialized AI.
