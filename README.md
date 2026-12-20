# Agentix

**P07 · AI Agent Skills & Knowledge-Augmented Development Framework**

Author: **Diminn** · Target platform: **Antigravity**

Agentix combines development instructions, reusable technical knowledge and a project map so an AI agent can recover context and find relevant evidence before exploring a repository. Its objectives are reliable implementation, selective retrieval, continuity between sessions and efficient context use. End-to-end improvements have not been established by an agent comparison.

## Current status

**Phase 2.1–2.2 — Knowledge architecture, catalog and local search are implemented.** The library has six source-checked seed entries across Deep Learning, Reinforcement Learning, Computer Vision, Time Series, Data Engineering and Cloud Computing. Its taxonomy covers all 23 requested groups through 44 domain nodes; most intended content remains planned.

The imported **Diminn Development Workflow v1.2** remains unchanged. See the [import record](docs/architecture/workflow-import.md). FlowMap synchronization is still manual, and live Antigravity invocation is unverified.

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
| [agentix-knowledge](skills/agentix-knowledge/SKILL.md) | Selective technical retrieval | Taxonomy/schema, deterministic indexing, validation, ranked CLI search and six seeds |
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
├── tests/                    # Knowledge and integration tests
└── .agentix/                 # Context, state, file map, decisions and flows
```

## Getting started

Use the [installation guide](docs/guides/installation.md) for manual skill installation. Python 3.10+ and Git are sufficient for repository tooling; no packages, paid APIs, accounts or environment variables are required. Seed examples describe external technologies but do not install or run them.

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
```

The [validation guide](docs/guides/validation.md) defines each check's scope. The [retrieval evaluation](docs/evaluation/knowledge-retrieval.md) reports actual results for ten scenarios, including coverage gaps and false-positive matches. It is an in-sample retrieval smoke benchmark, not proof of agent task correctness or token savings. Full Mermaid rendering and live Antigravity integration remain untested.

## Roadmap

1. **Foundation — delivered:** preserved workflow, scaffold and manual FlowMap lifecycle.
2. **Phase 2.1–2.2 — delivered:** knowledge architecture, catalog/search/validation, six verified seeds and retrieval smoke evaluation.
3. **Phase 2.3–2.9 — planned:** foundational mathematics/statistics and progressively broader AI, infrastructure, production and research content.
4. **Phase 2.10 — planned:** comprehensive quality/source audit and controlled agent-with/without-retrieval evaluation.
5. **FlowMap automation — planned:** Git-aware freshness detection and incremental synchronization.

See the [roadmap](docs/roadmap.md) and [handoff](.agentix/HANDOFF.md) for remaining work.

## Ownership and limitations

Diminn owns direction and acceptance. [AI_USAGE.md](AI_USAGE.md) records AI assistance and actual checks; [CONTRIBUTING.md](CONTRIBUTING.md) defines contribution practices.

Six seeds do not constitute a comprehensive knowledge library. Search is lexical, can return partial matches, and checks exact version labels rather than compatibility ranges. Catalog validation cannot prove factual correctness; source checking and future verified promotion require review. No license has been selected or added.
