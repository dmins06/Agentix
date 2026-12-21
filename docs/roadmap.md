# Roadmap

## Phase 1 — Foundation (completed)

Preserved workflow v1.2, separate skill contracts, architecture/guides, manual lifecycle checkpoints, templates, self-applied map and ten original scaffold regression tests. No automatic FlowMap synchronization or live Antigravity integration was delivered.

## Phase 2 — Data Science and AI Knowledge Library

| Milestone | Status | Scope and next acceptance gate |
| --- | --- | --- |
| 2.1 Knowledge architecture | Completed | Full intended taxonomy, metadata/schema/template, source policy, retrieval design and generated coverage |
| 2.2 Catalog and search | Completed | Deterministic generation, lexical filters/ranking, selective loading, output budgets, validation and tests |
| Representative seeds | Completed, narrow coverage | Six source-checked entries; examples are not runtime-tested recipes |
| 2.3 Mathematics and statistics | Completed within foundation scope | 20 source-checked entries, numerical examples, relevance gate and comparative retrieval evaluation |
| 2.4 ML and Deep Learning | Completed within foundation scope | 30 reviewed entries, CPU/CUDA examples, preserved-baseline retrieval comparison and manual maps |
| 2.5 Specialized AI | Planned; recommended next | RL, CV, NLP and Time Series; expand beyond the three representative seeds |
| 2.6 Data infrastructure | Planned | Data engineering, databases, big data/distributed systems and cloud; close SQL coverage gap |
| 2.7 Generative AI and agents | Planned | Generative AI, LLMs, retrieval architectures, agents, MCP and context engineering content |
| 2.8 Production AI | Planned | MLOps/LLMOps, optimization and HPC; close serving/monitoring coverage gap |
| 2.9 Research and advanced topics | Planned | Scientific computing, responsible AI and specialized domains |
| 2.10 Evaluation | Planned beyond initial smoke run | Independent knowledge/source audit, held-out retrieval sets, task correctness and controlled agent comparison |

The [coverage tracker](../skills/agentix-knowledge/COVERAGE.md) is generated from actual entries. Taxonomy topics and zero counts describe intended coverage, not implemented lessons. Each future milestone should begin with a real use case and a small verified addition rather than bulk document generation.

The current [retrieval benchmark](evaluation/phase-2.4-retrieval.md) tests local ranking, context bytes and approximate tokens only. It does not complete Phase 2.10.

## Phase 3 — FlowMap automation (planned)

Define freshness semantics against real Git baselines, then implement incremental detection for committed, staged, unstaged and untracked additions, modifications, renames and removals. Test unborn repositories, missing baselines and inconsistent mappings. Architectural interpretation still requires review.

## Phase 4 — Runtime integration (planned)

Verify skill discovery and explicit lifecycle use in Antigravity. Recover real tasks across sessions, test interactions and measure outcomes against a documented baseline before adding further automation or dependencies.
