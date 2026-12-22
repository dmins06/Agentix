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
| 2.5 Specialized AI | Completed | 33 source-verified entries across CV, NLP (incl. Vietnamese), RL and Time Series; 142 CPU tests + 21 CUDA executions |
| 2.6 Data infrastructure | Completed | 30 source-verified entries across DE, Databases/SQLite, Big Data/Distributed Systems and Cloud; SQL/Parquet/pipeline benchmarks |
| 2.7 Generative AI and agents | Completed | 26 source-verified entries across GenAI, LLMs, RAG, PEFT, Agents, MCP, Context/Memory and Safety; 210 CPU tests + 29 CUDA executions; evolution proposals |
| 2.8 Production AI | Completed | 18 source-verified entries across MLOps/LLMOps, Model Optimization and HPC; RTX 3050 pruning/quant/distill/AMP benchmarks; graduated MLOps gap queries |
| 2.9 Research and advanced topics | Completed | 24 source-verified entries across Research, Scientific Computing, Visualization, all 12 `specialized/*` sub-domains, Business Analytics/Uplift and 4 SE domains |
| 2.10 Evaluation | Completed (repo-authored labels) | Independent read-only QA audit (6 fixes), 145-vs-187 retrieval eval (56/56 Top-1, 6/6 gaps rejected), context efficiency, perf scaling and 9/9 safety checks |

The [coverage tracker](../skills/agentix-knowledge/COVERAGE.md) is generated from actual entries (**187 verified, 0 drafts across 37/44 taxonomy nodes**). Taxonomy topics and remaining zero-count umbrella/non-DS-SE nodes describe intended coverage, not implemented lessons. Each future milestone should begin with a real use case and a small verified addition rather than bulk document generation.

The [Phase 2.10 evaluation](phase-2.10-report.md) completes Phase 2 using repository-authored labels; independent human review and controlled end-to-end agent experiments remain future work.

## Phase 3 — FlowMap automation (recommended next)

Define freshness semantics against real Git baselines, then implement incremental detection for committed, staged, unstaged and untracked additions, modifications, renames and removals. Test unborn repositories, missing baselines and inconsistent mappings. Architectural interpretation still requires review.

## Phase 4 — Runtime integration (planned)

Verify skill discovery and explicit lifecycle use in Antigravity. Recover real tasks across sessions, test interactions and measure outcomes against a documented baseline before adding further automation or dependencies.
