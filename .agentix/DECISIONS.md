

## ADR-014 — Phase 2.6 Data Infrastructure execution tiers and graduated gaps

Date: 2026-12-21 · Status: implemented in Phase 2.6.

Cover Data Engineering (+8), Databases & Advanced SQL (+6), Big Data (+4), Distributed Systems (+5) and Cloud Computing & Cross-Cloud (+7) with 30 cohesive entries (119 verified total, 0 drafts). Execute real SQL on SQLite 3.50.4, real Parquet/Arrow on PyArrow 26.0.1, and real YAML validation on PyYAML 6.0.3 without installing Docker, Java, Terraform, kubectl, DuckDB or PySpark. Label all Spark/Kafka/Flink/Hadoop/Raft/Saga/circuit-breaker examples explicitly as local deterministic simulations and all Dockerfile/K8s/Terraform/IAM checks as static validators (never deploying billable cloud resources). Former Phase 2.2/2.3/2.5 coverage-gap assertions for SQL query optimization, Kubernetes readiness/autoscaling, and vector-database selection graduated to covered topics in Phase 2.6; test gap lists were updated to remaining genuine gaps without modifying the lexical matcher.

## ADR-015 — Phase 2.7 GenAI/Agent knowledge, architecture protection and evolution roadmap

Date: 2026-12-22 · Status: implemented in Phase 2.7.

Add 26 source-verified entries across generative-ai (4), llm-agents (19) and responsible-ai (3), reaching 145 verified entries and 0 drafts. Protect Agentix stable architecture: do not replace search.py, do not add a mandatory vector database or external LLM API, and keep experimental BM25+RRF, context-budget, agent/MCP simulations and safety fixtures strictly isolated. Record Adopt/Prototype/Defer/Reject architecture proposals in docs/architecture/agentix-evolution-proposals.md for future approved phases.

## ADR-016 — Phase 2.8–2.10 completion, multi-agent execution and graduated MLOps gaps

Date: 2026-12-22 · Status: implemented in Phases 2.8–2.10.

Use native Antigravity subagents (`invoke_subagent`) with bounded parallelism across strictly disjoint directories for Wave 1 (4 `knowledge-author` workers + 1 independent read-only `research` QA auditor), while Lead Agent exclusively owns shared catalog builds, serialized RTX 3050 CUDA runs, integration tests, evaluations, and FlowMap synchronization. Add 42 source-verified entries (18 Phase 2.8 + 24 Phase 2.9 → 187 verified total, 0 drafts, 37/44 taxonomy nodes populated). Graduate former MLOps gap queries (`Deploy and monitor an ML model`, `Monitor production model errors`) from `test_relevance.py` negative assertions to positive `mlops` assertions, replacing them with genuine uncovered queries (iOS SwiftUI Metal shader, BGP Anycast routing). Gate `test_cuda_*` methods in `test_phase_2_8.py` behind `AGENTIX_DEVICE=cuda` so standard CPU discovery runs with zero skips. Keep FlowMap manual and defer Phase 3 FlowMap automation to the next milestone.
