

## ADR-014 — Phase 2.6 Data Infrastructure execution tiers and graduated gaps

Date: 2026-12-21 · Status: implemented in Phase 2.6.

Cover Data Engineering (+8), Databases & Advanced SQL (+6), Big Data (+4), Distributed Systems (+5) and Cloud Computing & Cross-Cloud (+7) with 30 cohesive entries (119 verified total, 0 drafts). Execute real SQL on SQLite 3.50.4, real Parquet/Arrow on PyArrow 26.0.1, and real YAML validation on PyYAML 6.0.3 without installing Docker, Java, Terraform, kubectl, DuckDB or PySpark. Label all Spark/Kafka/Flink/Hadoop/Raft/Saga/circuit-breaker examples explicitly as local deterministic simulations and all Dockerfile/K8s/Terraform/IAM checks as static validators (never deploying billable cloud resources). Former Phase 2.2/2.3/2.5 coverage-gap assertions for SQL query optimization, Kubernetes readiness/autoscaling, and vector-database selection graduated to covered topics in Phase 2.6; test gap lists were updated to remaining genuine gaps without modifying the lexical matcher.
