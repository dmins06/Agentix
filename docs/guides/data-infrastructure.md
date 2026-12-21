# Data infrastructure knowledge coverage (Phase 2.6)

This guide indexes the 30 source-verified entries added in Phase 2.6 across Data Engineering (+8, 9 total), Databases & Advanced SQL (+6, 6 total), Big Data & Distributed Systems (+9, 9 total), and Cloud Computing & Cross-Cloud (+7, 8 total).

## Data Engineering (`data-engineering`)

| Entry ID | Focus | Execution evidence |
| --- | --- | --- |
| `de-foundations-architecture` | Lifecycle, OLTP vs OLAP, batch vs stream, ETL vs ELT, data contracts | CPU contract validator |
| `de-ingestion-reliability` | Incremental/CDC, cursor pagination, 429/500 backoff, checkpoints, DLQ | CPU + SQLite 3.50.4 |
| `de-transformation-scd` | Idempotent transforms, schema evolution, late data, SCD Types 1 & 2 | CPU + SQLite 3.50.4 |
| `de-dimensional-modeling` | Star/Snowflake schema, fact grain, surrogate keys, snapshots, Data Vault | CPU + SQLite 3.50.4 |
| `de-lakehouse-formats` | Warehouse vs lake vs lakehouse, Medallion, Iceberg/Delta/Parquet, compaction | CPU + PyArrow 26.0.1 |
| `de-orchestration-dags` | DAGs, data intervals, backfill/catchup, Airflow/Prefect/Dagster/dbt | CPU topological DAG runner |
| `de-quality-governance` | 6 quality dimensions, dbt tests/GE, lineage, observability, PII privacy | CPU quality gate |
| `de-case-studies-pipelines` | Case Studies A (Fuel Price), B (Drone Telemetry), C (E-commerce WH) | CPU + SQLite 3.50.4 |
| `de-idempotent-etl` *(preserved seed)* | Retry-safe Airflow ETL tasks | Source-checked only |

## Databases & Advanced SQL (`database`)

| Entry ID | Focus | Execution evidence |
| --- | --- | --- |
| `db-relational-foundations` | Keys, constraints, 1NF–BCNF, views/mat-views, triggers, ACID | SQLite 3.50.4 executed |
| `db-advanced-sql` | JOINs, Recursive CTEs, window frames, Top-N, sessions, cohorts, UPSERT, JSON | SQLite 3.50.4 executed |
| `db-query-optimization` | `EXPLAIN`/`ANALYZE`, scans, join algos, B-tree/composite/covering indexes, N+1 | SQLite 3.50.4 executed |
| `db-transactions-concurrency` | Isolation levels, MVCC, write skew, OCC vs locking, deadlocks, WAL | SQLite 3.50.4 WAL + OCC |
| `db-engine-selection` | PostgreSQL, MySQL, SQLite, DuckDB, ClickHouse, MongoDB, Redis, Cassandra, ES, Neo4j, Vector | CPU selection matrix |
| `db-operations-security` | Expand-contract migrations, pooling, PITR, replicas, sharding, SQLi defense | SQLite 3.50.4 executed |

## Big Data & Distributed Systems (`big-data`)

| Entry ID | Focus | Execution evidence |
| --- | --- | --- |
| `bd-foundations-hadoop` | 3Vs, scaling, locality, data skew, Hadoop/HDFS/MapReduce/YARN/Hive | Local Python simulation |
| `bd-apache-spark` | Driver/Executors, Catalyst/AQE, shuffles, broadcast, skew salting, streaming | Local Python simulation |
| `bd-apache-kafka` | Brokers/partitions/groups/offsets/lag, compaction, EOS boundaries, DLT | Local Python simulation |
| `bd-stream-processing-flink` | Event time, watermarks, tumbling/sliding/session windows, checkpoints, late events | Local Python simulation |
| `ds-foundations-consistency` | Partial failures, linearizability/causal/eventual, CAP/PACELC, quorums, version vectors | Local Python simulation |
| `ds-coordination-consensus` | Raft/Paxos, leader election, ZooKeeper, leases + fencing tokens, Lamport clocks | Local Python simulation |
| `ds-distributed-transactions` | 2PC limits, Saga compensation, Transactional Outbox + CDC, idempotent consumers | SQLite 3.50.4 + simulation |
| `ds-event-driven-architecture` | Queues vs pub-sub, Event Sourcing, CQRS, schema compatibility, poison DLQ | Local Python simulation |
| `ds-resilience-patterns` | Timeouts, backoff + jitter, circuit breakers, bulkheads, rate limits, RTO/RPO | Local Python simulation |

## Cloud Computing & Cross-Cloud (`cloud-computing`)

| Entry ID | Focus | Execution evidence |
| --- | --- | --- |
| `cloud-fundamentals-networking` | IaaS/PaaS/SaaS, regions/AZs, shared responsibility, VPC/subnets/NAT/endpoints | Static Python `ipaddress` check |
| `cloud-containers-kubernetes` | Dockerfiles/Compose, K8s Pods/Deployments/StatefulSets/HPA/probes, serverless | Static Dockerfile + PyYAML check |
| `cloud-aws-data-engineering` | S3, EC2, Lambda, Glue, Athena, Redshift, RDS, DynamoDB, EMR, Kinesis, MSK, MWAA | Local S3 prefix/lifecycle check |
| `cloud-gcp-azure-data` | GCS, BigQuery, Pub/Sub, Dataflow, Dataproc, Composer, Dataplex; ADLS, ADF, Fabric/Synapse | Static BigQuery hygiene check |
| `cloud-iac-terraform` | Declarative IaC, Terraform remote state/locking, modules, drift, plan vs apply | Static HCL + drift-diff check |
| `cloud-security-finops` | IAM least privilege, workload identity, KMS, audit logs, FinOps & hypothetical cost | Static IAM linter + cost check |
| `cloud-cross-cloud-patterns` | 14-capability AWS/GCP/Azure mapping + Case Study D portable data platform | Static capability/portability check |
| `cloud-architecture-review` *(preserved seed)* | Google Cloud Well-Architected 6-pillar review dimensions | Source-checked only |
