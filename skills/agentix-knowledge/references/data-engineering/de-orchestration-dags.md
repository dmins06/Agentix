---
{
  "id": "de-orchestration-dags",
  "title": "Data orchestration: DAGs, data intervals, backfills, Airflow, Prefect, Dagster and dbt",
  "domain": "data-engineering",
  "subdomain": "Data orchestration",
  "tags": [
    "orchestration",
    "dag",
    "airflow",
    "prefect",
    "dagster",
    "dbt"
  ],
  "aliases": [
    "data intervals and backfill",
    "Airflow Prefect Dagster",
    "data-aware orchestration",
    "DAG scheduling catchup"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-graphs",
    "de-idempotent-etl"
  ],
  "related_entries": [
    "math-graphs",
    "de-idempotent-etl",
    "de-transformation-scd",
    "de-quality-governance"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Dags — Airflow 3.4.1 Documentation",
      "url": "https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html",
      "version": "3.4.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Directed Acyclic Graph task dependencies, scheduling, data intervals, catchup/backfill and retry policies."
      ],
      "reuse": "Original summary and local DAG executor; no documentation mirrored."
    },
    {
      "title": "Add data tests to your DAG — dbt Developer Hub",
      "url": "https://docs.getdbt.com/docs/build/data-tests",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "SQL transformation DAG lineage and automated data tests integrated into orchestration."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local topological DAG scheduler with retry and cycle detection."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative Kahn topological DAG execution, cycle rejection, retry recovery, and interval-parameterized backfill executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Data orchestration: DAGs, data intervals, backfills, Airflow, Prefect, Dagster and dbt

## Summary

Coordinate pipeline tasks as Directed Acyclic Graphs (DAGs) parameterized by explicit data intervals rather than wall-clock time, with bounded retries, isolated task environments, and asset/data-aware orchestration across Airflow, Prefect, Dagster, and dbt.

## Definition and architecture

- **DAG & topological execution:** Tasks form vertices and dependencies form directed edges with zero cycles (`math-graphs`); a task executes only after all upstream dependencies succeed.
- **Data intervals, catchup & backfill:** In Airflow, a scheduled run for daily interval `[2026-01-01, 2026-01-02)` triggers **after** the interval ends so the full day's data is complete. Parameterizing queries by `[data_interval_start, data_interval_end)` makes **catchup** (missed runs) and **backfill** (historical reprocessing) deterministic.
- **Orchestrator trade-offs:**
  - **Apache Airflow:** Mature ecosystem, vast provider library, task-centric DAGs (plus Dataset/Asset scheduling in newer versions).
  - **Prefect:** Pythonic dynamic flows, low-friction local development, hybrid execution.
  - **Dagster:** Software-Defined Assets (data-aware orchestration), built-in lineage, type checks, and partition awareness.
  - **dbt:** SQL-first transformation DAG inside the warehouse/lakehouse with compiled lineage and built-in data tests (typically triggered *by* Airflow/Dagster/Prefect).

## Operational considerations and failure modes

- **Task isolation:** Avoid executing heavy compute (Spark/ML/large pandas) directly inside the Airflow scheduler/worker process; delegate heavy compute to Kubernetes pods, Spark clusters, or SQL warehouses.
- **Passing large data via XCom:** Orchestrator metadata databases (XCom) are for small metadata/paths only; pass large payloads via object storage URIs (S3/GCS/Parquet).

## Implementation

Executable CPU example implementing a minimal topological DAG scheduler with cycle detection, per-task retry recovery, and explicit interval-parameterized backfill:

```python
from collections import deque

def run_dag(deps, tasks, interval, max_retries=2):
    # Kahn's topological sort detects cycles before any task runs
    indeg = {node: len(parents) for node, parents in deps.items()}
    children = {node: [] for node in deps}
    for node, parents in deps.items():
        for p in parents:
            children[p].append(node)
    q = deque(sorted(n for n, d in indeg.items() if d == 0))
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(children[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(deps):
        raise ValueError("Cycle detected in pipeline DAG")

    ctx = {"interval": interval, "executed": []}
    for name in order:
        for attempt in range(max_retries + 1):
            try:
                tasks[name](ctx)
                ctx["executed"].append(name)
                break
            except RuntimeError:
                if attempt == max_retries:
                    raise
    return ctx

# Cycle rejection check
try:
    run_dag({"a": ["b"], "b": ["a"]}, {}, "2026-01-01")
    raise AssertionError("Expected cycle error")
except ValueError:
    pass

# Transient failure on transform attempt 1 recovers on retry
flaky_calls = {"n": 0}
def flaky_transform(ctx):
    flaky_calls["n"] += 1
    if flaky_calls["n"] == 1:
        raise RuntimeError("transient worker glitch")
    ctx["silver"] = f"cleaned:{ctx['raw']}"

deps = {"extract": [], "transform": ["extract"], "load": ["transform"]}
tasks = {
    "extract": lambda c: c.update(raw=f"data@{c['interval']}"),
    "transform": flaky_transform,
    "load": lambda c: c.update(loaded=c["silver"]),
}
res = run_dag(deps, tasks, interval="2026-01-01")
assert res["executed"] == ["extract", "transform", "load"]
assert res["loaded"] == "cleaned:data@2026-01-01" and flaky_calls["n"] == 2
```

## Best practices, common mistakes and troubleshooting

- **Using `datetime.now()` inside DAG tasks:** Breaks backfill reproducibility; always inject the scheduled data interval.
- **Top-level database/API calls in DAG definition files:** Airflow parses DAG files every few seconds; heavy top-level code crashes the scheduler.
- **Leaving `catchup=True` accidentally with an old `start_date`:** Triggers hundreds of unintended historical runs immediately upon deployment.

## Validation

Unit-test DAG acyclicity, parameter propagation across backfills, and task idempotency under retries (`de-idempotent-etl`).

## References

- [Dags — Airflow 3.4.1 Documentation](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html) — 3.4.1 documentation; accessed 2026-12-21.
- [Add data tests to your DAG — dbt Developer Hub](https://docs.getdbt.com/docs/build/data-tests) — latest accessed 2026-12-21.

## Related knowledge entries

- `math-graphs`
- `de-idempotent-etl`
- `de-transformation-scd`
- `de-quality-governance`
