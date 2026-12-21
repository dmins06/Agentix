#!/usr/bin/env python3
"""Reproducible local SQL, data processing, storage-format (CSV/JSON/Parquet) and pipeline benchmarks."""
import argparse
import csv
import json
import platform
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def bench(fn, warmups=2, repeats=5):
    for _ in range(warmups):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)
    return {'median_ms': round(statistics.median(times), 3),
            'min_ms': round(min(times), 3),
            'max_ms': round(max(times), 3)}, res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows', type=int, default=50000)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--output', type=Path, default=Path('docs/evaluation/phase-2.6-perf-results.json'))
    args = p.parse_args()

    rng = np.random.default_rng(26)
    n = args.rows
    ids = np.arange(1, n + 1, dtype=np.int64)
    custs = rng.integers(1, 500, size=n, dtype=np.int64)
    statuses = np.where(ids % 10 == 0, 'open', 'closed')
    amounts = np.round(rng.uniform(5.0, 500.0, size=n), 2)
    df = pd.DataFrame({'id': ids, 'cust_id': custs, 'status': statuses, 'amount': amounts})

    # 1. SQL Benchmark (SQLite 3.50.4): Non-indexed vs Covering Index
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, cust_id INTEGER, status TEXT, amount REAL)')
    conn.executemany('INSERT INTO orders VALUES (?, ?, ?, ?)', zip(ids.tolist(), custs.tolist(), statuses.tolist(), amounts.tolist()))
    sql_q = "SELECT SUM(amount), COUNT(*) FROM orders WHERE cust_id = 42 AND status = 'open'"
    plan_no_idx = ' '.join(r[3] for r in conn.execute('EXPLAIN QUERY PLAN ' + sql_q).fetchall())
    no_idx_stats, res_no_idx = bench(lambda: conn.execute(sql_q).fetchone(), repeats=args.repeats)

    conn.execute('CREATE INDEX idx_orders_cov ON orders(cust_id, status, amount)')
    conn.execute('ANALYZE')
    plan_idx = ' '.join(r[3] for r in conn.execute('EXPLAIN QUERY PLAN ' + sql_q).fetchall())
    idx_stats, res_idx = bench(lambda: conn.execute(sql_q).fetchone(), repeats=args.repeats)
    assert res_no_idx == res_idx

    # 2. Data Processing Benchmark: Python row-by-row vs NumPy/pandas vectorized vs SQLite SQL
    py_rows = list(zip(custs.tolist(), amounts.tolist()))
    def proc_row_by_row():
        acc = {}
        for c, a in py_rows:
            acc[c] = acc.get(c, 0.0) + a
        return acc
    def proc_vectorized():
        return df.groupby('cust_id', sort=False)['amount'].sum().to_dict()
    def proc_sql():
        return dict(conn.execute('SELECT cust_id, SUM(amount) FROM orders GROUP BY cust_id').fetchall())

    row_stats, r1 = bench(proc_row_by_row, repeats=args.repeats)
    vec_stats, r2 = bench(proc_vectorized, repeats=args.repeats)
    sql_agg_stats, r3 = bench(proc_sql, repeats=args.repeats)
    assert np.allclose([r1[k] for k in sorted(r1)], [r2[k] for k in sorted(r2)])
    assert np.allclose([r1[k] for k in sorted(r1)], [r3[k] for k in sorted(r3)])

    # 3. Storage Format Benchmark: CSV vs JSONL vs Snappy Parquet (PyArrow 26.0.1)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        csv_p, json_p, pq_p = tmp_p / 'data.csv', tmp_p / 'data.jsonl', tmp_p / 'data.parquet'

        csv_w, _ = bench(lambda: df.to_csv(csv_p, index=False), warmups=1, repeats=3)
        json_w, _ = bench(lambda: df.to_json(json_p, orient='records', lines=True), warmups=1, repeats=3)
        pq_w, _ = bench(lambda: pq.write_table(table, pq_p, compression='snappy'), warmups=1, repeats=3)

        csv_r, _ = bench(lambda: pd.read_csv(csv_p), warmups=1, repeats=3)
        json_r, _ = bench(lambda: pd.read_json(json_p, lines=True), warmups=1, repeats=3)
        pq_r_full, _ = bench(lambda: pq.read_table(pq_p), warmups=1, repeats=3)
        pq_r_proj, _ = bench(lambda: pq.read_table(pq_p, columns=['amount']), warmups=1, repeats=3)

        storage = {
            'csv': {'size_bytes': csv_p.stat().st_size, 'write': csv_w, 'read_full': csv_r},
            'jsonl': {'size_bytes': json_p.stat().st_size, 'write': json_w, 'read_full': json_r},
            'parquet_snappy': {'size_bytes': pq_p.stat().st_size, 'write': pq_w, 'read_full': pq_r_full, 'read_single_col': pq_r_proj},
        }

    # 4. Pipeline Benchmark: Validation + Dedup + SQLite UPSERT throughput & peak memory
    records = [{'id': f'r{i % (n // 2)}', 'val': float(amounts[i])} for i in range(n)]  # 50% duplicates
    tracemalloc.start()
    t0 = time.perf_counter_ns()
    pconn = sqlite3.connect(':memory:')
    pconn.execute('CREATE TABLE sink (id TEXT PRIMARY KEY, val REAL)')
    seen, clean = set(), []
    for rec in records:
        if rec['val'] > 0 and rec['id'] not in seen:
            seen.add(rec['id'])
            clean.append((rec['id'], rec['val']))
    with pconn:
        pconn.executemany('INSERT OR REPLACE INTO sink VALUES (?, ?)', clean)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'dataset_rows': n,
        'runtime': {
            'python': platform.python_version(),
            'sqlite': sqlite3.sqlite_version,
            'pyarrow': pa.__version__,
            'pandas': pd.__version__,
            'numpy': np.__version__,
        },
        'sql_benchmark': {
            'query': sql_q,
            'non_indexed': {**no_idx_stats, 'plan': plan_no_idx},
            'covering_index': {**idx_stats, 'plan': plan_idx},
            'speedup': round(no_idx_stats['median_ms'] / max(idx_stats['median_ms'], 1e-6), 2),
        },
        'processing_benchmark': {
            'python_row_by_row': row_stats,
            'pandas_vectorized': vec_stats,
            'sqlite_group_by': sql_agg_stats,
        },
        'storage_format_benchmark': storage,
        'pipeline_benchmark': {
            'input_records': n,
            'unique_committed': len(clean),
            'elapsed_ms': round(elapsed_ms, 3),
            'records_per_sec': round(n / (elapsed_ms / 1000.0), 1),
            'peak_tracemalloc_bytes': peak_mem,
        },
        'limits': [
            'Local single-node synthetic benchmark; does not represent distributed production-scale throughput.',
            'SQLite in-memory timings exclude disk fsync latency; Parquet/CSV/JSON timings use local NVMe temp storage.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
