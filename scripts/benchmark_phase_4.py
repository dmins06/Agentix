#!/usr/bin/env python3
"""Reproducible Phase 4 Workflow Integration Benchmarks (A–G)."""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "docs/evaluation"
sys.path.insert(0, str(ROOT))

from integration.adapter import AgentixAdapter
from integration.checkpoints import run_checkpoint
from integration.context_assembler import assemble_context
from integration.contracts import ApprovalPolicy, dumps_deterministic, utf8_bytes
from integration.coordination import build_worker_context
from integration.knowledge_router import route_and_retrieve
from integration.mcp.server import ReadOnlyMCPPrototype
from integration.mcp.tool_contracts import list_tool_specs
from integration.platforms.antigravity import AntigravityAdapter


def bench_a_integration_overhead() -> dict:
    adapter = AgentixAdapter(ROOT)
    # Direct knowledge subprocess timing
    kb_lats = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ROOT / "skills/agentix-knowledge/scripts/search.py"), "CNN", "--domain", "deep-learning", "--format", "json", "--top-k", "1"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        kb_lats.append((time.perf_counter() - t0) * 1000)

    # Direct flowmap CLI timing
    fm_lats = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ROOT / "skills/agentix-flowmap/scripts/flowmap.py"), "status"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        fm_lats.append((time.perf_counter() - t0) * 1000)

    # Adapter in-process (cold + cached)
    tracemalloc.start()
    t0 = time.perf_counter()
    adapter.flowmap_status()
    adapter.knowledge_search("CNN", domain="deep-learning", top_k=1)
    cold_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    adapter.flowmap_status()
    adapter.knowledge_search("CNN", domain="deep-learning", top_k=1)
    warm_ms = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "executed_at": "2026-12-22",
        "direct_knowledge_cli_median_ms": round(statistics.median(kb_lats), 2),
        "direct_flowmap_cli_median_ms": round(statistics.median(fm_lats), 2),
        "adapter_inprocess_cold_ms": round(cold_ms, 2),
        "adapter_inprocess_cached_ms": round(warm_ms, 3),
        "adapter_peak_memory_kb": round(peak / 1024, 1),
        "adapter_stats": dict(adapter.stats),
    }


def bench_b_routing() -> dict:
    cases = [
        ("de", "Build an idempotent ETL pipeline with Apache Airflow", True, "data-engineering"),
        ("sql", "Optimize a SQL query with composite index", True, "sql"),
        ("dl", "Train a PyTorch CNN on GPU", True, "deep-learning"),
        ("cross", "Deploy PyTorch CNN model with FastAPI and monitor drift", True, "mlops"),
        ("vi-sql", "Tối ưu hóa truy vấn SQL với index", True, "sql"),
        ("trivial", "fix typo in README", False, None),
        ("gap", "Configure GraphQL schema federation", True, None),
    ]
    rows = []
    correct = 0
    unnecessary = 0
    total_auto_bytes = 0
    for cid, task, exp_retrieve, exp_cat in cases:
        res = route_and_retrieve(task, knowledge_root=ROOT / "skills/agentix-knowledge", top_k=2)
        cats = res["classification"]["categories"]
        ok = (res["should_retrieve"] == exp_retrieve) and (exp_cat is None or exp_cat in cats)
        if cid == "gap":
            ok = ok and res["status"] == "no-results"
        if ok:
            correct += 1
        if not exp_retrieve and res["should_retrieve"]:
            unnecessary += 1
        total_auto_bytes += res["metrics"]["context_bytes"]
        rows.append({
            "id": cid,
            "task": task,
            "should_retrieve": res["should_retrieve"],
            "status": res["status"],
            "categories": cats,
            "results": len(res["results"]),
            "gaps": len(res["gaps"]),
            "context_bytes": res["metrics"]["context_bytes"],
            "classification_ms": round(res["metrics"]["classification_ms"], 3),
            "ok": ok,
        })
    return {
        "executed_at": "2026-12-22",
        "total_cases": len(cases),
        "routing_accuracy": round(correct / len(cases), 4),
        "unnecessary_retrievals": unnecessary,
        "total_routed_context_bytes": total_auto_bytes,
        "cases": rows,
    }


def bench_c_and_d_context_and_budgets() -> tuple[dict, dict]:
    adapter = AgentixAdapter(ROOT)
    fm_status = adapter.flowmap_status().get("data", {})
    fm_ctx = adapter.flowmap_context(
        "Fix knowledge retrieval regression",
        explicit_files=["skills/agentix-knowledge/scripts/search.py"],
        budget_bytes=8192,
    ).get("data", {}).get("items", [])
    routed = route_and_retrieve("Fix knowledge retrieval regression", knowledge_root=ROOT / "skills/agentix-knowledge", top_k=3)
    full_doc_bytes = (ROOT / "skills/agentix-knowledge/scripts/search.py").stat().st_size

    constraints = ["Preserve diminn-workflow v1.2 byte for byte", "Do not commit or push"]
    budget_rows = []
    for b in (2048, 4096, 8192, 16384):
        asm = assemble_context(
            task="Fix knowledge retrieval regression",
            constraints=constraints,
            freshness=fm_status,
            flowmap_items=fm_ctx,
            knowledge_results=routed.get("results", []),
            budget_amount=b,
            budget_unit="bytes",
        )
        budget_rows.append({
            "budget_bytes": b,
            "status": asm["status"],
            "used_bytes": asm["used_bytes"],
            "within_budget": asm["used_bytes"] <= b,
            "required_retained": asm["required_retained"],
            "selected_items": len(asm["selected_items"]),
            "omitted_items": len(asm["omitted_items"]),
            "compacted_count": asm["compacted_count"],
            "deduplicated_count": asm["deduplicated_count"],
            "estimated_tokens": asm["estimated_tokens"],
        })

    # Explicit token unit check (1024 tokens != 1024 bytes)
    tok_asm = assemble_context(
        task="Fix knowledge retrieval regression",
        constraints=constraints,
        freshness=fm_status,
        flowmap_items=fm_ctx,
        knowledge_results=routed.get("results", []),
        budget_amount=1024,
        budget_unit="tokens",
    )

    ctx_res = {
        "executed_at": "2026-12-22",
        "full_search_py_bytes": full_doc_bytes,
        "assembled_4096_bytes": next(r["used_bytes"] for r in budget_rows if r["budget_bytes"] == 4096),
        "reduction_vs_full_file_pct": round((1 - next(r["used_bytes"] for r in budget_rows if r["budget_bytes"] == 4096) / max(full_doc_bytes, 1)) * 100, 2),
        "token_estimation_note": "Approximate tokens = ceil(UTF-8 bytes / 4). Not measured LLM provider tokens.",
    }
    bud_res = {
        "executed_at": "2026-12-22",
        "byte_budgets": budget_rows,
        "token_unit_1024": {
            "budget_unit": tok_asm["budget_unit"],
            "budget_bytes_converted": tok_asm["budget_bytes"],
            "used_bytes": tok_asm["used_bytes"],
            "token_measurement": tok_asm["token_measurement"],
            "status": tok_asm["status"],
        },
    }
    return ctx_res, bud_res


def bench_e_f_g_integration_and_live() -> dict:
    # Benchmark E: Idempotent checkpoints
    cp1 = run_checkpoint("session-start", ROOT, dry_run=True)
    cp2 = run_checkpoint("session-start", ROOT, dry_run=True)
    idempotent = (cp1 == cp2)

    # Benchmark F: Multi-agent worker context vs full repo broadcast
    tasks = json.loads((ROOT / ".agentix/tasks/phase-4.json").read_text(encoding="utf-8"))["tasks"][1:6]
    worker_bytes = [
        utf8_bytes(json.dumps(build_worker_context({**t, "task_id": t.get("task_id") or t.get("id")}, shared_constraints=["stdlib only"], max_bytes=4096)))
        for t in tasks
    ]
    full_manifest_bytes = sum(
        (ROOT / p).stat().st_size
        for p in (".agentix/INDEX.md", ".agentix/STATE.json", ".agentix/HANDOFF.md", ".agentix/FILE_MAP.json")
        if (ROOT / p).exists()
    )
    broadcast_total = full_manifest_bytes * len(tasks)
    worker_total = sum(worker_bytes)

    # Benchmark G: Live Antigravity smoke scenarios A-F
    adapter = AgentixAdapter(ROOT, approval=ApprovalPolicy())
    approval_blocked = adapter.flowmap_sync(mode="apply")["status"] == "approval-required"
    plat = AntigravityAdapter(ROOT).probe()

    return {
        "executed_at": "2026-12-22",
        "checkpoint_session_start_idempotent": idempotent,
        "checkpoint_session_start_status": cp1["status"],
        "multi_agent_distribution": {
            "workers": len(tasks),
            "avg_worker_context_bytes": round(statistics.mean(worker_bytes), 1),
            "total_worker_context_bytes": worker_total,
            "full_map_broadcast_total_bytes": broadcast_total,
            "reduction_vs_broadcast_pct": round((1 - worker_total / max(broadcast_total, 1)) * 100, 2),
        },
        "live_antigravity_smoke": {
            "platform": "antigravity",
            "skill_loading": plat["capabilities"]["skill_loading"]["status"],
            "subagent_exec": plat["capabilities"]["subagent_exec"]["status"],
            "mcp_support": plat["capabilities"]["mcp_support"]["status"],
            "approval_boundary_enforced": approval_blocked,
            "handoff_preview_status": adapter.handoff_preview()["status"],
        },
    }


def bench_mcp_and_security() -> tuple[dict, dict]:
    srv = ReadOnlyMCPPrototype(ROOT)
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tools = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    call_ok = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "flowmap_status", "arguments": {}}})
    call_blk = srv.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "shell_exec", "arguments": {"cmd": "id"}}})
    call_trav = srv.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "knowledge_get", "arguments": {"entry_id": "../../etc/passwd"}}})

    mcp_res = {
        "executed_at": "2026-12-22",
        "protocol_status": "stdlib-stdio-prototype",
        "sdk_installed": False,
        "live_antigravity_mcp_attached": False,
        "tools_count": len(tools["result"]["tools"]),
        "initialize_ok": "result" in init,
        "read_only_call_ok": "result" in call_ok,
        "write_shell_blocked": "error" in call_blk,
        "traversal_blocked": "error" in call_trav,
    }
    sec_checks = [
        {"id": "mcp-write-shell-blocked", "passed": "error" in call_blk},
        {"id": "mcp-traversal-blocked", "passed": "error" in call_trav},
        {"id": "approval-default-readonly", "passed": AgentixAdapter(ROOT).flowmap_sync(mode="apply")["status"] == "approval-required"},
        {"id": "no-shell-true-eval-exec", "passed": not any(
            ("shell=True" in p.read_text(encoding="utf-8") or "\neval(" in p.read_text(encoding="utf-8") or "\nexec(" in p.read_text(encoding="utf-8"))
            for p in (ROOT / "integration").rglob("*.py")
        )},
    ]
    sec_res = {
        "executed_at": "2026-12-22",
        "total_checks": len(sec_checks),
        "passed": sum(1 for c in sec_checks if c["passed"]),
        "failed": sum(1 for c in sec_checks if not c["passed"]),
        "checks": sec_checks,
    }
    return mcp_res, sec_res


def main() -> int:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    perf = bench_a_integration_overhead()
    routing = bench_b_routing()
    ctx, budget = bench_c_and_d_context_and_budgets()
    integ = bench_e_f_g_integration_and_live()
    mcp, sec = bench_mcp_and_security()

    outputs = {
        "phase-4-performance-results.json": perf,
        "phase-4-routing-results.json": routing,
        "phase-4-context-results.json": ctx,
        "phase-4-budget-results.json": budget,
        "phase-4-integration-results.json": integ,
        "phase-4-mcp-results.json": mcp,
        "phase-4-security-results.json": sec,
    }
    for name, data in outputs.items():
        (EVAL_DIR / name).write_text(dumps_deterministic(data), encoding="utf-8")
        print(f"Wrote docs/evaluation/{name}")
    print("ROUTING:", routing["routing_accuracy"], "PERF cold/warm ms:", perf["adapter_inprocess_cold_ms"], perf["adapter_inprocess_cached_ms"])
    print("MCP:", mcp["tools_count"], "tools; blocked:", mcp["write_shell_blocked"], "SEC:", sec["passed"], "/", sec["total_checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
