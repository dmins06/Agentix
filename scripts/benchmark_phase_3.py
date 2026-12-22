#!/usr/bin/env python3
"""Reproducible Phase 3 FlowMap Automation Benchmarks (A–F)."""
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
SCRIPTS = ROOT / "skills/agentix-flowmap/scripts"
EVAL_DIR = ROOT / "docs/evaluation"
sys.path.insert(0, str(SCRIPTS))

from check_freshness import check_freshness
from context_selector import select_context
from dependency_graph import build_dependency_graph
from file_fingerprint import scan_repository
from flowmap_common import FlowMapError, FlowMapLimits, approx_tokens, atomic_write_text, dumps_deterministic, safe_rel_path
from impact_analyzer import analyze_impact
from symbol_mapper import map_symbols
from sync_flowmap import sync_flowmap


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=repo, check=True)


def _make_synthetic_repo(repo: Path, n_files: int) -> None:
    pkg = repo / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for i in range(n_files - 1):
        imp = f"from pkg import mod_{i - 1}\n" if i > 0 and i % 4 != 0 else ""
        call = f"    return mod_{i - 1}.fn_{i - 1}(x) + {i}\n" if imp else f"    return x + {i}\n"
        (pkg / f"mod_{i}.py").write_text(f"{imp}def fn_{i}(x: int) -> int:\n{call}", encoding="utf-8")


def _strip_volatile(obj, kind: str):
    if kind == "symbol_map":
        d = {k: v for k, v in obj.items() if k not in {"analysis_mode", "stats"}}
        return d
    if kind == "dep_graph":
        return {k: v for k, v in obj.items() if k != "stats"}
    return obj


def bench_a_and_c_full_vs_incremental() -> tuple[dict, dict, dict]:
    """Benchmark A (full vs incremental/no-op/modify/rename/delete) + C (equivalence) + Freshness."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        _init_git(repo)
        _make_synthetic_repo(repo, 60)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

        def timed_sync(mode: str, full: bool):
            tracemalloc.start()
            t0 = time.perf_counter()
            res = sync_flowmap(repo, mode=mode, full=full, include_handoff=False)
            ms = (time.perf_counter() - t0) * 1000
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return {
                "status": res["status"],
                "sync_mode": res.get("sync_mode"),
                "files_enumerated": res.get("changes_summary", {}).get("files_enumerated", res.get("files_parsed", 0) + res.get("files_reused", 0)),
                "files_parsed": res.get("files_parsed", 0),
                "files_reused": res.get("files_reused", 0),
                "bytes_read": res.get("bytes_read", 0),
                "latency_ms": round(ms, 2),
                "peak_memory_kb": round(peak / 1024, 1),
            }

        full_init = timed_sync("apply", full=True)
        t0 = time.perf_counter()
        fresh_check = check_freshness(repo)
        fresh_ms = (time.perf_counter() - t0) * 1000
        noop_inc = timed_sync("apply", full=False)

        # Single-file edit + equivalence check vs fresh full rebuild
        (repo / "pkg/mod_10.py").write_text("from pkg import mod_9\ndef fn_10(x: int, y: int = 1) -> int:\n    return mod_9.fn_9(x) + y\n", encoding="utf-8")
        stale_check = check_freshness(repo)
        single_inc = timed_sync("apply", full=False)
        inc_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        inc_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        single_full = timed_sync("apply", full=True)
        full_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        full_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        eq_single = (
            _strip_volatile(inc_sym, "symbol_map") == _strip_volatile(full_sym, "symbol_map")
            and _strip_volatile(inc_dep, "dep_graph") == _strip_volatile(full_dep, "dep_graph")
        )

        # Multi-file edit
        for k in (5, 6, 7):
            (repo / f"pkg/mod_{k}.py").write_text(f"def fn_{k}(x: int) -> int:\n    return x * {k}\n", encoding="utf-8")
        multi_inc = timed_sync("apply", full=False)

        # Rename
        (repo / "pkg/mod_2.py").rename(repo / "pkg/mod_2_renamed.py")
        rename_inc = timed_sync("apply", full=False)
        r_inc_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        r_inc_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        timed_sync("apply", full=True)
        r_full_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        r_full_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        eq_rename = (
            _strip_volatile(r_inc_sym, "symbol_map") == _strip_volatile(r_full_sym, "symbol_map")
            and _strip_volatile(r_inc_dep, "dep_graph") == _strip_volatile(r_full_dep, "dep_graph")
        )

        # Delete
        (repo / "pkg/mod_3.py").unlink()
        delete_inc = timed_sync("apply", full=False)
        d_inc_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        d_inc_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        timed_sync("apply", full=True)
        d_full_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        d_full_dep = json.loads((repo / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))
        eq_delete = (
            _strip_volatile(d_inc_sym, "symbol_map") == _strip_volatile(d_full_sym, "symbol_map")
            and _strip_volatile(d_inc_dep, "dep_graph") == _strip_volatile(d_full_dep, "dep_graph")
        )

    freshness_res = {
        "executed_at": "2026-12-22",
        "fixture_files": 60,
        "fresh_check_status": fresh_check["freshness_status"],
        "fresh_check_latency_ms": round(fresh_ms, 2),
        "stale_check_after_edit_status": stale_check["freshness_status"],
        "stale_check_head_unchanged": stale_check["recorded_head"] == stale_check["current_head"],
        "agentix_real_repo_freshness": check_freshness(ROOT)["freshness_status"],
    }
    inc_res = {
        "executed_at": "2026-12-22",
        "fixture_files": 60,
        "operations": {
            "full_initial": full_init,
            "noop_incremental": noop_inc,
            "single_file_incremental": single_inc,
            "single_file_full_rebuild": single_full,
            "multi_file_3_incremental": multi_inc,
            "rename_incremental": rename_inc,
            "delete_incremental": delete_inc,
        },
        "equivalence_vs_full_rebuild": {
            "single_file_modify": eq_single,
            "rename": eq_rename,
            "delete": eq_delete,
            "all_equivalent": eq_single and eq_rename and eq_delete,
        },
    }
    return freshness_res, inc_res, {}


def bench_d_impact_quality() -> dict:
    """Benchmark D: Known-ground-truth dependency graph & impact precision/recall."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        _init_git(repo)
        (repo / "core.py").write_text("def compute(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
        (repo / "mid.py").write_text("from core import compute\ndef wrap(x: int) -> int:\n    return compute(x) + 1\n", encoding="utf-8")
        (repo / "top.py").write_text("from mid import wrap\ndef run(x: int) -> int:\n    return wrap(x)\n", encoding="utf-8")
        (repo / "unrelated.py").write_text("def other() -> int:\n    return 0\n", encoding="utf-8")
        tests_dir = repo / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_core.py").write_text("from core import compute\ndef test_c():\n    assert compute(2) == 4\n", encoding="utf-8")
        (tests_dir / "test_top.py").write_text("from top import run\ndef test_t():\n    assert run(2) == 5\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
        sync_flowmap(repo, mode="apply", full=True, include_handoff=False)

        prev_sym = json.loads((repo / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
        (repo / "core.py").write_text("def compute(x: int, factor: int = 2) -> int:\n    return x * factor\n", encoding="utf-8")
        scan = scan_repository(repo)
        curr_sym = map_symbols(repo, scan["fingerprints"])
        graph = build_dependency_graph(curr_sym)
        imp = analyze_impact(prev_sym, curr_sym, graph, {"changed_paths": ["core.py"], "deleted_paths": [], "renamed": [], "config_changes": []})

        gt_direct = {"mid.py", "tests/test_core.py"}
        gt_trans = {"top.py", "tests/test_top.py"}
        pred_direct = {x["path"] for x in imp["direct_impact"] if x["path"] and x["path"] != "core.py"}
        pred_trans = {x["path"] for x in imp["transitive_impact"] if x["path"]}
        pred_tests = {x["path"] for x in imp["candidate_tests"]}

        def pr(pred: set, gt: set):
            tp = len(pred & gt)
            return {
                "precision": round(tp / max(len(pred), 1), 4),
                "recall": round(tp / max(len(gt), 1), 4),
                "false_positives": len(pred - gt),
                "predicted": sorted(pred),
                "ground_truth": sorted(gt),
            }

        return {
            "executed_at": "2026-12-22",
            "direct_impact": pr(pred_direct, gt_direct),
            "transitive_impact": pr(pred_trans, gt_trans),
            "candidate_tests": pr(pred_tests, {"tests/test_core.py", "tests/test_top.py"}),
            "signature_changes_detected": len(imp["changed_symbols"]["signature_changes"]),
            "unresolved_relationships": len(imp["unresolved_relationships"]),
            "note": "Controlled static fixture; dynamic runtime dependencies excluded from ground truth.",
        }


def bench_b_and_f_context_and_handoff() -> dict:
    """Benchmark B (broad vs targeted vs manual FlowMap vs automated FlowMap) + F (handoff recovery)."""
    scan = scan_repository(ROOT)
    broad_bytes = sum(m["size"] for m in scan["fingerprints"].values() if m["file_type"] == "text")
    broad_files = sum(1 for m in scan["fingerprints"].values() if m["file_type"] == "text")

    manual_paths = [".agentix/INDEX.md", ".agentix/STATE.json", ".agentix/HANDOFF.md", ".agentix/FILE_MAP.json"]
    manual_bytes = sum((ROOT / p).stat().st_size for p in manual_paths if (ROOT / p).exists())

    sym = json.loads((ROOT / ".agentix/generated/SYMBOL_MAP.json").read_text(encoding="utf-8"))
    graph = json.loads((ROOT / ".agentix/generated/DEPENDENCY_GRAPH.json").read_text(encoding="utf-8"))

    tasks = [
        ("Fix a retrieval regression", ["skills/agentix-knowledge/scripts/search.py"], ["rank"], "ranking"),
        ("Modify catalog validation", ["skills/agentix-knowledge/scripts/validate.py"], ["main"], "schema"),
        ("Update freshness checking", ["skills/agentix-flowmap/scripts/check_freshness.py"], ["check_freshness"], None),
        ("Inspect dependency graph cycle detection", ["skills/agentix-flowmap/scripts/dependency_graph.py"], ["find_cycles"], None),
        ("Update context budget allocator", ["skills/agentix-flowmap/scripts/context_selector.py"], ["select_context"], "context budget"),
        ("Diagnose incremental sync equivalence", ["skills/agentix-flowmap/scripts/sync_flowmap.py"], ["sync_flowmap"], None),
        ("Resume interrupted work", [".agentix/STATE.json"], [], None),
    ]
    rows = []
    for title, files, syms, kq in tasks:
        t0 = time.perf_counter()
        ctx = select_context(
            ROOT, task=title, explicit_files=files, explicit_symbols=syms,
            symbol_map=sym, dependency_graph=graph, knowledge_query=kq,
            budget_bytes=4096, loading_level="signatures",
        )
        lat = (time.perf_counter() - t0) * 1000
        # Realistic targeted file read baseline: just the explicitly named files
        targeted_bytes = sum((ROOT / f).stat().st_size for f in files if (ROOT / f).is_file())
        rows.append({
            "task": title,
            "targeted_file_bytes": targeted_bytes,
            "automated_context_bytes": ctx["used_bytes"],
            "automated_approx_tokens": approx_tokens(ctx["used_bytes"]),
            "automated_status": ctx["status"],
            "items_returned": len(ctx.get("items", [])),
            "required_retained": ctx.get("required_retained", True),
            "selection_latency_ms": round(lat, 2),
        })

    avg_auto = statistics.mean(r["automated_context_bytes"] for r in rows)
    avg_targeted = statistics.mean(r["targeted_file_bytes"] for r in rows)
    gen_handoff_bytes = (ROOT / ".agentix/generated/GENERATED_HANDOFF.md").stat().st_size

    return {
        "executed_at": "2026-12-22",
        "token_estimation_note": "Approximate tokens = ceil(UTF-8 bytes / 4). Not end-to-end LLM token savings.",
        "baselines": {
            "broad_scan_text_files": broad_files,
            "broad_scan_bytes": broad_bytes,
            "broad_scan_approx_tokens": approx_tokens(broad_bytes),
            "manual_flowmap_4files_bytes": manual_bytes,
            "manual_flowmap_reduction_vs_broad_pct": round((1 - manual_bytes / max(broad_bytes, 1)) * 100, 2),
            "avg_targeted_explicit_file_bytes": round(avg_targeted, 1),
            "avg_automated_context_bytes": round(avg_auto, 1),
            "automated_reduction_vs_broad_pct": round((1 - avg_auto / max(broad_bytes, 1)) * 100, 2),
            "automated_vs_targeted_ratio": round(avg_auto / max(avg_targeted, 1), 2),
        },
        "tasks": rows,
        "handoff_recovery": {
            "generated_handoff_bytes": gen_handoff_bytes,
            "generated_handoff_approx_tokens": approx_tokens(gen_handoff_bytes),
            "manual_handoff_bytes": (ROOT / ".agentix/HANDOFF.md").stat().st_size,
            "reduction_vs_broad_scan_pct": round((1 - gen_handoff_bytes / max(broad_bytes, 1)) * 100, 2),
        },
    }


def bench_e_scaling() -> dict:
    """Benchmark E: Real Agentix repo + synthetic 100, 500, 1000-file scaling."""
    results = {}

    # Real Agentix repo (read-only timing via dry-run full sync)
    lats = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = sync_flowmap(ROOT, mode="dry-run", full=True, include_handoff=False)
        lats.append((time.perf_counter() - t0) * 1000)
    results["agentix_real_repo"] = {
        "files_parsed": res.get("files_parsed", 0),
        "files_reused": res.get("files_reused", 0),
        "bytes_read": res.get("bytes_read", 0),
        "median_full_dry_run_ms": round(statistics.median(lats), 2),
        "p95_full_dry_run_ms": round(max(lats), 2),
        "synthetic": False,
    }

    for n in (100, 500, 1000):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_synthetic_repo(repo, n)
            tracemalloc.start()
            t0 = time.perf_counter()
            r_full = sync_flowmap(repo, mode="apply", full=True, include_handoff=False)
            full_ms = (time.perf_counter() - t0) * 1000
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Single-file incremental update
            (repo / "pkg/mod_1.py").write_text("from pkg import mod_0\ndef fn_1(x: int) -> int:\n    return mod_0.fn_0(x) + 999\n", encoding="utf-8")
            t0 = time.perf_counter()
            r_inc = sync_flowmap(repo, mode="apply", full=False, include_handoff=False)
            inc_ms = (time.perf_counter() - t0) * 1000

            results[f"synthetic_{n}_files"] = {
                "synthetic": True,
                "full_ms": round(full_ms, 2),
                "full_files_parsed": r_full.get("files_parsed", 0),
                "inc_1file_ms": round(inc_ms, 2),
                "inc_files_parsed": r_inc.get("files_parsed", 0),
                "speedup_inc_vs_full": round(full_ms / max(inc_ms, 1e-6), 2),
                "peak_memory_kb": round(peak / 1024, 1),
            }

    return {"executed_at": "2026-12-22", "python": sys.version.split()[0], "benchmarks": results}


def bench_security() -> dict:
    """Summarize targeted Phase 3 security boundary checks."""
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        blocked_trav = False
        try:
            safe_rel_path(repo, "../outside")
        except FlowMapError:
            blocked_trav = True
        checks.append({"id": "path-traversal", "passed": blocked_trav})

        blocked_write = False
        try:
            atomic_write_text(repo, ".agentix/HANDOFF.md", "bad")
        except FlowMapError:
            blocked_write = True
        checks.append({"id": "unauthorized-write-block", "passed": blocked_write})

    # Verify generated artifacts in real Agentix contain zero raw secrets
    gen_files = [
        ROOT / ".agentix/snapshots/current.json",
        ROOT / ".agentix/generated/SYMBOL_MAP.json",
        ROOT / ".agentix/generated/DEPENDENCY_GRAPH.json",
        ROOT / ".agentix/generated/OBSERVED_ARCHITECTURE.mmd",
        ROOT / ".agentix/generated/GENERATED_HANDOFF.md",
    ]
    from flowmap_common import detect_secret_lines
    hits = [str(p.relative_to(ROOT)) for p in gen_files if p.is_file() and detect_secret_lines(p.read_text(encoding="utf-8"))]
    checks.append({"id": "generated-artifacts-secret-scan", "passed": len(hits) == 0, "hits": hits})

    # Verify no shell=True / eval( / exec( in FlowMap scripts
    bad_code = []
    for p in sorted(SCRIPTS.glob("*.py")):
        txt = p.read_text(encoding="utf-8")
        if "shell=True" in txt or "\neval(" in txt or "\nexec(" in txt:
            bad_code.append(p.name)
    checks.append({"id": "no-shell-true-eval-exec", "passed": len(bad_code) == 0, "hits": bad_code})

    return {
        "executed_at": "2026-12-22",
        "total_checks": len(checks),
        "passed": sum(1 for c in checks if c["passed"]),
        "failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
        "scope_note": "Targeted static/unit checks; full test suite lives in tests/flowmap/test_security.py.",
    }


def main() -> int:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    fresh, inc, _ = bench_a_and_c_full_vs_incremental()
    impact = bench_d_impact_quality()
    ctx = bench_b_and_f_context_and_handoff()
    perf = bench_e_scaling()
    sec = bench_security()

    outputs = {
        "phase-3-freshness-results.json": fresh,
        "phase-3-incremental-results.json": inc,
        "phase-3-impact-results.json": impact,
        "phase-3-context-results.json": ctx,
        "phase-3-performance-results.json": perf,
        "phase-3-security-results.json": sec,
    }
    for name, data in outputs.items():
        (EVAL_DIR / name).write_text(dumps_deterministic(data), encoding="utf-8")
        print(f"Wrote docs/evaluation/{name}")
    print("EQUIVALENCE:", inc["equivalence_vs_full_rebuild"])
    print("IMPACT:", impact["direct_impact"]["precision"], impact["direct_impact"]["recall"])
    print("SECURITY:", sec["passed"], "/", sec["total_checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
