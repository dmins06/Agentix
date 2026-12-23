#!/usr/bin/env python3
"""Unified CLI for the Agentix Phase 4-5 Workflow Integration & Context Recovery Layer.

Read-only by default. Usage: python3 -m integration.cli <command> [options]
Exit codes: 0 ok/expected status | 1 error/validation failure | 2 strict gate triggered.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .activation import advise_activation, build_preflight_bundle
from .adapter import AgentixAdapter
from .checkpoints import run_checkpoint
from .context_assembler import assemble_context
from .contracts import (
    CHECKPOINT_NAMES,
    DEFAULT_APPROVAL_POLICY,
    ApprovalPolicy,
    IntegrationError,
    dumps_deterministic,
    make_response,
    redact_sensitive,
)
from .coordination import validate_task_manifest
from .knowledge_router import route_and_retrieve
from .mcp.server import ReadOnlyMCPPrototype
from .mcp.tool_contracts import list_tool_specs
from .platforms.antigravity import AntigravityAdapter
from .platforms.base import get_platform_descriptor, list_platform_descriptors
from .recovery.checkpoint_store import CheckpointStore
from .recovery.conflict_detector import detect_conflicts
from .recovery.contracts import DEFAULT_MEMORY_APPROVAL
from .recovery.handoff import build_portable_handoff, export_handoff, import_handoff
from .recovery.memory_store import MemoryStore
from .recovery.recovery_engine import plan_recovery, recovery_status, validate_recovery_state


def _default_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _normalize_flowmap_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map FlowMap context_selector item keys to context_assembler schema (QA H1 fix)."""
    cat_to_type = {
        "mandatory-constraints": "constraint",
        "task-state": "state",
        "project-maps": "map",
        "explicit-files": "source",
        "explicit-symbols": "symbol",
        "affected-files": "source",
        "dependencies": "dependency",
        "candidate-tests": "test",
        "decisions": "decision",
        "knowledge": "knowledge",
    }
    out: list[dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        if not isinstance(it, dict):
            continue
        cat = str(it.get("category", "")).strip().lower()
        src_type = cat_to_type.get(cat, str(it.get("source_type") or "symbol"))
        if src_type == "constraint":
            continue  # Mandatory constraints are injected explicitly by assemble_context.
        src_ref = str(it.get("source_path") or it.get("source_ref") or f"flowmap:{idx}")
        sec = str(it.get("symbol_or_section") or it.get("section_or_symbol") or cat or "excerpt")
        norm_prio = 1 if src_type == "state" else (2 if src_type in {"source", "symbol", "dependency", "decision"} else 3)
        out.append({
            "item_id": str(it.get("id") or it.get("item_id") or f"fm-{idx}"),
            "priority": norm_prio,
            "source_type": src_type,
            "source_ref": src_ref,
            "section_or_symbol": sec,
            "line_range": it.get("line_range"),
            "snapshot_id": it.get("snapshot_id"),
            "freshness_status": it.get("freshness_status") or "unknown",
            "selection_reason": it.get("selection_reason") or cat or "flowmap-context",
            "required": False,
            "content": str(it.get("content", "")),
        })
    return out


def _emit(payload: dict[str, Any], fmt: str, summary: str) -> None:
    if fmt == "json":
        sys.stdout.write(dumps_deterministic(payload))
    else:
        sys.stdout.write(summary.rstrip() + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentix Phase 4-5 Workflow Integration & Context Recovery CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", type=Path, default=_default_root())
        p.add_argument("--format", dest="output_format", choices=("json", "text"), default="json")

    p_status = sub.add_parser("status", help="Check FlowMap freshness, engines, and platform status")
    add_common(p_status)
    p_status.add_argument("--fail-on-stale", action="store_true")

    p_route = sub.add_parser("route", help="Classify task and route relevant knowledge")
    add_common(p_route)
    p_route.add_argument("--task", required=True)
    p_route.add_argument("--file", dest="files", action="append", default=[])
    p_route.add_argument("--symbol", dest="symbols", action="append", default=[])
    p_route.add_argument("--domain", dest="domains", action="append", default=[])
    p_route.add_argument("--top-k", type=int, default=3)

    p_prep = sub.add_parser("prepare", help="Assemble bounded, provenance-tagged task context")
    add_common(p_prep)
    p_prep.add_argument("--task", required=True)
    p_prep.add_argument("--file", dest="files", action="append", default=[])
    p_prep.add_argument("--symbol", dest="symbols", action="append", default=[])
    p_prep.add_argument("--domain", dest="domains", action="append", default=[])
    p_prep.add_argument("--constraint", dest="constraints", action="append", default=[])
    p_prep.add_argument("--budget", type=int, default=4096)
    p_prep.add_argument("--unit", choices=("bytes", "tokens"), default="bytes")
    p_prep.add_argument("--reserve-output", type=int, default=0)
    p_prep.add_argument("--safety-margin", type=int, default=0)
    p_prep.add_argument("--require-fresh", action="store_true")

    p_cp = sub.add_parser("checkpoint", help="Run an explicit lifecycle checkpoint")
    add_common(p_cp)
    p_cp.add_argument("name", choices=CHECKPOINT_NAMES)
    p_cp.add_argument("--task", default="")
    p_cp.add_argument("--file", dest="files", action="append", default=[])
    p_cp.add_argument("--symbol", dest="symbols", action="append", default=[])
    p_cp.add_argument("--constraint", dest="constraints", action="append", default=[])
    p_cp.add_argument("--budget", type=int, default=8192)
    p_cp.add_argument("--unit", choices=("bytes", "tokens"), default="bytes")
    grp = p_cp.add_mutually_exclusive_group()
    grp.add_argument("--dry-run", action="store_true")
    grp.add_argument("--apply", action="store_true")

    p_cap = sub.add_parser("capabilities", help="Inspect platform adapter capabilities")
    add_common(p_cap)
    p_cap.add_argument("--platform", default="antigravity")

    p_mt = sub.add_parser("mcp-tools", help="List allowlisted read-only MCP prototype tools")
    add_common(p_mt)

    p_mc = sub.add_parser("mcp-call", help="Invoke one allowlisted read-only MCP prototype tool")
    add_common(p_mc)
    p_mc.add_argument("--tool", required=True)
    p_mc.add_argument("--args", dest="args_json", default="{}")

    p_val = sub.add_parser("validate", help="Validate integration layer, engines, and task manifests")
    add_common(p_val)

    p_adv = sub.add_parser("advise", help="Zero-subprocess adaptive skill activation & execution profile advisor")
    add_common(p_adv)
    p_adv.add_argument("--task", required=True)
    p_adv.add_argument("--file", dest="files", action="append", default=[])
    p_adv.add_argument("--symbol", dest="symbols", action="append", default=[])
    p_adv.add_argument("--profile", choices=("auto", "FAST", "STANDARD", "DEEP", "RECOVERY"), default="auto")
    p_adv.add_argument("--bundle", action="store_true", help="Emit single bounded read-only preflight bundle")
    p_adv.add_argument("--budget", type=int, default=4096, help="Byte budget for --bundle output")
    p_adv.add_argument("--compact", action="store_true", help="Emit compact fields for --bundle output")

    p_mem = sub.add_parser("memory", help="Inspect or manage local session memory (read-only/dry-run default)")
    mem_sub = p_mem.add_subparsers(dest="memory_cmd", required=True)
    for mname in ("status", "inspect", "prune"):
        mp = mem_sub.add_parser(mname)
        add_common(mp)
        if mname == "inspect":
            mp.add_argument("--session")
        if mname == "prune":
            mp.add_argument("--keep-last", type=int, default=5)
            mgrp = mp.add_mutually_exclusive_group()
            mgrp.add_argument("--dry-run", action="store_true")
            mgrp.add_argument("--apply", action="store_true")

    p_rec = sub.add_parser("recovery", help="Interrupted task recovery status, plan, conflicts, and validation")
    rec_sub = p_rec.add_subparsers(dest="recovery_cmd", required=True)
    for rname in ("status", "plan", "conflicts", "validate"):
        rp = rec_sub.add_parser(rname)
        add_common(rp)
        if rname == "plan":
            rp.add_argument("--checkpoint")
            rp.add_argument("--session")
            rp.add_argument("--budget", type=int, default=8192)
            rp.add_argument("--unit", choices=("bytes", "tokens"), default="bytes")
            rp.add_argument("--reserve-output", type=int, default=0)
            rp.add_argument("--safety-margin", type=int, default=0)

    p_ho = sub.add_parser("handoff", help="Portable cross-agent handoff preview, export, and import")
    ho_sub = p_ho.add_subparsers(dest="handoff_cmd", required=True)
    for hname in ("preview", "export", "import"):
        hp = ho_sub.add_parser(hname)
        add_common(hp)
        if hname in {"export", "import"}:
            hgrp = hp.add_mutually_exclusive_group()
            hgrp.add_argument("--dry-run", action="store_true")
            hgrp.add_argument("--apply", action="store_true")
            hp.add_argument("--project-id", default=None)
        if hname == "export":
            hp.add_argument("--filename")
            hp.add_argument("--task-id", default="active-task")
            hp.add_argument("--objective", default="Resume active project task")
            hp.add_argument("--next-action", default="Inspect pending items and run recovery plan")
        if hname == "import":
            hp.add_argument("--file", dest="handoff_file", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    fmt = args.output_format

    try:
        if args.command == "status":
            adapter = AgentixAdapter(root)
            fm = adapter.flowmap_status()
            plat = AntigravityAdapter(root).probe()
            fresh_state = fm.get("data", {}).get("freshness_status", fm.get("status")) if isinstance(fm.get("data"), dict) else fm.get("status")
            payload = make_response(
                status=fm["status"],
                flowmap_freshness=fm.get("data") if isinstance(fm.get("data"), dict) else fm,
                project_context={"platform": plat, "adapter_stats": dict(adapter.stats)},
                warnings=list(fm.get("warnings", [])),
                errors=list(fm.get("errors", [])),
            )
            summary = f"status={fm['status']} freshness={fresh_state} mcp_sdk={plat.get('mcp_sdk', {}).get('installed', False)} cache_hits={adapter.stats['cache_hits']}"
            _emit(payload, fmt, summary)
            if fm["status"] in {"error", "unavailable"}:
                return 1
            if args.fail_on_stale and fresh_state != "fresh":
                return 2
            return 0

        if args.command == "route":
            adapter = AgentixAdapter(root)
            res = route_and_retrieve(
                args.task,
                adapter=None,
                knowledge_root=adapter.knowledge_root,
                files=args.files,
                symbols=args.symbols,
                domain_overrides=args.domains,
                top_k=args.top_k,
            )
            cls = res.get("classification", {})
            met = res.get("metrics", {})
            summary = (
                f"status={res['status']} should_retrieve={res['should_retrieve']} "
                f"categories={cls.get('categories', [])} domains={cls.get('domains', [])} "
                f"results={len(res.get('results', []))} gaps={len(res.get('gaps', []))} bytes={met.get('context_bytes', 0)}"
            )
            _emit(res, fmt, summary)
            return 1 if res.get("status") in {"error", "unavailable"} else 0

        if args.command == "prepare":
            adapter = AgentixAdapter(root)
            fm_status = adapter.flowmap_status()
            fresh_data = fm_status.get("data", {}) if isinstance(fm_status.get("data"), dict) else {}
            state_res = adapter.flowmap_state()
            state_data = state_res.get("data", {}) if isinstance(state_res.get("data"), dict) else {}
            compact_state = {
                "project": state_data.get("project"),
                "phase": state_data.get("phase"),
                "freshness_status": state_data.get("freshness_status"),
                "current_snapshot_id": state_data.get("current_snapshot_id"),
                "git_baseline": state_data.get("git_baseline"),
                "active_tasks": len(state_data.get("active_tasks") or []),
                "completed_tasks": len(state_data.get("completed_tasks") or []),
                "blockers": state_data.get("blockers") or [],
            } if state_data else None
            fm_ctx_res = adapter.flowmap_context(
                args.task,
                explicit_files=args.files,
                explicit_symbols=args.symbols,
                budget_bytes=max(args.budget * (4 if args.unit == "tokens" else 1), 512),
                require_fresh=args.require_fresh,
                loading_level="signatures",
            )
            fm_raw = fm_ctx_res.get("data", {}).get("items", []) if isinstance(fm_ctx_res.get("data"), dict) else []
            fm_items = _normalize_flowmap_items(fm_raw)
            routed = route_and_retrieve(
                args.task,
                adapter=None,
                knowledge_root=adapter.knowledge_root,
                files=args.files,
                symbols=args.symbols,
                domain_overrides=args.domains,
                top_k=3,
            )
            assembled = assemble_context(
                task=args.task,
                constraints=args.constraints,
                state_summary=compact_state,
                freshness=fresh_data or None,
                flowmap_items=fm_items,
                knowledge_results=routed.get("results", []),
                budget_amount=args.budget,
                budget_unit=args.unit,
                reserve_output=args.reserve_output,
                safety_margin=args.safety_margin,
                require_fresh=args.require_fresh,
            )
            payload = make_response(
                status=assembled["status"],
                task_classification=routed.get("classification", {}),
                knowledge_queries=[q["query"] for q in routed.get("queries", [])],
                knowledge_results=routed.get("results", []),
                flowmap_freshness=fresh_data,
                context_allocation=assembled,
                candidate_files=list(args.files),
                warnings=list(assembled.get("warnings", [])) + list(fm_status.get("warnings", [])),
                errors=list(fm_status.get("errors", [])),
                provenance=[
                    {k: item.get(k) for k in ("item_id", "source_type", "source_ref", "section_or_symbol", "freshness_status", "bytes")}
                    for item in assembled.get("selected_items", [])
                ],
            )
            summary = (
                f"status={assembled['status']} used={assembled.get('used_bytes', 0)}/"
                f"{assembled.get('effective_budget_bytes', 0)}B unit={args.unit} "
                f"approx_tokens={assembled.get('estimated_tokens', 0)} "
                f"selected={len(assembled.get('selected_items', []))} omitted={len(assembled.get('omitted_items', []))}"
            )
            _emit(payload, fmt, summary)
            if fm_status["status"] in {"error", "unavailable"}:
                return 1
            if args.require_fresh and assembled["status"] == "stale":
                return 2
            return 0

        if args.command == "checkpoint":
            dry = not args.apply
            res = run_checkpoint(
                args.name,
                root,
                task=args.task,
                explicit_files=args.files,
                explicit_symbols=args.symbols,
                constraints=args.constraints,
                budget_amount=args.budget,
                budget_unit=args.unit,
                approval=DEFAULT_APPROVAL_POLICY,
                dry_run=dry,
            )
            summary = (
                f"checkpoint={args.name} status={res['status']} dry_run={dry} "
                f"approvals={res.get('approval_requirements', [])}"
            )
            _emit(res, fmt, summary)
            return 1 if res["status"] == "error" else 0

        if args.command == "capabilities":
            if args.platform == "antigravity":
                res = AntigravityAdapter(root).probe()
            elif args.platform == "all":
                res = {
                    "antigravity": AntigravityAdapter(root).probe(),
                    "descriptors": list_platform_descriptors(),
                }
            else:
                res = get_platform_descriptor(args.platform).probe()
            summary = f"platform={args.platform} keys={len(res.get('capabilities', {})) if isinstance(res.get('capabilities'), dict) else len(res)}"
            _emit(res, fmt, summary)
            return 1 if res.get("status") in {"error", "unavailable"} else 0

        if args.command == "mcp-tools":
            specs = list_tool_specs()
            res = {"protocol_status": "stdlib-stdio-prototype", "count": len(specs), "tools": specs}
            summary = f"protocol=stdlib-stdio-prototype tools={len(specs)}: " + ", ".join(t["name"] for t in specs)
            _emit(res, fmt, summary)
            return 1 if res.get("status") in {"error", "unavailable"} else 0

        if args.command == "mcp-call":
            try:
                parsed_args = json.loads(args.args_json)
            except json.JSONDecodeError as exc:
                raise IntegrationError(f"invalid --args JSON: {exc}") from exc
            srv = ReadOnlyMCPPrototype(root)
            resp = srv.handle_request({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": args.tool, "arguments": parsed_args},
            })
            summary = f"tool={args.tool} ok={'result' in (resp or {})}"
            _emit(resp or {}, fmt, summary)
            return 0 if resp and "result" in resp else 1

        if args.command == "advise":
            explicit_prof = None if args.profile == "auto" else args.profile
            if args.bundle:
                res = build_preflight_bundle(
                    root,
                    args.task,
                    files=args.files,
                    symbols=args.symbols,
                    explicit_profile=explicit_prof,
                    budget_bytes=args.budget,
                    compact=bool(args.compact),
                )
                summary = (
                    f"profile={res['execution_profile']} knowledge={res['use_knowledge']} "
                    f"flowmap={res['use_flowmap']} recovery={res['use_recovery']} "
                    f"bytes={res['bundle_bytes']}/{res['budget_bytes']} truncated={res['truncated']}"
                )
            else:
                res = advise_activation(
                    root,
                    args.task,
                    files=args.files,
                    symbols=args.symbols,
                    explicit_profile=explicit_prof,
                    budget_bytes=args.budget,
                )
                summary = (
                    f"profile={res['execution_profile']} knowledge={res['use_knowledge']} "
                    f"flowmap={res['use_flowmap']} recovery={res['use_recovery']} "
                    f"trivial={res['trivial_repo']} files={res['source_file_count']}"
                )
            _emit(res, fmt, summary)
            return 0

        if args.command == "validate":
            adapter = AgentixAdapter(root)
            fm = adapter.flowmap_status()
            kb = adapter.knowledge_search("CNN", domain="deep-learning", top_k=1, budget=8192)
            tools = list_tool_specs()
            errors: list[str] = []
            warnings: list[str] = []
            checked = ["flowmap_status", "knowledge_search", "mcp_tool_allowlist"]
            if fm["status"] in {"unavailable", "error"}:
                errors.append(f"flowmap_status={fm['status']}: {fm.get('errors')}")
            if kb["status"] not in {"ok"}:
                errors.append(f"knowledge_search={kb['status']}: {kb.get('errors')}")
            if len(tools) != 9:
                errors.append(f"expected 9 read-only MCP tools, got {len(tools)}")
            p4 = root / ".agentix/tasks/phase-4.json"
            if p4.is_file():
                checked.append(".agentix/tasks/phase-4.json")
                data = json.loads(p4.read_text(encoding="utf-8"))
                norm_tasks = [
                    {**t, "task_id": t.get("task_id") or t.get("id")}
                    for t in data.get("tasks", [])
                    if isinstance(t, dict)
                ]
                mv = validate_task_manifest({**data, "tasks": norm_tasks})
                if not mv.get("valid", False):
                    errors.extend(mv.get("errors", ["invalid phase-4.json"]))
            res = {
                "status": "passed" if not errors else "failed",
                "checked": checked,
                "errors": errors,
                "warnings": warnings,
            }
            summary = f"status={res['status']} checked={len(checked)} errors={len(errors)} warnings={len(warnings)}"
            _emit(res, fmt, summary)
            return 0 if not errors else 1

        if args.command == "memory":
            store = MemoryStore(root)
            if args.memory_cmd == "status":
                res = store.status()
                summary = f"sessions={res.get('session_count', 0)} active={res.get('active_session_id')} records={res.get('total_records', 0)}"
            elif args.memory_cmd == "inspect":
                if args.session:
                    res = store.read_session(args.session)
                else:
                    res = {"sessions": store.list_sessions(include_archived=True), "validation": store.validate_memory()}
                summary = f"inspected memory root={root.name}"
            else:
                cp_store = CheckpointStore(root)
                res = cp_store.prune_checkpoints(keep_last=args.keep_last, dry_run=not args.apply, approval=DEFAULT_MEMORY_APPROVAL)
                summary = (
                    f"status={res.get('status')} preserved={len(res.get('preserved', []))} "
                    f"would_delete={len(res.get('would_delete', []))} deleted={len(res.get('deleted', []))}"
                )
            _emit(res, fmt, summary)
            return 1 if res.get("status") == "error" else 0

        if args.command == "recovery":
            if args.recovery_cmd == "status":
                res = recovery_status(root)
                summary = f"status={res.get('status')} latest_checkpoint={res.get('latest_checkpoint_id')}"
            elif args.recovery_cmd == "plan":
                res = plan_recovery(
                    root,
                    checkpoint_id=args.checkpoint,
                    session_id=args.session,
                    budget_amount=args.budget,
                    budget_unit=args.unit,
                    reserve_output=args.reserve_output,
                    safety_margin=args.safety_margin,
                )
                conflict_total = ((res.get("conflicts") or {}).get("detected") or {}).get("total_conflicts", 0)
                summary = f"status={res.get('status')} steps={len(res.get('resume_plan', []))} conflicts={conflict_total}"
            elif args.recovery_cmd == "conflicts":
                cp_store = CheckpointStore(root)
                mem_store = MemoryStore(root, project_id=cp_store.project_id)
                latest = cp_store.load_latest_valid()
                cp_obj = latest.get("checkpoint") if isinstance(latest, dict) and isinstance(latest.get("checkpoint"), dict) else None
                sid = (cp_obj.get("session_id") if cp_obj else None) or mem_store.status().get("active_session_id")
                mem_records: list[dict[str, Any]] = []
                if isinstance(sid, str) and sid.strip():
                    loaded_sess = mem_store.read_session(sid.strip())
                    if loaded_sess.get("status") == "ready":
                        mem_records = list(loaded_sess.get("records") or ())
                proj_ids = [cp_store.project_id]
                if cp_obj and isinstance(cp_obj.get("project_id"), str):
                    proj_ids.append(cp_obj["project_id"])
                schema_vers = (
                    [{"component": "recovery", "version": cp_obj["schema_version"]}]
                    if cp_obj and "schema_version" in cp_obj else []
                )
                source_refs = list(cp_obj.get("file_refs") or ()) + list(cp_obj.get("symbol_refs") or ()) if cp_obj else []
                res = detect_conflicts(
                    records=mem_records,
                    decisions=list(cp_obj.get("decisions", [])) if cp_obj else [],
                    test_results=[cp_obj["test_evidence"]] if cp_obj and isinstance(cp_obj.get("test_evidence"), dict) else [],
                    source_refs=source_refs,
                    project_ids=proj_ids,
                    schema_versions=schema_vers,
                    task_states=list(cp_obj.get("task_states") or ()) if cp_obj and isinstance(cp_obj.get("task_states"), list) else [],
                    workflow_stages=list(cp_obj.get("workflow_stages") or ()) if cp_obj and isinstance(cp_obj.get("workflow_stages"), list) else [],
                    approvals=list(cp_obj.get("approvals") or ()) if cp_obj and isinstance(cp_obj.get("approvals"), list) else [],
                    platform_capabilities=list(cp_obj.get("platform_capabilities") or ()) if cp_obj and isinstance(cp_obj.get("platform_capabilities"), list) else [],
                )
                summary = f"conflicts={res.get('total_conflicts', len(res.get('conflicts', [])))}"
            else:
                res = validate_recovery_state(root)
                summary = f"status={res.get('status')} valid={res.get('valid', False)}"
            _emit(res, fmt, summary)
            return 1 if res.get("status") == "error" else 0

        if args.command == "handoff":
            if args.handoff_cmd == "preview":
                adapter = AgentixAdapter(root)
                res = adapter.handoff_preview()
                summary = f"status={res.get('status')} preview=read-only"
            elif args.handoff_cmd == "export":
                adapter = AgentixAdapter(root)
                fm = adapter.flowmap_status().get("data", {})
                project_id = args.project_id or CheckpointStore(root).project_id
                pkg = build_portable_handoff(
                    mode="cross-session",
                    source_role="A00-lead",
                    source_platform="antigravity",
                    project_id=project_id,
                    session_id="cli-export",
                    task_id=args.task_id,
                    objective=args.objective,
                    snapshot_id=fm.get("current_snapshot_id") if isinstance(fm, dict) else None,
                    next_action=args.next_action,
                )
                res = export_handoff(root, pkg, filename=args.filename, apply=bool(args.apply), approval=DEFAULT_MEMORY_APPROVAL)
                summary = f"status={res.get('status')} handoff_id={pkg.get('handoff_id')}"
            else:
                project_id = args.project_id or CheckpointStore(root).project_id
                res = import_handoff(root, Path(args.handoff_file), expected_project_id=project_id, apply=bool(args.apply), approval=DEFAULT_MEMORY_APPROVAL)
                summary = f"status={res.get('status')} applied={res.get('applied', False)}"
            _emit(res, fmt, summary)
            return 1 if res.get("status") in {"error", "blocked"} else 0

        parser.error(f"unknown command: {args.command}")
        return 1
    except (IntegrationError, KeyError, ValueError, OSError) as exc:
        safe_msg = redact_sensitive(str(exc))
        if fmt == "json":
            sys.stdout.write(dumps_deterministic(make_response(status="error", errors=[safe_msg])))
        else:
            sys.stderr.write(f"ERROR: {safe_msg}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
