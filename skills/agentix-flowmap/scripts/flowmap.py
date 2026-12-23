#!/usr/bin/env python3
"""Unified local CLI for the Agentix Phase 3 FlowMap Automation Engine.

Read-only by default. Only `sync --apply` and `handoff --apply` write inside
`.agentix/snapshots/` and `.agentix/generated/`.
Exit codes: 0 ok | 1 error/validation failure | 2 strict freshness/drift gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from change_detector import detect_changes
from check_freshness import check_freshness
from context_selector import select_context
from dependency_graph import (
    build_dependency_graph,
    direct_dependencies,
    render_mermaid,
    reverse_dependencies,
    transitive_dependencies,
)
from detect_drift import detect_drift
from file_fingerprint import scan_repository
from flowmap_common import (
    DEFAULT_LIMITS,
    DEPENDENCY_GRAPH_REL_PATH,
    GENERATED_HANDOFF_REL_PATH,
    OBSERVED_ARCH_REL_PATH,
    SNAPSHOT_REL_PATH,
    SYMBOL_MAP_REL_PATH,
    FlowMapError,
    dumps_deterministic,
    normalize_rel_path,
    read_json_strict,
    safe_rel_path,
    sha256_bytes,
)
from handoff_builder import build_handoff, write_handoff
from impact_analyzer import analyze_impact
from state_manager import load_project_state
from symbol_mapper import analyze_file, build_module_index, map_symbols
from sync_flowmap import sync_flowmap


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_optional_json(root: Path, rel_path: str) -> dict[str, Any] | None:
    try:
        _, full = safe_rel_path(root, rel_path, must_exist=True)
        data = read_json_strict(full)
        return data if isinstance(data, dict) else None
    except FlowMapError:
        return None


def _emit(payload: Any, output_format: str, text_summary: str) -> None:
    if output_format == "json":
        sys.stdout.write(dumps_deterministic(payload))
    else:
        sys.stdout.write(text_summary.rstrip() + "\n")


def _validate_flowmap_artifacts(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    checked: list[str] = []

    snap_path = root / SNAPSHOT_REL_PATH
    if not snap_path.is_file():
        return {
            "status": "missing",
            "errors": [f"missing snapshot: {SNAPSHOT_REL_PATH}"],
            "warnings": [],
            "checked": [],
        }
    try:
        snap = read_json_strict(snap_path)
    except FlowMapError as exc:
        return {"status": "failed", "errors": [str(exc)], "warnings": [], "checked": [SNAPSHOT_REL_PATH]}

    checked.append(SNAPSHOT_REL_PATH)
    if not isinstance(snap, dict) or snap.get("schema_version") != 1:
        errors.append("snapshot schema_version must be integer 1")
    else:
        for req in ("generator_version", "repository_id", "source_snapshot_id", "generated_at",
                    "generation_status", "sync_mode", "git", "file_fingerprints", "artifacts",
                    "capabilities", "limitations"):
            if req not in snap:
                errors.append(f"snapshot missing required field: {req}")
        artifacts = snap.get("artifacts", {})
        if isinstance(artifacts, dict):
            for key, meta in sorted(artifacts.items()):
                rel = meta.get("path", "")
                try:
                    _, p = safe_rel_path(root, rel, must_exist=True)
                    raw = p.read_bytes()
                    digest = sha256_bytes(raw)
                    checked.append(rel)
                    if digest != meta.get("sha256"):
                        errors.append(f"artifact digest mismatch: {rel}")
                    if len(raw) != meta.get("bytes"):
                        errors.append(f"artifact byte-size mismatch: {rel}")
                except FlowMapError as exc:
                    errors.append(f"artifact invalid ({key}): {exc}")

    # Validate strict JSON on generated JSON artifacts
    for rel in (SYMBOL_MAP_REL_PATH, DEPENDENCY_GRAPH_REL_PATH):
        p = root / rel
        if p.is_file():
            try:
                obj = read_json_strict(p)
                if not isinstance(obj, dict) or obj.get("schema_version") != 1:
                    errors.append(f"{rel}: schema_version must be 1")
            except FlowMapError as exc:
                errors.append(str(exc))

    # Validate observed Mermaid syntax matches flowchart TD contract
    mmd = root / OBSERVED_ARCH_REL_PATH
    if mmd.is_file():
        lines = [ln.strip() for ln in mmd.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("%%")]
        if not lines or lines[0] != "flowchart TD":
            errors.append(f"{OBSERVED_ARCH_REL_PATH}: must start with flowchart TD")

    # Validate no recovery marker left behind
    marker = root / ".agentix/snapshots/.sync-in-progress.json"
    if marker.exists():
        warnings.append("interrupted sync recovery marker present; run sync --full --apply")

    # Validate generated handoff contains no file:/// links
    handoff = root / GENERATED_HANDOFF_REL_PATH
    if handoff.is_file() and "file:///" in handoff.read_text(encoding="utf-8"):
        errors.append(f"{GENERATED_HANDOFF_REL_PATH}: contains forbidden file:/// link")

    return {
        "status": "passed" if not errors else "failed",
        "checked": sorted(set(checked)),
        "errors": errors,
        "warnings": warnings,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentix FlowMap Automation Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", type=Path, default=_default_root())
        p.add_argument("--format", dest="output_format", choices=("json", "text"), default="json")

    p_status = sub.add_parser("status", help="Read-only freshness check")
    add_common(p_status)
    p_status.add_argument("--fail-on-stale", action="store_true")

    p_changes = sub.add_parser("changes", help="Detect Git and snapshot changes")
    add_common(p_changes)

    p_symbols = sub.add_parser("symbols", help="Extract symbols via Python AST / lexical adapters")
    add_common(p_symbols)
    p_symbols.add_argument("--file", dest="rel_file")

    p_deps = sub.add_parser("dependencies", help="Inspect dependency graph")
    add_common(p_deps)
    p_deps.add_argument("--file", dest="rel_file")
    p_deps.add_argument("--direction", choices=("forward", "reverse", "both"), default="both")
    p_deps.add_argument("--mermaid", action="store_true")
    p_deps.add_argument("--max-nodes", type=int, default=40)

    p_impact = sub.add_parser("impact", help="Analyze change impact and candidate tests (supports --target on clean trees)")
    add_common(p_impact)
    p_impact.add_argument("--target", dest="targets", action="append", default=[], help="Hypothetical changed rel path (repeatable; works on clean trees)")
    p_impact.add_argument("--compact", action="store_true", help="Emit compact impact summary without full symbol diffs")

    p_sync = sub.add_parser("sync", help="Synchronize generated FlowMap artifacts")
    add_common(p_sync)
    mode_grp = p_sync.add_mutually_exclusive_group()
    mode_grp.add_argument("--check", action="store_true")
    mode_grp.add_argument("--dry-run", action="store_true")
    mode_grp.add_argument("--apply", action="store_true")
    p_sync.add_argument("--full", action="store_true")
    p_sync.add_argument("--no-handoff", action="store_true")

    p_drift = sub.add_parser("drift", help="Detect drift between human maps and static evidence")
    add_common(p_drift)
    p_drift.add_argument("--fail-on-drift", action="store_true")

    p_ctx = sub.add_parser("context", help="Select bounded, provenance-tagged task context")
    add_common(p_ctx)
    p_ctx.add_argument("--task", required=True)
    p_ctx.add_argument("--file", dest="files", action="append", default=[])
    p_ctx.add_argument("--symbol", dest="symbols", action="append", default=[])
    p_ctx.add_argument("--constraint", dest="constraints", action="append", default=[])
    p_ctx.add_argument("--knowledge")
    p_ctx.add_argument("--budget", type=int, default=8192)
    p_ctx.add_argument("--reserve-output", type=int, default=0)
    p_ctx.add_argument("--level", choices=("overview", "metadata", "signatures", "dependencies", "ranges", "full"), default="signatures")
    p_ctx.add_argument("--require-fresh", action="store_true")

    p_handoff = sub.add_parser("handoff", help="Build compact generated handoff")
    add_common(p_handoff)
    h_grp = p_handoff.add_mutually_exclusive_group()
    h_grp.add_argument("--dry-run", action="store_true")
    h_grp.add_argument("--apply", action="store_true")
    p_handoff.add_argument("--task-focus")

    p_val = sub.add_parser("validate", help="Validate generated snapshot and artifacts")
    add_common(p_val)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    fmt = args.output_format

    try:
        if args.command == "status":
            res = check_freshness(root, limits=DEFAULT_LIMITS)
            summary = (
                f"freshness={res['freshness_status']} source={res['source_freshness']} "
                f"artifacts={res['generated_map_integrity']} state={res['project_state_freshness']} "
                f"head={res['current_head']}"
            )
            _emit(res, fmt, summary)
            if args.fail_on_stale and res["freshness_status"] != "fresh":
                return 2
            return 0

        if args.command == "changes":
            prev = _load_optional_json(root, SNAPSHOT_REL_PATH)
            res = detect_changes(root, previous_snapshot=prev, limits=DEFAULT_LIMITS)
            summary = (
                f"mode={res['mode']} changed={len(res['changed_paths'])} "
                f"deleted={len(res['deleted_paths'])} renamed={len(res['renamed'])} "
                f"snapshot={res['source_snapshot_id'][:12]}"
            )
            _emit(res, fmt, summary)
            return 0

        if args.command == "symbols":
            scan = scan_repository(root, limits=DEFAULT_LIMITS)
            if args.rel_file:
                py_paths = [p for p, m in scan["fingerprints"].items() if m["language"] == "python"]
                idx = build_module_index(py_paths)
                res = analyze_file(root, args.rel_file, module_index=idx, limits=DEFAULT_LIMITS)
                summary = f"file={res['path']} adapter={res['adapter']} symbols={len(res['symbols'])} imports={len(res['imports'])}"
            else:
                res = map_symbols(root, scan["fingerprints"], limits=DEFAULT_LIMITS)
                st = res["stats"]
                summary = f"mode={res['analysis_mode']} files={len(res['files'])} parsed={st.get('files_parsed', 0)} symbols={st.get('symbols_extracted', 0)}"
            _emit(res, fmt, summary)
            return 0

        if args.command == "dependencies":
            sym = _load_optional_json(root, SYMBOL_MAP_REL_PATH)
            fmap = _load_optional_json(root, ".agentix/FILE_MAP.json")
            if sym is None:
                scan = scan_repository(root, limits=DEFAULT_LIMITS)
                sym = map_symbols(root, scan["fingerprints"], limits=DEFAULT_LIMITS)
            graph = _load_optional_json(root, DEPENDENCY_GRAPH_REL_PATH) or build_dependency_graph(sym, file_map=fmap, limits=DEFAULT_LIMITS)
            if args.mermaid:
                sys.stdout.write(render_mermaid(graph, max_nodes=args.max_nodes, file_level_only=True))
                return 0
            if args.rel_file:
                node_id = normalize_rel_path(args.rel_file)
                if args.direction == "forward":
                    res = {"node": node_id, "direction": "forward", "direct": direct_dependencies(graph, node_id), "transitive": transitive_dependencies(graph, node_id, direction="forward")}
                elif args.direction == "reverse":
                    res = {"node": node_id, "direction": "reverse", "direct": reverse_dependencies(graph, node_id), "transitive": transitive_dependencies(graph, node_id, direction="reverse")}
                else:
                    res = {
                        "node": node_id,
                        "direction": "both",
                        "forward": transitive_dependencies(graph, node_id, direction="forward"),
                        "reverse": transitive_dependencies(graph, node_id, direction="reverse"),
                    }
                summary = f"node={node_id} direction={args.direction}"
            else:
                res = graph
                st = graph.get("stats", {})
                summary = f"nodes={len(graph['nodes'])} edges={len(graph['edges'])} cycles={len(graph['cycles'])} unresolved={len(graph['unresolved_dependencies'])} stats={st}"
            _emit(res, fmt, summary)
            return 0

        if args.command == "impact":
            prev_snap = _load_optional_json(root, SNAPSHOT_REL_PATH)
            prev_sym = _load_optional_json(root, SYMBOL_MAP_REL_PATH)
            fmap = _load_optional_json(root, ".agentix/FILE_MAP.json")
            changes = detect_changes(root, previous_snapshot=prev_snap, limits=DEFAULT_LIMITS)
            norm_targets: list[str] = []
            if args.targets:
                norm_targets = sorted({normalize_rel_path(t) for t in args.targets})
                merged_changed = sorted(set(changes.get("changed_paths", [])) | set(norm_targets))
                changes = {**changes, "changed_paths": merged_changed, "mode": f"{changes.get('mode', 'git')}+target"}
            clean_target_only = bool(
                norm_targets
                and not changes.get("deleted_paths")
                and prev_snap is not None
                and prev_sym is not None
                and set(changes.get("changed_paths", [])) == set(norm_targets)
            )
            curr_sym = (
                prev_sym
                if clean_target_only
                else map_symbols(root, changes["fingerprints"], source_snapshot_id=changes["source_snapshot_id"], limits=DEFAULT_LIMITS)
            )
            graph = (
                (_load_optional_json(root, DEPENDENCY_GRAPH_REL_PATH) if clean_target_only else None)
                or build_dependency_graph(curr_sym, file_map=fmap, source_snapshot_id=changes["source_snapshot_id"], limits=DEFAULT_LIMITS)
            )
            res = analyze_impact(prev_sym, curr_sym, graph, changes, previous_file_map=fmap, current_file_map=fmap, limits=DEFAULT_LIMITS)
            if args.compact:
                res = {
                    "changed_files": res["changed_files"],
                    "direct_impact": [x.get("path") or x.get("node_id") for x in res["direct_impact"][:25]],
                    "transitive_impact": [x.get("path") or x.get("node_id") for x in res["transitive_impact"][:25]],
                    "candidate_tests": [x.get("path") for x in res["candidate_tests"][:20]],
                    "candidate_docs": [x.get("path") for x in res["candidate_docs"][:15]],
                    "recommended_next_action": res["recommended_next_action"],
                    "truncated": (
                        len(res["direct_impact"]) > 25
                        or len(res["transitive_impact"]) > 25
                        or len(res["candidate_tests"]) > 20
                        or len(res["candidate_docs"]) > 15
                    ),
                }
            summary = f"changed_files={len(res['changed_files'])} direct={len(res['direct_impact'])} transitive={len(res['transitive_impact'])} tests={len(res['candidate_tests'])}"
            _emit(res, fmt, summary)
            return 0

        if args.command == "sync":
            mode = "apply" if args.apply else ("check" if args.check else "dry-run")
            res = sync_flowmap(root, mode=mode, full=args.full, include_handoff=not args.no_handoff, limits=DEFAULT_LIMITS)
            summary = f"status={res['status']} mode={mode} sync_mode={res.get('sync_mode')} files_parsed={res.get('files_parsed', 0)} files_reused={res.get('files_reused', 0)} bytes_read={res.get('bytes_read', 0)}"
            _emit(res, fmt, summary)
            return 1 if res["status"] in {"failed", "concurrent-modification-aborted", "validation-failed"} else 0

        if args.command == "drift":
            res = detect_drift(root, limits=DEFAULT_LIMITS)
            summary = f"status={res['status']} findings={len(res['findings'])} summary={res['summary']}"
            _emit(res, fmt, summary)
            if args.fail_on_drift and res["summary"].get("by_severity", {}).get("error", 0) > 0:
                return 2
            return 0

        if args.command == "context":
            snap = _load_optional_json(root, SNAPSHOT_REL_PATH)
            sym = _load_optional_json(root, SYMBOL_MAP_REL_PATH)
            graph = _load_optional_json(root, DEPENDENCY_GRAPH_REL_PATH)
            fresh = check_freshness(root, limits=DEFAULT_LIMITS)
            state = load_project_state(root, snapshot=snap, freshness=fresh)
            res = select_context(
                root,
                task=args.task,
                explicit_files=args.files or None,
                explicit_symbols=args.symbols or None,
                symbol_map=sym,
                dependency_graph=graph,
                state=state,
                freshness=fresh,
                knowledge_query=args.knowledge,
                constraints=args.constraints or None,
                budget_bytes=args.budget,
                reserve_output_bytes=args.reserve_output,
                require_fresh=args.require_fresh,
                loading_level=args.level,
            )
            summary = (
                f"status={res['status']} used={res['used_bytes']}/{res['budget_bytes']}B "
                f"approx_tokens={res['estimated_tokens']} items={len(res.get('items', []))}"
            )
            _emit(res, fmt, summary)
            return 0

        if args.command == "handoff":
            snap = _load_optional_json(root, SNAPSHOT_REL_PATH)
            fresh = check_freshness(root, limits=DEFAULT_LIMITS)
            state = load_project_state(root, snapshot=snap, freshness=fresh)
            content = build_handoff(root, state=state, freshness=fresh, task_focus=args.task_focus)
            res = write_handoff(root, content, apply=bool(args.apply))
            if fmt == "json":
                _emit({**res, "bytes": len(content.encode("utf-8"))}, fmt, "")
            else:
                sys.stdout.write(content)
            return 0

        if args.command == "validate":
            res = _validate_flowmap_artifacts(root)
            summary = f"status={res['status']} checked={len(res['checked'])} errors={len(res['errors'])} warnings={len(res['warnings'])}"
            _emit(res, fmt, summary)
            return 0 if res["status"] == "passed" else 1

        parser.error(f"unknown command: {args.command}")
        return 1
    except FlowMapError as exc:
        if fmt == "json":
            sys.stdout.write(dumps_deterministic({"status": "error", "error": str(exc)}))
        else:
            sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
