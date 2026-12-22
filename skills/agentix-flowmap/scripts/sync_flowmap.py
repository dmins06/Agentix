"""Deterministic incremental and full synchronization engine for Agentix FlowMap."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any, Callable

try:
    from . import change_detector
    from . import check_freshness
    from . import dependency_graph as dep_graph_mod
    from . import file_fingerprint
    from . import flowmap_common as common
    from . import handoff_builder
    from . import impact_analyzer
    from . import state_manager
    from . import symbol_mapper
except ImportError:
    _SCRIPT_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import change_detector  # type: ignore[no-redef]
    import check_freshness  # type: ignore[no-redef]
    import dependency_graph as dep_graph_mod  # type: ignore[no-redef]
    import file_fingerprint  # type: ignore[no-redef]
    import flowmap_common as common  # type: ignore[no-redef]
    import handoff_builder  # type: ignore[no-redef]
    import impact_analyzer  # type: ignore[no-redef]
    import state_manager  # type: ignore[no-redef]
    import symbol_mapper  # type: ignore[no-redef]


DEFAULT_LIMITS = common.DEFAULT_LIMITS
FlowMapLimits = common.FlowMapLimits

VALID_SYNC_MODES = frozenset({"check", "dry-run", "apply"})

_FILE_MAP_REL_PATH = ".agentix/FILE_MAP.json"
_MERMAID_NODE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\[[^\[\]]+\]$")
_MERMAID_EDGE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*) -->\s*(?:\|[^|]+\|\s*)?([A-Za-z][A-Za-z0-9_]*)$")
_ARTIFACT_KEY_BY_PATH = {
    common.SYMBOL_MAP_REL_PATH: "symbol_map",
    common.DEPENDENCY_GRAPH_REL_PATH: "dependency_graph",
    common.OBSERVED_ARCH_REL_PATH: "observed_architecture",
    common.GENERATED_HANDOFF_REL_PATH: "generated_handoff",
}
_BASE_LIMITATIONS: tuple[str, ...] = (
    "Replacing individual files with os.replace is not a single kernel multi-file transaction; "
    ".agentix/snapshots/.sync-in-progress.json detects interrupted updates and triggers full recovery rebuild.",
    "Static analysis does not execute repository code and cannot capture dynamic imports, reflection, or runtime state.",
    "Human-authored artifacts (.agentix/{INDEX.md,PROJECT_CONTEXT.md,ARCHITECTURE.mmd,FILE_MAP.json,STATE.json,DECISIONS.md,HANDOFF.md}) are never modified.",
)


def _mermaid_diagram_errors(text: str) -> list[str]:
    """Validate Mermaid flowchart syntax matching scripts/validate_scaffold.py diagram_errors()."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("%%")
    ]
    if not lines or lines[0] != "flowchart TD":
        return ["diagram must start with flowchart TD"]

    nodes: set[str] = set()
    edges: list[tuple[str, str]] = []
    errors: list[str] = []
    seen_edge = False

    for line in lines[1:]:
        node = _MERMAID_NODE_RE.fullmatch(line)
        edge = _MERMAID_EDGE_RE.fullmatch(line)
        if node:
            node_id = node.group(1)
            if seen_edge:
                errors.append(f"diagram node declared after edge: {node_id}")
            if node_id in nodes:
                errors.append(f"duplicate diagram node: {node_id}")
            nodes.add(node_id)
        elif edge:
            seen_edge = True
            edges.append((edge.group(1), edge.group(2)))
        else:
            errors.append(f"unsupported diagram statement: {line}")

    if not nodes or not edges:
        errors.append("diagram needs nodes and relationships")
    if any(src not in nodes or dst not in nodes for src, dst in edges):
        errors.append("diagram edge references an undeclared node")
    return errors


def _validate_json_artifact(rel_path: str, content: str, *, limits: FlowMapLimits) -> list[str]:
    """Strictly validate serialized JSON artifact before writing."""
    errors: list[str] = []
    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > limits.max_output_bytes:
        errors.append(f"{rel_path}: exceeds max_output_bytes ({len(raw_bytes)} > {limits.max_output_bytes})")
        return errors

    try:
        parsed = json.loads(
            content,
            object_pairs_hook=common._strict_object_pairs,
            parse_constant=common._reject_json_constant,
        )
    except (json.JSONDecodeError, common.FlowMapError) as exc:
        errors.append(f"{rel_path}: invalid strict JSON: {exc}")
        return errors

    if not isinstance(parsed, dict):
        errors.append(f"{rel_path}: root JSON value must be an object")
        return errors

    version = parsed.get("schema_version")
    if isinstance(version, bool) or version != common.SCHEMA_VERSION:
        errors.append(f"{rel_path}: invalid schema_version {version!r} (expected {common.SCHEMA_VERSION})")

    if rel_path == common.SNAPSHOT_REL_PATH:
        errors.extend(f"{rel_path}: {err}" for err in check_freshness._validate_snapshot_schema(parsed))

    secret_lines = common.detect_secret_lines(content)
    if secret_lines:
        errors.append(f"{rel_path}: potential secret content detected on line(s) {secret_lines[:10]}")

    return errors


def _validate_text_artifact(rel_path: str, content: str, *, limits: FlowMapLimits) -> list[str]:
    """Validate Mermaid or Markdown candidate artifact before writing."""
    errors: list[str] = []
    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > limits.max_output_bytes:
        errors.append(f"{rel_path}: exceeds max_output_bytes ({len(raw_bytes)} > {limits.max_output_bytes})")
        return errors

    if rel_path.endswith(".mmd"):
        errors.extend(f"{rel_path}: {err}" for err in _mermaid_diagram_errors(content))

    secret_lines = common.detect_secret_lines(content)
    if secret_lines:
        errors.append(f"{rel_path}: potential secret content detected on line(s) {secret_lines[:10]}")

    return errors


def _validate_symbol_map_struct(data: Any) -> list[str]:
    """Validate previously persisted SYMBOL_MAP.json before reusing incrementally."""
    if not isinstance(data, dict):
        return ["SYMBOL_MAP.json root must be a JSON object"]
    errors: list[str] = []
    version = data.get("schema_version")
    if isinstance(version, bool) or version != common.SCHEMA_VERSION:
        errors.append(f"SYMBOL_MAP.json unsupported schema_version: {version!r}")
    if not isinstance(data.get("files"), dict):
        errors.append("SYMBOL_MAP.json missing files object")
    if not isinstance(data.get("parse_errors"), list):
        errors.append("SYMBOL_MAP.json missing parse_errors list")
    return errors


def _load_optional_json(root: Path, rel_path: str) -> tuple[Any | None, str | None]:
    """Safely load a JSON file if present; return (data, error_reason)."""
    try:
        _norm, path = common.safe_rel_path(root, rel_path)
    except common.FlowMapError as exc:
        return None, f"{rel_path}: path rejected ({exc})"
    if not path.exists():
        return None, None
    try:
        lst = os.lstat(path)
    except OSError as exc:
        return None, f"{rel_path}: stat failed ({type(exc).__name__})"
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return None, f"{rel_path}: not a regular file"
    try:
        return common.read_json_strict(path), None
    except common.FlowMapError as exc:
        return None, f"{rel_path}: {exc}"


def _recovery_marker_present(root: Path) -> bool:
    """Return True if an interrupted-sync recovery marker exists."""
    try:
        _norm, marker_path = common.safe_rel_path(root, common.RECOVERY_MARKER_REL_PATH)
    except common.FlowMapError:
        return True
    try:
        os.lstat(marker_path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _hash_existing_file(root: Path, rel_path: str) -> tuple[str | None, int | None]:
    """Return (sha256, bytes) for an existing regular file inside root, else (None, None)."""
    try:
        _norm, path = common.safe_rel_path(root, rel_path)
        lst = os.lstat(path)
    except (common.FlowMapError, OSError):
        return None, None
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return None, None
    try:
        hasher = hashlib.sha256()
        total = 0
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(path), flags)
        with os.fdopen(fd, "rb") as fh:
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
        return hasher.hexdigest(), total
    except OSError:
        return None, None


def _normalize_trailing_newline(text: str) -> str:
    return text if (not text or text.endswith("\n")) else f"{text}\n"


def _build_change_plan(root: Path, candidate_files: dict[str, str]) -> list[dict[str, Any]]:
    """Build deterministic change plan comparing candidate artifact bytes against disk."""
    plan: list[dict[str, Any]] = []
    for rel_path in sorted(candidate_files):
        content = _normalize_trailing_newline(candidate_files[rel_path])
        raw = content.encode("utf-8")
        digest = common.sha256_bytes(raw)
        existing_sha, _existing_bytes = _hash_existing_file(root, rel_path)
        if existing_sha is None:
            action = "create"
        elif existing_sha == digest:
            action = "unchanged"
        else:
            action = "update"
        plan.append({
            "path": rel_path,
            "action": action,
            "bytes": len(raw),
            "sha256": digest,
        })
    return plan


def _project_snapshot_git(git_info: dict[str, Any]) -> dict[str, Any]:
    """Project git metadata strictly onto Snapshot v1 schema (additionalProperties=false)."""
    return {
        "is_git_repo": bool(git_info.get("is_git_repo", False)),
        "head": git_info.get("head"),
        "branch": git_info.get("branch"),
        "detached": bool(git_info.get("detached", False)),
        "unborn": bool(git_info.get("unborn", False)),
        "dirty": bool(git_info.get("dirty", False)),
    }


def _artifact_entry(rel_path: str, content: str) -> dict[str, Any]:
    raw = _normalize_trailing_newline(content).encode("utf-8")
    return {
        "path": rel_path,
        "sha256": common.sha256_bytes(raw),
        "bytes": len(raw),
    }


def _build_snapshot_payload(
    *,
    repo_id: str,
    source_snapshot_id: str,
    sync_mode: str,
    changes: dict[str, Any],
    artifact_contents: dict[str, str],
    symbol_map: dict[str, Any],
    dep_graph: dict[str, Any],
    limitations: list[str],
) -> dict[str, Any]:
    """Build schema-compliant Snapshot v1 payload (excluding current.json from artifacts)."""
    artifacts: dict[str, dict[str, Any]] = {}
    for rel_path in sorted(artifact_contents):
        if rel_path == common.SNAPSHOT_REL_PATH:
            continue
        key = _ARTIFACT_KEY_BY_PATH.get(rel_path)
        if key is None:
            continue
        artifacts[key] = _artifact_entry(rel_path, artifact_contents[rel_path])

    sym_stats = symbol_map.get("stats", {})
    graph_stats = dep_graph.get("stats", {})
    truncated = bool(changes.get("stats", {}).get("truncated", False))

    capabilities = sorted({
        "atomic-artifact-write",
        "dependency-graph",
        "fingerprint-sha256",
        "git-change-detection" if changes.get("git", {}).get("is_git_repo") else "filesystem-change-detection",
        "impact-analysis",
        "incremental-sync",
        "mermaid-export",
        "recovery-marker",
        "secret-scan",
        "symbol-mapping",
    })

    return {
        "schema_version": common.SCHEMA_VERSION,
        "generator_version": common.GENERATOR_VERSION,
        "repository_id": repo_id,
        "source_snapshot_id": source_snapshot_id,
        "generated_at": common.utc_now_iso(),
        "generation_status": "partial" if truncated else "complete",
        "sync_mode": sync_mode,
        "git": _project_snapshot_git(changes.get("git", {})),
        "file_fingerprints": dict(sorted(changes.get("fingerprints", {}).items())),
        "excluded_summary": dict(sorted(changes.get("excluded_summary", {}).items())),
        "artifacts": dict(sorted(artifacts.items())),
        "capabilities": capabilities,
        "limitations": sorted(set(limitations)),
        "stats": {
            "bytes_read": int(sym_stats.get("bytes_read", 0)),
            "cycles_count": int(graph_stats.get("cycle_count", len(dep_graph.get("cycles", [])))),
            "edges_total": int(graph_stats.get("edges_total", len(dep_graph.get("edges", [])))),
            "files_deleted": int(sym_stats.get("files_deleted", 0)),
            "files_enumerated": int(changes.get("stats", {}).get("files_enumerated", 0)),
            "files_hashed": int(changes.get("stats", {}).get("files_hashed", 0)),
            "files_parsed": int(sym_stats.get("files_parsed", 0)),
            "files_reused": int(sym_stats.get("files_reused", 0)),
            "imports_extracted": int(sym_stats.get("imports_extracted", 0)),
            "nodes_total": int(graph_stats.get("nodes_total", len(dep_graph.get("nodes", {})))),
            "parse_errors": int(sym_stats.get("parse_errors", 0)),
            "symbols_extracted": int(sym_stats.get("symbols_extracted", 0)),
            "truncated": truncated,
            "unresolved_count": int(graph_stats.get("unresolved_count", len(dep_graph.get("unresolved_dependencies", [])))),
        },
    }


def _summarize_impact(impact: dict[str, Any]) -> dict[str, Any]:
    cs = impact.get("changed_symbols", {})
    return {
        "changed_files": len(impact.get("changed_files", [])),
        "deleted_files": len(impact.get("deleted_files", [])),
        "renamed_files": len(impact.get("renamed_files", [])),
        "symbols_added": len(cs.get("added", [])),
        "symbols_removed": len(cs.get("removed", [])),
        "symbols_modified": len(cs.get("modified", [])),
        "direct_impact": len(impact.get("direct_impact", [])),
        "transitive_impact": len(impact.get("transitive_impact", [])),
        "candidate_tests": len(impact.get("candidate_tests", [])),
        "candidate_docs": len(impact.get("candidate_docs", [])),
        "unresolved_relationships": len(impact.get("unresolved_relationships", [])),
        "confidence_summary": impact.get("confidence_summary", {}),
        "recommended_next_action": impact.get("recommended_next_action", ""),
    }


def _summarize_changes(changes: dict[str, Any]) -> dict[str, Any]:
    since = changes.get("since_snapshot", {})
    return {
        "added": list(since.get("added") or changes.get("added") or []),
        "modified": list(since.get("modified") or changes.get("modified") or []),
        "deleted": list(since.get("deleted") or changes.get("deleted") or []),
        "renamed": list(changes.get("renamed") or []),
        "renamed_inferred": list(since.get("renamed_inferred") or []),
        "config_changes": list(changes.get("config_changes") or []),
    }


def _remove_recovery_marker(root: Path) -> None:
    """Remove recovery marker safely after all writes succeed."""
    norm, marker_path = common.validate_write_target(root, common.RECOVERY_MARKER_REL_PATH)
    _ = norm
    try:
        os.unlink(marker_path)
    except FileNotFoundError:
        pass


def _expected_artifact_paths(include_handoff: bool) -> list[str]:
    paths = [
        common.SYMBOL_MAP_REL_PATH,
        common.DEPENDENCY_GRAPH_REL_PATH,
        common.OBSERVED_ARCH_REL_PATH,
    ]
    if include_handoff:
        paths.append(common.GENERATED_HANDOFF_REL_PATH)
    return sorted(paths)


def _check_existing_artifacts_ok(
    root: Path,
    prev_snap: dict[str, Any],
    *,
    include_handoff: bool,
) -> tuple[bool, list[str]]:
    """Verify every recorded and required generated artifact exists and matches SHA-256."""
    artifacts = prev_snap.get("artifacts")
    if not isinstance(artifacts, dict):
        return False, ["previous snapshot artifacts field missing or invalid"]

    missing, mismatches, reasons = check_freshness._verify_artifacts(root, artifacts)
    recorded_paths = {
        meta.get("path")
        for meta in artifacts.values()
        if isinstance(meta, dict) and isinstance(meta.get("path"), str)
    }
    for req_path in _expected_artifact_paths(include_handoff):
        if req_path not in recorded_paths:
            reasons.append(f"required generated artifact not tracked in snapshot: {req_path}")
    ok = not missing and not mismatches and all(p in recorded_paths for p in _expected_artifact_paths(include_handoff))
    return ok, reasons


def _make_result(
    *,
    status: str,
    mode: str,
    sync_mode: str,
    fallback_reason: str | None,
    recovery_needed: bool,
    repo_id: str,
    previous_snapshot_id: str | None,
    source_snapshot_id: str,
    retries_used: int,
    files_parsed: int,
    files_reused: int,
    files_deleted: int,
    bytes_read: int,
    change_plan: list[dict[str, Any]],
    validation_errors: list[str],
    changes_summary: dict[str, Any],
    impact_summary: dict[str, Any] | None,
    artifacts_written: list[str],
    snapshot_written: bool,
    reasons: list[str],
    limitations: list[str],
) -> dict[str, Any]:
    return {
        "status": status,
        "mode": mode,
        "sync_mode": sync_mode,
        "fallback_reason": fallback_reason,
        "recovery_needed": recovery_needed,
        "repository_id": repo_id,
        "previous_snapshot_id": previous_snapshot_id,
        "source_snapshot_id": source_snapshot_id,
        "retries_used": retries_used,
        "files_parsed": files_parsed,
        "files_reused": files_reused,
        "files_deleted": files_deleted,
        "bytes_read": bytes_read,
        "change_plan": change_plan,
        "validation": {
            "ok": not validation_errors,
            "errors": sorted(set(validation_errors)),
        },
        "changes_summary": changes_summary,
        "impact_summary": impact_summary,
        "artifacts_written": sorted(artifacts_written),
        "snapshot_written": snapshot_written,
        "reasons": reasons,
        "limitations": sorted(set(limitations)),
    }


def sync_flowmap(
    root: Path,
    *,
    mode: str = "dry-run",
    full: bool = False,
    include_handoff: bool = True,
    limits: FlowMapLimits = DEFAULT_LIMITS,
    _pre_commit_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Synchronize FlowMap generated artifacts and snapshot deterministically.

    Modes:
      - ``"check"``: strictly read-only freshness & plan check.
      - ``"dry-run"`` (default): strictly read-only full build/validation/plan without writing files.
      - ``"apply"``: validate all artifacts, re-verify source snapshot stability, write via recovery marker.
    """
    if mode not in VALID_SYNC_MODES:
        raise common.FlowMapError(f"invalid sync mode {mode!r}; expected one of {sorted(VALID_SYNC_MODES)}")

    root_resolved = Path(root).resolve()
    if not root_resolved.exists() or not root_resolved.is_dir():
        raise common.FlowMapError(f"repository root does not exist or is not a directory: {root}")

    repo_id = common.repository_id(root_resolved)
    recovery_needed = _recovery_marker_present(root_resolved)

    reasons: list[str] = []
    limitations: list[str] = list(_BASE_LIMITATIONS)
    fallback_reason: str | None = None
    effective_full = bool(full)

    if recovery_needed:
        effective_full = True
        fallback_reason = "recovery-marker-detected"
        reasons.append("interrupted sync recovery marker detected; forcing full rebuild")

    # Load previous snapshot and previous symbol map (read-only).
    raw_prev_snap, snap_load_err = _load_optional_json(root_resolved, common.SNAPSHOT_REL_PATH)
    prev_snap: dict[str, Any] | None = None
    prev_snap_id: str | None = None
    if snap_load_err is not None:
        effective_full = True
        fallback_reason = fallback_reason or "corrupt-snapshot"
        reasons.append(f"previous snapshot unreadable/corrupt; falling back to full rebuild ({snap_load_err})")
    elif raw_prev_snap is None:
        effective_full = True
        fallback_reason = fallback_reason or "missing-snapshot"
        reasons.append("no previous snapshot found; performing full rebuild")
    else:
        schema_errs = check_freshness._validate_snapshot_schema(raw_prev_snap)
        if schema_errs:
            effective_full = True
            fallback_reason = fallback_reason or "invalid-snapshot-schema"
            reasons.append(
                "previous snapshot failed schema validation; falling back to full rebuild: "
                + "; ".join(schema_errs[:5])
            )
        else:
            prev_snap = raw_prev_snap
            prev_snap_id = prev_snap.get("source_snapshot_id")

    raw_prev_sym, sym_load_err = _load_optional_json(root_resolved, common.SYMBOL_MAP_REL_PATH)
    prev_sym: dict[str, Any] | None = None
    if not effective_full:
        if sym_load_err is not None:
            effective_full = True
            fallback_reason = fallback_reason or "corrupt-symbol-map"
            reasons.append(f"previous SYMBOL_MAP.json unreadable/corrupt; falling back to full rebuild ({sym_load_err})")
        elif raw_prev_sym is None:
            effective_full = True
            fallback_reason = fallback_reason or "missing-symbol-map"
            reasons.append("previous SYMBOL_MAP.json missing; falling back to full rebuild")
        else:
            sym_errs = _validate_symbol_map_struct(raw_prev_sym)
            if sym_errs:
                effective_full = True
                fallback_reason = fallback_reason or "invalid-symbol-map-schema"
                reasons.append(
                    "previous SYMBOL_MAP.json invalid; falling back to full rebuild: "
                    + "; ".join(sym_errs[:5])
                )
            else:
                prev_sym = raw_prev_sym
    elif raw_prev_sym is not None and not _validate_symbol_map_struct(raw_prev_sym):
        prev_sym = raw_prev_sym

    # Load optional human-authored FILE_MAP.json strictly read-only (never written).
    raw_file_map, file_map_err = _load_optional_json(root_resolved, _FILE_MAP_REL_PATH)
    current_file_map: dict[str, Any] | None = raw_file_map if isinstance(raw_file_map, dict) else None
    if file_map_err is not None:
        limitations.append(f"FILE_MAP.json could not be parsed ({file_map_err})")

    max_retries = max(0, int(limits.max_sync_retries))
    last_snapshot_id = ""
    last_changes_summary: dict[str, Any] = _summarize_changes({})

    for attempt in range(max_retries + 1):
        changes = change_detector.detect_changes(root_resolved, previous_snapshot=prev_snap, limits=limits)
        curr_snap_id = str(changes["source_snapshot_id"])
        last_snapshot_id = curr_snap_id
        changes_summary = _summarize_changes(changes)
        last_changes_summary = changes_summary

        attempt_limitations = list(limitations)
        attempt_limitations.extend(changes.get("limitations", []))

        # Check no-op fast path (only when incremental, no recovery marker, valid baseline, and all artifacts intact).
        if not effective_full and prev_snap is not None and prev_sym is not None and not recovery_needed:
            artifacts_ok, artifact_reasons = _check_existing_artifacts_ok(
                root_resolved,
                prev_snap,
                include_handoff=include_handoff,
            )
            if (
                curr_snap_id == prev_snap_id
                and artifacts_ok
                and not changes.get("stats", {}).get("truncated", False)
            ):
                plan_paths = [*_expected_artifact_paths(include_handoff), common.SNAPSHOT_REL_PATH]
                unchanged_plan: list[dict[str, Any]] = []
                for rel_path in sorted(plan_paths):
                    sha, nbytes = _hash_existing_file(root_resolved, rel_path)
                    unchanged_plan.append({
                        "path": rel_path,
                        "action": "unchanged",
                        "bytes": int(nbytes or 0),
                        "sha256": str(sha or ""),
                    })
                reused_count = len(prev_sym.get("files", {}))
                return _make_result(
                    status="up-to-date",
                    mode=mode,
                    sync_mode="incremental",
                    fallback_reason=None,
                    recovery_needed=False,
                    repo_id=repo_id,
                    previous_snapshot_id=prev_snap_id,
                    source_snapshot_id=curr_snap_id,
                    retries_used=attempt,
                    files_parsed=0,
                    files_reused=reused_count,
                    files_deleted=0,
                    bytes_read=0,
                    change_plan=unchanged_plan,
                    validation_errors=[],
                    changes_summary=changes_summary,
                    impact_summary=None,
                    artifacts_written=[],
                    snapshot_written=False,
                    reasons=["source_snapshot_id and all generated artifacts match previous snapshot; skipping reparse"],
                    limitations=attempt_limitations,
                )
            if not artifacts_ok:
                reasons.extend(artifact_reasons)

        sync_mode = "full" if effective_full else "incremental"

        # Compute symbol map.
        if not effective_full and prev_sym is not None:
            since = changes.get("since_snapshot", {})
            inc_changed = sorted(set(since.get("added", [])) | set(since.get("modified", [])))
            inc_deleted = sorted(set(since.get("deleted", [])))
            curr_sym = symbol_mapper.map_symbols(
                root_resolved,
                changes["fingerprints"],
                source_snapshot_id=curr_snap_id,
                previous_symbol_map=prev_sym,
                changed_paths=inc_changed,
                deleted_paths=inc_deleted,
                limits=limits,
            )
        else:
            curr_sym = symbol_mapper.map_symbols(
                root_resolved,
                changes["fingerprints"],
                source_snapshot_id=curr_snap_id,
                limits=limits,
            )

        # Build dependency graph and Mermaid view.
        dep_graph = dep_graph_mod.build_dependency_graph(
            curr_sym,
            file_map=current_file_map,
            source_snapshot_id=curr_snap_id,
            limits=limits,
        )
        observed_mmd = dep_graph_mod.render_mermaid(
            dep_graph,
            title="Observed Repository Architecture",
            max_nodes=limits.max_mermaid_nodes,
            file_level_only=True,
        )

        # Compute impact report against previous symbol map (if available).
        impact = impact_analyzer.analyze_impact(
            prev_sym,
            curr_sym,
            dep_graph,
            changes,
            previous_file_map=None,
            current_file_map=current_file_map,
            limits=limits,
        )
        impact_summary = _summarize_impact(impact)

        artifact_contents: dict[str, str] = {
            common.SYMBOL_MAP_REL_PATH: common.dumps_deterministic(curr_sym),
            common.DEPENDENCY_GRAPH_REL_PATH: common.dumps_deterministic(dep_graph),
            common.OBSERVED_ARCH_REL_PATH: _normalize_trailing_newline(observed_mmd),
        }

        if include_handoff:
            provisional_snapshot = _build_snapshot_payload(
                repo_id=repo_id,
                source_snapshot_id=curr_snap_id,
                sync_mode=sync_mode,
                changes=changes,
                artifact_contents=artifact_contents,
                symbol_map=curr_sym,
                dep_graph=dep_graph,
                limitations=attempt_limitations,
            )
            freshness_ctx = {
                "repository_id": repo_id,
                "recorded_head": changes.get("git", {}).get("head"),
                "current_head": changes.get("git", {}).get("head"),
                "recorded_snapshot_id": curr_snap_id,
                "current_snapshot_id": curr_snap_id,
                "freshness_status": "fresh",
                "source_freshness": "fresh",
                "generated_map_integrity": "valid",
                "project_state_freshness": check_freshness._check_project_state_freshness(
                    root_resolved,
                    changes.get("git", {}).get("head"),
                ),
                "changed_summary": {
                    "added_count": len(changes_summary["added"]),
                    "modified_count": len(changes_summary["modified"]),
                    "deleted_count": len(changes_summary["deleted"]),
                    "renamed_count": len(changes_summary["renamed"]),
                    "config_changes_count": len(changes_summary["config_changes"]),
                    "added": changes_summary["added"][:50],
                    "modified": changes_summary["modified"][:50],
                    "deleted": changes_summary["deleted"][:50],
                    "renamed": changes_summary["renamed"][:50],
                    "config_changes": changes_summary["config_changes"][:50],
                },
                "missing_artifacts": [],
                "artifact_mismatches": [],
                "reasons": ["computed for candidate FlowMap handoff"],
                "recommended_next_action": impact.get("recommended_next_action", "no sync required"),
                "git": changes.get("git", {}),
                "capabilities": provisional_snapshot["capabilities"],
                "limitations": attempt_limitations,
            }
            state_obj = state_manager.load_project_state(
                root_resolved,
                snapshot=provisional_snapshot,
                freshness=freshness_ctx,
            )
            handoff_md = handoff_builder.build_handoff(
                root_resolved,
                state=state_obj,
                freshness=freshness_ctx,
                impact=impact,
            )
            artifact_contents[common.GENERATED_HANDOFF_REL_PATH] = _normalize_trailing_newline(handoff_md)

        # Build final snapshot payload recording exact hashes/bytes of all generated artifacts.
        snapshot_payload = _build_snapshot_payload(
            repo_id=repo_id,
            source_snapshot_id=curr_snap_id,
            sync_mode=sync_mode,
            changes=changes,
            artifact_contents=artifact_contents,
            symbol_map=curr_sym,
            dep_graph=dep_graph,
            limitations=attempt_limitations,
        )
        all_candidates = dict(artifact_contents)
        all_candidates[common.SNAPSHOT_REL_PATH] = common.dumps_deterministic(snapshot_payload)

        # Strictly validate ALL candidate artifacts before any write.
        validation_errors: list[str] = []
        for rel_path in sorted(all_candidates):
            content = all_candidates[rel_path]
            if rel_path.endswith(".json"):
                validation_errors.extend(_validate_json_artifact(rel_path, content, limits=limits))
            else:
                validation_errors.extend(_validate_text_artifact(rel_path, content, limits=limits))

        change_plan = _build_change_plan(root_resolved, all_candidates)
        sym_stats = curr_sym.get("stats", {})

        if validation_errors:
            return _make_result(
                status="validation-failed",
                mode=mode,
                sync_mode=sync_mode,
                fallback_reason=fallback_reason,
                recovery_needed=recovery_needed,
                repo_id=repo_id,
                previous_snapshot_id=prev_snap_id,
                source_snapshot_id=curr_snap_id,
                retries_used=attempt,
                files_parsed=int(sym_stats.get("files_parsed", 0)),
                files_reused=int(sym_stats.get("files_reused", 0)),
                files_deleted=int(sym_stats.get("files_deleted", 0)),
                bytes_read=int(sym_stats.get("bytes_read", 0)),
                change_plan=change_plan,
                validation_errors=validation_errors,
                changes_summary=changes_summary,
                impact_summary=impact_summary,
                artifacts_written=[],
                snapshot_written=False,
                reasons=reasons + ["candidate artifact validation failed; no files written"],
                limitations=attempt_limitations,
            )

        if mode in {"check", "dry-run"}:
            return _make_result(
                status="planned",
                mode=mode,
                sync_mode=sync_mode,
                fallback_reason=fallback_reason,
                recovery_needed=recovery_needed,
                repo_id=repo_id,
                previous_snapshot_id=prev_snap_id,
                source_snapshot_id=curr_snap_id,
                retries_used=attempt,
                files_parsed=int(sym_stats.get("files_parsed", 0)),
                files_reused=int(sym_stats.get("files_reused", 0)),
                files_deleted=int(sym_stats.get("files_deleted", 0)),
                bytes_read=int(sym_stats.get("bytes_read", 0)),
                change_plan=change_plan,
                validation_errors=[],
                changes_summary=changes_summary,
                impact_summary=impact_summary,
                artifacts_written=[],
                snapshot_written=False,
                reasons=reasons + [f"{mode} mode completed without writing files"],
                limitations=attempt_limitations,
            )

        # mode == "apply": re-verify source snapshot stability before committing.
        if _pre_commit_hook is not None:
            _pre_commit_hook()

        recheck_scan = file_fingerprint.scan_repository(root_resolved, limits=limits)
        recheck_snap_id = file_fingerprint.compute_source_snapshot_id(recheck_scan["fingerprints"])
        if recheck_snap_id != curr_snap_id:
            if attempt < max_retries:
                reasons.append(
                    f"source changed during sync (attempt {attempt + 1}); retrying"
                )
                continue
            return _make_result(
                status="concurrent-modification-aborted",
                mode=mode,
                sync_mode=sync_mode,
                fallback_reason=fallback_reason,
                recovery_needed=recovery_needed,
                repo_id=repo_id,
                previous_snapshot_id=prev_snap_id,
                source_snapshot_id=recheck_snap_id,
                retries_used=attempt,
                files_parsed=int(sym_stats.get("files_parsed", 0)),
                files_reused=int(sym_stats.get("files_reused", 0)),
                files_deleted=int(sym_stats.get("files_deleted", 0)),
                bytes_read=int(sym_stats.get("bytes_read", 0)),
                change_plan=change_plan,
                validation_errors=[],
                changes_summary=changes_summary,
                impact_summary=impact_summary,
                artifacts_written=[],
                snapshot_written=False,
                reasons=reasons + [
                    "source files changed concurrently during sync; aborted without modifying snapshot"
                ],
                limitations=attempt_limitations,
            )

        # Commit phase: write recovery marker, then generated artifacts, then snapshot, then remove marker.
        marker_payload = {
            "schema_version": common.SCHEMA_VERSION,
            "source_snapshot_id": curr_snap_id,
            "sync_mode": sync_mode,
            "started_at": common.utc_now_iso(),
            "target_paths": sorted(all_candidates),
        }
        common.atomic_write_text(
            root_resolved,
            common.RECOVERY_MARKER_REL_PATH,
            common.dumps_deterministic(marker_payload),
        )

        written_paths: list[str] = []
        recorded_artifacts: dict[str, dict[str, Any]] = {}
        for rel_path in sorted(artifact_contents):
            meta = common.atomic_write_text(root_resolved, rel_path, artifact_contents[rel_path])
            written_paths.append(meta["path"])
            art_key = _ARTIFACT_KEY_BY_PATH.get(rel_path)
            if art_key is not None:
                recorded_artifacts[art_key] = meta

        # Guarantee current.json stores exact SHA-256 and byte counts returned from writes.
        snapshot_payload["artifacts"] = dict(sorted(recorded_artifacts.items()))
        snapshot_text = common.dumps_deterministic(snapshot_payload)
        common.atomic_write_text(root_resolved, common.SNAPSHOT_REL_PATH, snapshot_text)
        written_paths.append(common.SNAPSHOT_REL_PATH)

        # Remove recovery marker only after all writes succeeded.
        _remove_recovery_marker(root_resolved)

        return _make_result(
            status="synced",
            mode=mode,
            sync_mode=sync_mode,
            fallback_reason=fallback_reason,
            recovery_needed=recovery_needed,
            repo_id=repo_id,
            previous_snapshot_id=prev_snap_id,
            source_snapshot_id=curr_snap_id,
            retries_used=attempt,
            files_parsed=int(sym_stats.get("files_parsed", 0)),
            files_reused=int(sym_stats.get("files_reused", 0)),
            files_deleted=int(sym_stats.get("files_deleted", 0)),
            bytes_read=int(sym_stats.get("bytes_read", 0)),
            change_plan=change_plan,
            validation_errors=[],
            changes_summary=changes_summary,
            impact_summary=impact_summary,
            artifacts_written=written_paths,
            snapshot_written=True,
            reasons=reasons + [f"{sync_mode} sync completed and snapshot updated"],
            limitations=attempt_limitations,
        )

    # Defensive fallback (unreachable because loop always returns).
    return _make_result(
        status="concurrent-modification-aborted",
        mode=mode,
        sync_mode="full" if effective_full else "incremental",
        fallback_reason=fallback_reason,
        recovery_needed=recovery_needed,
        repo_id=repo_id,
        previous_snapshot_id=prev_snap_id,
        source_snapshot_id=last_snapshot_id,
        retries_used=max_retries,
        files_parsed=0,
        files_reused=0,
        files_deleted=0,
        bytes_read=0,
        change_plan=[],
        validation_errors=[],
        changes_summary=last_changes_summary,
        impact_summary=None,
        artifacts_written=[],
        snapshot_written=False,
        reasons=reasons + ["sync retries exhausted"],
        limitations=limitations,
    )


def _format_text(result: dict[str, Any]) -> str:
    lines = [
        f"status: {result['status']}",
        f"mode: {result['mode']} (sync_mode={result['sync_mode']})",
        f"source_snapshot_id: {result['source_snapshot_id']}",
        f"previous_snapshot_id: {result['previous_snapshot_id'] or 'none'}",
        f"files: parsed={result['files_parsed']} reused={result['files_reused']} deleted={result['files_deleted']} bytes_read={result['bytes_read']}",
        f"recovery_needed: {result['recovery_needed']}",
        f"snapshot_written: {result['snapshot_written']}",
    ]
    if result.get("fallback_reason"):
        lines.append(f"fallback_reason: {result['fallback_reason']}")
    if result.get("change_plan"):
        lines.append("change_plan:")
        for entry in result["change_plan"]:
            lines.append(f"  - [{entry['action']}] {entry['path']} ({entry['bytes']} bytes)")
    if result["validation"]["errors"]:
        lines.append("validation_errors:")
        for err in result["validation"]["errors"]:
            lines.append(f"  - {err}")
    for reason in result.get("reasons", []):
        lines.append(f"reason: {reason}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronize Agentix FlowMap generated artifacts")
    parser.add_argument("--root", default=".", help="Repository root directory")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--check", action="store_true", help="Check freshness without writing files")
    mode_group.add_argument("--dry-run", action="store_true", help="Plan and validate sync without writing files (default)")
    mode_group.add_argument("--apply", action="store_true", help="Apply validated updates to generated artifacts and snapshot")
    parser.add_argument("--full", action="store_true", help="Force full rebuild instead of incremental sync")
    parser.add_argument("--no-handoff", action="store_true", help="Skip generating GENERATED_HANDOFF.md")
    parser.add_argument("--format", dest="fmt", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    mode = "dry-run"
    if args.check:
        mode = "check"
    elif args.apply:
        mode = "apply"

    try:
        result = sync_flowmap(
            Path(args.root),
            mode=mode,
            full=args.full,
            include_handoff=not args.no_handoff,
        )
    except common.FlowMapError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.fmt == "json":
        sys.stdout.write(common.dumps_deterministic(result))
    else:
        sys.stdout.write(_format_text(result))

    status = result["status"]
    if status in {"validation-failed", "concurrent-modification-aborted"}:
        return 2
    if mode == "check" and status != "up-to-date":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
