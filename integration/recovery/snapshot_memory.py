"""Snapshot-aware selective invalidation, source-range recovery, and test freshness classification."""

from __future__ import annotations

from collections import deque
from typing import Any

from .contracts import (
    SNAPSHOT_MEMORY_STATES,
    TEST_FRESHNESS_STATES,
    IntegrationError,
    RecoveryError,
    normalize_rel_path,
)
from .security import redact_secrets, validate_test_evidence_strict

_FINGERPRINT_KEYS = ("sha256", "fingerprint", "content_hash", "hash", "digest")
_SNAPSHOT_ID_KEYS = ("snapshot_id", "source_snapshot_id", "id")
_RENAME_FROM_KEYS = ("from", "old", "old_path", "source", "src")
_RENAME_TO_KEYS = ("to", "new", "new_path", "dest", "dst")


def _safe_norm_path(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return normalize_rel_path(raw.strip())
    except IntegrationError:
        return None


def _extract_snapshot_id(snapshot: dict[str, Any] | None) -> str | None:
    if not isinstance(snapshot, dict):
        return None
    for key in _SNAPSHOT_ID_KEYS:
        val = snapshot.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_fp_value(entry: Any) -> str | None:
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    if isinstance(entry, dict):
        for key in _FINGERPRINT_KEYS:
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_snapshot_files(snapshot: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(snapshot, dict):
        return {}
    out: dict[str, str] = {}
    for container_key in ("files", "file_fingerprints", "fingerprints"):
        raw = snapshot.get(container_key)
        if isinstance(raw, dict):
            for path_raw, fp_raw in raw.items():
                norm = _safe_norm_path(path_raw)
                fp = _extract_fp_value(fp_raw)
                if norm and fp:
                    out[norm] = fp
        elif isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                norm = _safe_norm_path(item.get("path"))
                fp = _extract_fp_value(item)
                if norm and fp:
                    out[norm] = fp
    return out


def _extract_record_id(record: dict[str, Any], index: int) -> str:
    for key in ("record_id", "id"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return f"record-{index}"


def _extract_record_paths_and_fps(record: dict[str, Any]) -> tuple[list[str], dict[str, str], bool]:
    paths: set[str] = set()
    fps: dict[str, str] = {}
    has_invalid = False

    def _add_path(raw: Any, fp_source: Any = None) -> None:
        nonlocal has_invalid
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return
        norm = _safe_norm_path(raw)
        if norm is None:
            has_invalid = True
            return
        paths.add(norm)
        if fp_source is not None:
            fp = _extract_fp_value(fp_source)
            if fp:
                fps[norm] = fp

    source_refs = record.get("source_refs")
    if isinstance(source_refs, (list, tuple)):
        for ref in source_refs:
            if isinstance(ref, str):
                _add_path(ref)
            elif isinstance(ref, dict):
                _add_path(ref.get("path"), ref)

    for key in ("files", "relevant_files", "source_paths", "paths", "affected_paths"):
        val = record.get(key)
        if isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str):
                    _add_path(item)
                elif isinstance(item, dict):
                    _add_path(item.get("path"), item)
        elif isinstance(val, dict):
            for p_raw, fp_raw in val.items():
                _add_path(p_raw, fp_raw)

    for key in ("file", "path", "source_path"):
        val = record.get(key)
        if val is not None:
            _add_path(val)

    for fp_key in ("file_fingerprints", "fingerprints"):
        raw_fps = record.get(fp_key)
        if isinstance(raw_fps, dict):
            for p_raw, fp_raw in raw_fps.items():
                _add_path(p_raw, fp_raw)

    return sorted(paths), fps, has_invalid


def _parse_renames(renamed_files: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in renamed_files:
        if not isinstance(item, dict):
            continue
        src_raw: Any = None
        dst_raw: Any = None
        for k in _RENAME_FROM_KEYS:
            if k in item:
                src_raw = item[k]
                break
        for k in _RENAME_TO_KEYS:
            if k in item:
                dst_raw = item[k]
                break
        src = _safe_norm_path(src_raw)
        dst = _safe_norm_path(dst_raw)
        if src and dst and src != dst:
            mapping[src] = dst
    return mapping


def _add_reverse_edge(adj: dict[str, set[str]], dependent_raw: Any, dependency_raw: Any) -> None:
    dependent = _safe_norm_path(dependent_raw)
    dependency = _safe_norm_path(dependency_raw)
    if dependent and dependency and dependent != dependency:
        adj.setdefault(dependency, set()).add(dependent)


def _build_reverse_adj(dependency_graph: dict[str, Any] | None) -> dict[str, set[str]]:
    """Build adjacency map dependency -> set(dependents)."""
    adj: dict[str, set[str]] = {}
    if not isinstance(dependency_graph, dict):
        return adj

    handled_structured = False

    edges = dependency_graph.get("edges")
    if isinstance(edges, list):
        handled_structured = True
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            if "dependent" in edge and "dependency" in edge:
                _add_reverse_edge(adj, edge["dependent"], edge["dependency"])
            elif "from" in edge and "to" in edge:
                _add_reverse_edge(adj, edge["from"], edge["to"])
            elif "source" in edge and "target" in edge:
                _add_reverse_edge(adj, edge["source"], edge["target"])

    depends_on = dependency_graph.get("depends_on")
    if isinstance(depends_on, dict):
        handled_structured = True
        for dependent_raw, deps in depends_on.items():
            if isinstance(deps, (list, tuple, set)):
                for dep_raw in deps:
                    _add_reverse_edge(adj, dependent_raw, dep_raw)

    for rev_key in ("reverse_dependencies", "dependents"):
        rev = dependency_graph.get(rev_key)
        if isinstance(rev, dict):
            handled_structured = True
            for dep_raw, dependents in rev.items():
                if isinstance(dependents, (list, tuple, set)):
                    for dependent_raw in dependents:
                        _add_reverse_edge(adj, dependent_raw, dep_raw)

    if not handled_structured:
        # Treat plain dict as {dependent: [dependencies...]}.
        for dependent_raw, deps in dependency_graph.items():
            if isinstance(deps, (list, tuple, set)):
                for dep_raw in deps:
                    _add_reverse_edge(adj, dependent_raw, dep_raw)

    return adj


def _compute_reverse_dependency_impact(
    seed_paths: set[str],
    dependency_graph: dict[str, Any] | None,
) -> dict[str, set[str]]:
    """Return mapping affected_dependent_path -> set(changed_seed_dependencies)."""
    adj = _build_reverse_adj(dependency_graph)
    impact: dict[str, set[str]] = {}
    if not adj or not seed_paths:
        return impact

    for seed in sorted(seed_paths):
        visited = {seed}
        queue: deque[str] = deque([seed])
        while queue:
            curr = queue.popleft()
            for dependent in sorted(adj.get(curr, ())):
                if dependent in visited:
                    continue
                visited.add(dependent)
                if dependent not in seed_paths:
                    impact.setdefault(dependent, set()).add(seed)
                queue.append(dependent)
    return impact


def _follow_rename(path: str, renamed_map: dict[str, str]) -> tuple[str | None, bool, bool]:
    """Follow rename chain with cycle protection. Returns (resolved_path, was_renamed, has_cycle)."""
    curr = path
    seen = {curr}
    renamed = False
    while curr in renamed_map:
        nxt = renamed_map[curr]
        if nxt in seen:
            return None, True, True
        seen.add(nxt)
        curr = nxt
        renamed = True
    return curr, renamed, False


def _norm_symbol_entry(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, dict):
        return None
    start = raw.get("start_line")
    end = raw.get("end_line")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 1 or end < start:
        return None
    return start, end


def _lookup_symbol_range(file_entry: dict[str, Any], symbol: str) -> tuple[int, int] | None:
    symbols = file_entry.get("symbols")
    if isinstance(symbols, dict):
        if symbol in symbols:
            return _norm_symbol_entry(symbols[symbol])
        return None
    if isinstance(symbols, list):
        for item in symbols:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("symbol")
            if name == symbol:
                return _norm_symbol_entry(item)
    return None


def _determine_overall_status(counts: dict[str, int]) -> str:
    stale = counts.get("stale", 0)
    partial = counts.get("partially-stale", 0)
    unverifiable = counts.get("unverifiable", 0)
    superseded = counts.get("superseded", 0)
    current = counts.get("current", 0)
    active = stale + partial + unverifiable + current
    if active == 0:
        return "superseded" if superseded > 0 else "current"
    if stale == active:
        return "stale"
    if stale > 0 or partial > 0:
        return "partially-stale"
    if unverifiable > 0:
        return "unverifiable"
    return "current"


def evaluate_memory_freshness(
    records: list[dict[str, Any]],
    *,
    previous_snapshot: dict[str, Any] | None,
    current_snapshot: dict[str, Any] | None,
    changed_files: list[str] | tuple[str, ...] = (),
    deleted_files: list[str] | tuple[str, ...] = (),
    renamed_files: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    dependency_graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate snapshot-aware selective memory freshness without relying solely on Git HEAD."""
    if not isinstance(records, (list, tuple)):
        raise RecoveryError("records must be a list or tuple")

    prev_snap_id = _extract_snapshot_id(previous_snapshot)
    curr_snap_id = _extract_snapshot_id(current_snapshot)
    prev_files = _extract_snapshot_files(previous_snapshot)
    curr_files = _extract_snapshot_files(current_snapshot)

    changed_set: set[str] = set()
    for p in changed_files:
        norm = _safe_norm_path(p)
        if norm:
            changed_set.add(norm)

    deleted_set: set[str] = set()
    for p in deleted_files:
        norm = _safe_norm_path(p)
        if norm:
            deleted_set.add(norm)

    rename_map = _parse_renames(renamed_files)

    # Detect fingerprint differences between previous and current snapshots directly.
    if prev_files and curr_files:
        for path, old_fp in prev_files.items():
            if path in curr_files:
                if curr_files[path] != old_fp:
                    changed_set.add(path)
            elif path not in rename_map:
                deleted_set.add(path)

    seed_impact = set(changed_set) | set(deleted_set) | set(rename_map.keys())
    dep_impact = _compute_reverse_dependency_impact(seed_impact, dependency_graph)

    evaluated: list[dict[str, Any]] = []
    counts: dict[str, int] = {state: 0 for state in sorted(SNAPSHOT_MEMORY_STATES)}
    stale_ids: list[str] = []
    partial_ids: list[str] = []
    unverifiable_ids: list[str] = []
    superseded_ids: list[str] = []
    current_ids: list[str] = []

    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise RecoveryError(f"memory record at index {idx} must be a dict")
        rec_id = _extract_record_id(record, idx)
        rec_snap_id = _extract_snapshot_id({"snapshot_id": record.get("source_snapshot_id") or record.get("snapshot_id")})
        rec_paths, rec_fps, has_invalid_path = _extract_record_paths_and_fps(record)
        superseded_by = record.get("superseded_by")
        reasons: list[str] = []
        affected_paths: list[str] = []
        unchanged_paths: list[str] = []
        unverifiable_paths: list[str] = []

        if isinstance(superseded_by, str) and superseded_by.strip():
            state = "superseded"
            reasons.append(f"superseded by {superseded_by.strip()}")
        elif not isinstance(current_snapshot, dict) or (curr_snap_id is None and not curr_files):
            state = "unverifiable"
            reasons.append("current_snapshot missing or lacks snapshot_id and file fingerprints")
        elif has_invalid_path:
            state = "unverifiable"
            reasons.append("record contains invalid source path provenance")
        elif rec_snap_id is None:
            state = "unverifiable"
            reasons.append("record missing source_snapshot_id provenance")
        elif not rec_paths:
            if record.get("source_dependent") is False:
                if rec_snap_id == curr_snap_id or (prev_snap_id is not None and rec_snap_id == prev_snap_id):
                    state = "current"
                    reasons.append("non-source-dependent record matches verified snapshot provenance")
                else:
                    state = "unverifiable"
                    reasons.append("non-source-dependent record snapshot cannot be matched")
            else:
                state = "unverifiable"
                reasons.append("record missing file provenance")
        else:
            for path in rec_paths:
                if path in deleted_set:
                    affected_paths.append(path)
                    reasons.append(f"deleted: {path}")
                elif path in changed_set:
                    affected_paths.append(path)
                    reasons.append(f"changed: {path}")
                elif path in rec_fps and path in curr_files and rec_fps[path] != curr_files[path]:
                    affected_paths.append(path)
                    reasons.append(f"fingerprint mismatch: {path}")
                elif path in rec_fps and curr_files and path not in curr_files and path not in rename_map:
                    affected_paths.append(path)
                    reasons.append(f"missing in current snapshot: {path}")
                elif path in rename_map:
                    target = rename_map[path]
                    affected_paths.append(path)
                    if target in deleted_set:
                        reasons.append(f"renamed to deleted path: {path} -> {target}")
                    elif target in changed_set:
                        reasons.append(f"renamed and changed: {path} -> {target}")
                    else:
                        reasons.append(f"renamed: {path} -> {target}")
                elif path in dep_impact:
                    affected_paths.append(path)
                    upstream = ", ".join(sorted(dep_impact[path]))
                    reasons.append(f"dependency changed: {path} depends on {upstream}")
                else:
                    verified_by_fp = (
                        (path in curr_files and path in prev_files and curr_files[path] == prev_files[path])
                        or (path in curr_files and path in rec_fps and curr_files[path] == rec_fps[path])
                    )
                    verified_same_snap = curr_snap_id is not None and rec_snap_id == curr_snap_id
                    verified_by_diff = prev_snap_id is not None and rec_snap_id == prev_snap_id and (
                        not curr_files or path in curr_files
                    )
                    if verified_by_fp or verified_same_snap or verified_by_diff:
                        unchanged_paths.append(path)
                        if verified_by_fp and rec_snap_id != curr_snap_id:
                            reasons.append(f"snapshot changed but referenced file unchanged: {path}")
                    else:
                        unverifiable_paths.append(path)
                        reasons.append(f"unverifiable provenance for: {path}")

            if affected_paths:
                if len(affected_paths) == len(rec_paths):
                    state = "stale"
                else:
                    state = "partially-stale"
            elif unverifiable_paths:
                state = "unverifiable"
            else:
                state = "current"
                if not reasons:
                    reasons.append("all referenced files unchanged")

        if state not in SNAPSHOT_MEMORY_STATES:
            raise RecoveryError(f"internal error: invalid snapshot memory state {state!r}")

        counts[state] += 1
        if state == "stale":
            stale_ids.append(rec_id)
        elif state == "partially-stale":
            stale_ids.append(rec_id)
            partial_ids.append(rec_id)
        elif state == "unverifiable":
            unverifiable_ids.append(rec_id)
        elif state == "superseded":
            superseded_ids.append(rec_id)
        elif state == "current":
            current_ids.append(rec_id)

        evaluated.append({
            "record_id": rec_id,
            "state": state,
            "source_snapshot_id": rec_snap_id,
            "reasons": sorted(set(redact_secrets(r) for r in reasons)),
            "affected_paths": sorted(set(affected_paths)),
            "unchanged_paths": sorted(set(unchanged_paths)),
        })

    evaluated.sort(key=lambda item: item["record_id"])
    overall_status = _determine_overall_status(counts) if records else ("unverifiable" if current_snapshot is None else "current")

    return {
        "overall_status": overall_status,
        "previous_snapshot_id": prev_snap_id,
        "current_snapshot_id": curr_snap_id,
        "changed_files": sorted(changed_set),
        "deleted_files": sorted(deleted_set),
        "renamed_files": [{"from": k, "to": v} for k, v in sorted(rename_map.items())],
        "dependency_impact": {k: sorted(v) for k, v in sorted(dep_impact.items())},
        "records": evaluated,
        "counts_by_state": counts,
        "stale_record_ids": sorted(set(stale_ids)),
        "partially_stale_record_ids": sorted(set(partial_ids)),
        "unverifiable_record_ids": sorted(set(unverifiable_ids)),
        "superseded_record_ids": sorted(set(superseded_ids)),
        "current_record_ids": sorted(set(current_ids)),
    }


def recover_source_ranges(
    source_refs: list[dict[str, Any]],
    current_symbol_map: dict[str, Any] | None,
    *,
    renamed_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Recover verified source line ranges using the current symbol map and rename mapping."""
    if not isinstance(source_refs, (list, tuple)):
        raise RecoveryError("source_refs must be a list or tuple")

    norm_renames: dict[str, str] = {}
    if isinstance(renamed_map, dict):
        for old_raw, new_raw in renamed_map.items():
            old_p = _safe_norm_path(old_raw)
            new_p = _safe_norm_path(new_raw)
            if old_p and new_p and old_p != new_p:
                norm_renames[old_p] = new_p

    files_map: dict[str, dict[str, Any]] = {}
    has_symbol_map = isinstance(current_symbol_map, dict) and isinstance(current_symbol_map.get("files"), dict)
    if has_symbol_map:
        for path_raw, entry in current_symbol_map["files"].items():  # type: ignore[union-attr]
            norm_p = _safe_norm_path(path_raw)
            if norm_p and isinstance(entry, dict):
                files_map[norm_p] = entry

    updated: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []

    for ref in source_refs:
        if not isinstance(ref, dict):
            unresolved.append({"ref": ref, "reason": "invalid_ref_format"})
            continue

        orig_path_raw = ref.get("path")
        orig_path = _safe_norm_path(orig_path_raw)
        symbol_raw = ref.get("symbol")
        symbol = symbol_raw.strip() if isinstance(symbol_raw, str) and symbol_raw.strip() else None
        old_start = ref.get("start_line")
        old_end = ref.get("end_line")

        if orig_path is None:
            unresolved.append({
                "path": redact_secrets(str(orig_path_raw)),
                "symbol": symbol,
                "previous_start_line": old_start,
                "previous_end_line": old_end,
                "reason": "invalid_path",
            })
            continue

        if not has_symbol_map:
            unresolved.append({
                "path": orig_path,
                "symbol": symbol,
                "previous_start_line": old_start,
                "previous_end_line": old_end,
                "reason": "symbol_map_missing",
            })
            continue

        target_path, was_renamed, has_cycle = _follow_rename(orig_path, norm_renames)
        if has_cycle or target_path is None:
            unresolved.append({
                "path": orig_path,
                "symbol": symbol,
                "previous_start_line": old_start,
                "previous_end_line": old_end,
                "reason": "rename_cycle",
            })
            continue

        file_entry = files_map.get(target_path)
        if file_entry is None:
            unresolved.append({
                "path": orig_path,
                "resolved_path": target_path if was_renamed else None,
                "symbol": symbol,
                "previous_start_line": old_start,
                "previous_end_line": old_end,
                "reason": "file_not_found",
            })
            continue

        if symbol is not None:
            found_range = _lookup_symbol_range(file_entry, symbol)
            if found_range is None:
                unresolved.append({
                    "path": orig_path,
                    "resolved_path": target_path if was_renamed else None,
                    "symbol": symbol,
                    "previous_start_line": old_start,
                    "previous_end_line": old_end,
                    "reason": "symbol_not_found",
                })
                continue
            new_start, new_end = found_range
            if not was_renamed and old_start == new_start and old_end == new_end:
                unchanged.append({
                    "path": target_path,
                    "symbol": symbol,
                    "start_line": new_start,
                    "end_line": new_end,
                    "renamed": False,
                    "reason": "verified_unchanged",
                })
            else:
                reason = "renamed_and_range_updated" if (was_renamed and (old_start != new_start or old_end != new_end)) else (
                    "renamed" if was_renamed else "range_updated"
                )
                updated.append({
                    "previous_path": orig_path,
                    "path": target_path,
                    "symbol": symbol,
                    "previous_start_line": old_start,
                    "previous_end_line": old_end,
                    "start_line": new_start,
                    "end_line": new_end,
                    "renamed": was_renamed,
                    "reason": reason,
                })
        else:
            ref_fp = _extract_fp_value(ref)
            file_fp = _extract_fp_value(file_entry)
            valid_old = _norm_symbol_entry(ref)
            if ref_fp and file_fp and ref_fp == file_fp and valid_old is not None:
                new_start, new_end = valid_old
                if not was_renamed:
                    unchanged.append({
                        "path": target_path,
                        "symbol": None,
                        "start_line": new_start,
                        "end_line": new_end,
                        "renamed": False,
                        "reason": "verified_by_fingerprint",
                    })
                else:
                    updated.append({
                        "previous_path": orig_path,
                        "path": target_path,
                        "symbol": None,
                        "previous_start_line": new_start,
                        "previous_end_line": new_end,
                        "start_line": new_start,
                        "end_line": new_end,
                        "renamed": True,
                        "reason": "renamed_verified_by_fingerprint",
                    })
            else:
                unresolved.append({
                    "path": orig_path,
                    "resolved_path": target_path if was_renamed else None,
                    "symbol": None,
                    "previous_start_line": old_start,
                    "previous_end_line": old_end,
                    "reason": "no_symbol_for_range_verification",
                })

    def _sort_key(item: dict[str, Any]) -> tuple[str, str, int, int]:
        p = str(item.get("previous_path") or item.get("path") or "")
        s = str(item.get("symbol") or "")
        st = item.get("previous_start_line") if "previous_start_line" in item else item.get("start_line")
        en = item.get("previous_end_line") if "previous_end_line" in item else item.get("end_line")
        return (p, s, st if isinstance(st, int) else 0, en if isinstance(en, int) else 0)

    updated.sort(key=_sort_key)
    unchanged.sort(key=_sort_key)
    unresolved.sort(key=_sort_key)

    return {
        "updated": updated,
        "unchanged": unchanged,
        "unresolved": unresolved,
        "counts": {
            "updated": len(updated),
            "unchanged": len(unchanged),
            "unresolved": len(unresolved),
        },
    }


def _extract_test_paths(test_evidence: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for key in ("test_paths", "paths", "files", "tests"):
        val = test_evidence.get(key)
        if isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, str):
                    norm = _safe_norm_path(item)
                    if norm:
                        paths.add(norm)
                elif isinstance(item, dict):
                    norm = _safe_norm_path(item.get("path"))
                    if norm:
                        paths.add(norm)
    for key in ("path", "file", "test_file"):
        norm = _safe_norm_path(test_evidence.get(key))
        if norm:
            paths.add(norm)
    refs = test_evidence.get("source_refs")
    if isinstance(refs, (list, tuple)):
        for ref in refs:
            if isinstance(ref, dict):
                norm = _safe_norm_path(ref.get("path"))
                if norm:
                    paths.add(norm)
    return paths


def classify_test_freshness(
    test_evidence: dict[str, Any] | None,
    *,
    current_snapshot_id: str | None,
    affected_test_paths: set[str] | list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Classify test evidence into one of the 7 TEST_FRESHNESS_STATES after strict validation."""
    if test_evidence is None:
        return {
            "state": "unknown",
            "valid": False,
            "invalid": False,
            "raw_status": "unknown",
            "snapshot_id": None,
            "current_snapshot_id": current_snapshot_id,
            "affected_paths": [],
            "reason": "test_evidence is missing",
        }

    check = validate_test_evidence_strict(test_evidence)
    ev_snapshot = _extract_snapshot_id(test_evidence)
    curr_snap = current_snapshot_id.strip() if isinstance(current_snapshot_id, str) and current_snapshot_id.strip() else None

    if not check["valid"]:
        return {
            "state": "unknown",
            "valid": False,
            "invalid": True,
            "raw_status": check["status"],
            "snapshot_id": ev_snapshot,
            "current_snapshot_id": curr_snap,
            "affected_paths": [],
            "reason": redact_secrets(str(check["reason"])),
        }

    affected_set: set[str] = set()
    for p in affected_test_paths:
        norm = _safe_norm_path(p)
        if norm:
            affected_set.add(norm)

    ev_paths = _extract_test_paths(test_evidence)
    matched_affected = sorted(ev_paths & affected_set)
    flagged_affected = bool(test_evidence.get("potentially_affected")) or bool(matched_affected)

    raw_status = check["status"]
    failed = test_evidence.get("failed") or 0
    errors = test_evidence.get("errors") or 0

    if raw_status in {"failed", "fail", "error", "errored"} or failed > 0 or errors > 0:
        state = "failed"
        reason = f"test evidence reports failure (status={raw_status}, failed={failed}, errors={errors})"
    elif raw_status in {"not-executed", "not_executed", "not-run", "not_run", "unexecuted", "pending"}:
        state = "not-executed"
        reason = f"tests not executed (status={raw_status})"
    elif raw_status in {"skipped", "skip"}:
        state = "skipped"
        reason = f"tests skipped (status={raw_status})"
    elif raw_status in {"potentially-affected", "potentially_affected"}:
        state = "potentially-affected"
        reason = "test evidence explicitly flagged as potentially affected"
    elif raw_status == "passed":
        if flagged_affected:
            state = "potentially-affected"
            if matched_affected:
                reason = f"passed test run intersects affected test paths: {', '.join(matched_affected)}"
            else:
                reason = "passed test run marked potentially affected"
        elif curr_snap is None or ev_snapshot is None:
            state = "unknown"
            reason = "cannot verify test currency without snapshot_id and current_snapshot_id"
        elif ev_snapshot == curr_snap:
            state = "passed-current"
            reason = f"tests passed on current snapshot {curr_snap}"
        else:
            state = "passed-previous"
            reason = f"tests passed on previous snapshot {ev_snapshot} (current is {curr_snap})"
    else:
        state = "unknown"
        reason = f"unrecognized test evidence status: {raw_status}"

    if state not in TEST_FRESHNESS_STATES:
        raise RecoveryError(f"internal error: invalid test freshness state {state!r}")

    return {
        "state": state,
        "valid": True,
        "invalid": False,
        "raw_status": raw_status,
        "snapshot_id": ev_snapshot,
        "current_snapshot_id": curr_snap,
        "affected_paths": matched_affected,
        "reason": redact_secrets(reason),
    }


__all__ = [
    "classify_test_freshness",
    "evaluate_memory_freshness",
    "recover_source_ranges",
]
